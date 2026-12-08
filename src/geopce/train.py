"""Four-slot Lightning driver for the frozen M1 validation comparison."""
import argparse
import csv
import json
from pathlib import Path

import lightning as L
import torch
from torch.utils.data import DataLoader

from .data import SLICES, CapsuleCases, evaluation_masks, fit_normalizer, read_split, slice_sums
from .models import CAPSULE_PADDING, PairedPCNO, SpatialUNet, initial_residual, log_permeability_context
from .wellbore import liquid_cp_table
from .physics import physical_terms, water_viscosity


def field_objective(prediction, target, raw):
    error = prediction[...,1:,:]-target[...,1:,:]
    distances = raw[...,1:,8:10].abs()
    nearest = distances.amin(-1)
    width = .12
    well_weight = torch.exp(-.5*(nearest/width).square())
    producer_weight = torch.exp(-.5*(distances[...,1]/width).square())
    late = torch.arange(1,prediction.size(-2),device=prediction.device) >= 12
    weights = 1+well_weight[...,None] + (producer_weight*late)[...,None]*error.new_tensor([0,1])
    mse = (error.square()*weights).sum()/weights.sum()
    gradients = [error.diff(dim=axis).abs().mean() for axis in (1,2,3,4)
                 if error.size(axis)>1]
    return mse+.1*torch.stack(gradients).mean()


class PCNOComparison(L.LightningModule):
    def __init__(self, variant, normalizer, stats, warmup_steps=8, ramp_steps=16, *, width=8, modes=(1,1,1,1), cosine_steps=None,
                 padding=CAPSULE_PADDING, learning_rate=9e-4, v31_steps_per_epoch=None):
        super().__init__()
        self.variant = variant
        self.learning_rate = learning_rate
        self.v31_steps_per_epoch = v31_steps_per_epoch
        self.heat_audit = None
        self.cosine_steps = cosine_steps
        self.model = (SpatialUNet(width) if variant == 'unet3d' else PairedPCNO(
            coupled=variant in ('geopce_v2','geopce_v21'),width=width,modes=modes,
            asymmetric=variant=='geopce_v21',spectral_only=variant=='fno4d',padding=padding,
            refinement=variant in ('geopce_v3','geopce_v31'),thermo_front=variant=='geopce_v31'))
        self.use_cross_labels = variant == 'base' and v31_steps_per_epoch is None
        self.exact_validation = False
        _, _, _, _, ym, ys, threshold = normalizer
        self.register_buffer('mean', ym)
        self.register_buffer('scale', ys)
        self.register_buffer('threshold', threshold)
        self.register_buffer('capsule_mean', torch.tensor([stats[k+'_mean'] for k in ('pres','temp')]))
        self.register_buffer('capsule_scale', torch.tensor([stats[k+'_std'] for k in ('pres','temp')]))
        self.stats = stats
        self.warmup_steps = warmup_steps
        self.ramp_steps = ramp_steps
        self.register_buffer('cp_table', liquid_cp_table())
        self.register_buffer('initial_mean', torch.tensor([stats[k+'_mean'] for k in ('Pini','Tini')]))
        self.register_buffer('initial_scale', torch.tensor([stats[k+'_std'] for k in ('Pini','Tini')]))
        self.register_buffer('metrics', torch.zeros(3,len(SLICES),2,dtype=torch.float64))
        self.register_buffer('physics_metrics', torch.zeros(6,dtype=torch.float64))

    def forward(self, batch):
        raw = batch['spatial']
        permeability = raw[...,6]*self.stats['perm_std']+self.stats['perm_mean']
        context = torch.stack((permeability.clamp_min(1e-4).log(), raw[...,2]),-1)
        if self.variant == "geopce_v31":
            viscosity=water_viscosity(raw[...,1]).clamp_min(1e-4)
            mobility=raw[...,6]*9.86923e-16/(viscosity*raw[...,7].clamp_min(1e-3))
            dz=batch['global_original'][:,3].view(-1,1,1,1,1)/5
            context=(raw,mobility,dz,self.scale[0]*self.capsule_scale[0]*1e6)
        if self.variant == "geopce_v3":
            context = torch.stack((raw[...,8:10].amin(-1),raw[...,9]),-1)
        if self.variant == "geopce_v21":
            context = log_permeability_context(permeability,raw[...,2])
        delta = self.model(batch['features'],batch['parameters'],context)
        ini = (raw[..., :1, :2]*self.initial_scale+self.initial_mean)*raw.new_tensor([.001,1.])
        anchor = ((ini-self.capsule_mean)/self.capsule_scale-self.mean)/self.scale
        return initial_residual(delta,anchor)

    def physical_units(self, x):
        return (x*self.scale+self.mean)*self.capsule_scale+self.capsule_mean

    def training_step(self, batch, batch_idx):
        prediction = self(batch)
        target = batch['target']
        raw=batch['spatial']
        if self.v31_steps_per_epoch:
            error=prediction[...,1:,:]-target[...,1:,:]
            gaussian=torch.exp(-.5*(raw[...,1:,8:10]/.12).square()).sum(-1)
            actual=self.physical_units(target)[...,1:,1]
            gradient=sum(actual.diff(dim=i,prepend=actual.narrow(i,0,1)).square()
                         for i in (1,2,3)).sqrt()
            front=1+.5*(gradient/gradient.mean().clamp_min(1e-6)).clamp_max(4.)
            weight=(1+gaussian)[...,None]*torch.stack((torch.ones_like(front),front),-1)
            gradients=[error.diff(dim=i).abs().mean() for i in (1,2,3,4) if error.size(i)>1]
            relative=(self.physical_units(prediction)[...,1:,1]-actual)/actual.abs().clamp_min(25.)
            supervised=(error.square()*weight).sum()/weight.sum()+.1*torch.stack(gradients).mean()
            supervised=supervised+.15*torch.nn.functional.smooth_l1_loss(relative,torch.zeros_like(relative))
        else:
            supervised=field_objective(prediction,target,raw)
        progress = max(0,min(1,(self.global_step-self.warmup_steps+1)/self.ramp_steps))
        loss = supervised
        if progress:
            fields = self.physical_units(prediction)
            truth = self.physical_units(target) if self.use_cross_labels else None
            mass, energy, tasks = physical_terms(fields,truth,batch,self.stats,
                                                  self.use_cross_labels,self.cp_table)
            if self.stats.get('m25_well_boundary'):
                # Scale both residuals by the same frozen Joint anchors for all variants.
                conservation = .002*(mass/.01620458 + energy/.00016510)
            else:
                conservation = 1e-4*(mass+energy)
            loss = supervised + progress*(conservation+1e-3*tasks.mean())
        if not torch.isfinite(loss):
            raise ValueError('Nonfinite objective')
        if self.global_step < 2 or self.global_step % 4 == 0:
            print(f'step={self.global_step} supervised={supervised.item():.6f} total={loss.item():.6f} pde_scale={progress:.3f}',flush=True)
        self.log('fit/loss',loss,batch_size=1)
        return loss

    def on_validation_epoch_start(self):
        self.metrics.zero_()
        self.physics_metrics.zero_()

    def validation_step(self, batch, batch_idx):
        pred = self.physical_units(self(batch))
        truth = self.physical_units(batch['target'])
        masks = evaluation_masks(batch['spatial'], self.threshold)
        self.metrics += slice_sums(pred, truth, masks)
        if self.exact_validation:
            mass, energy, tasks = physical_terms(pred, None, batch, self.stats, False, heat_audit=self.heat_audit)
            self.physics_metrics[:5] += torch.stack((mass,energy,*tasks))
            self.physics_metrics[5] += 1

    def on_validation_epoch_end(self):
        if (self.metrics[2] == 0).any() or not torch.isfinite(self.physics_metrics).all():
            raise ValueError('Empty slice or nonfinite conservation/task metric')
        overall = 100*(self.metrics[1,0]/self.metrics[2,0])
        self.log('val/overall_mre_percent',overall.mean())
        print(f'val_step={self.global_step} p_mre={overall[0].item():.6f} t_mre={overall[1].item():.6f}',flush=True)

    def configure_optimizers(self):
        decay = [p for p in self.parameters() if p.ndim >= 2]
        no_decay = [p for p in self.parameters() if p.ndim < 2]
        optimizer = torch.optim.AdamW([{'params': decay, 'weight_decay': 1e-4},
                                  {'params': no_decay, 'weight_decay': 0.}], lr=self.learning_rate, foreach=False if self.cosine_steps is not None else None)
        if self.v31_steps_per_epoch:
            from .v31 import scheduled_lr
            schedule=torch.optim.lr_scheduler.LambdaLR(optimizer,
                lambda step:scheduled_lr(step,self.v31_steps_per_epoch)/self.learning_rate)
            return {'optimizer':optimizer,'lr_scheduler':{'scheduler':schedule,'interval':'step'}}
        if self.cosine_steps is None:
            return optimizer
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=self.cosine_steps,eta_min=9e-6)
        return {'optimizer':optimizer,'lr_scheduler':{'scheduler':scheduler,'interval':'step'}}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--variant', choices=['base','joint','geopce_v2'], required=True)
    cli.add_argument('--seed', type=int, required=True)
    cli.add_argument('--steps', type=int, default=4)
    cli.add_argument('--warmup-steps', type=int, default=8)
    cli.add_argument('--ramp-steps', type=int, default=16)
    cli.add_argument('--results', type=Path, required=True)
    args = cli.parse_args()
    if args.ramp_steps < 1 or args.warmup_steps < 0 or args.steps < 1:
        cli.error('Invalid step budget')
    L.seed_everything(args.seed)
    root = Path('data/capsule-8000337/data')
    split = read_split(Path('experiments/capsule-split.json'))
    normalizer = fit_normalizer(CapsuleCases(root, split['fit']))
    stats = json.loads((root/'stats.json').read_text())
    train = DataLoader(CapsuleCases(root,split['fit'],normalizer), batch_size=1, shuffle=True,
                       generator=torch.Generator().manual_seed(args.seed))
    val = DataLoader(CapsuleCases(root,split['val'],normalizer), batch_size=1)
    model = PCNOComparison(args.variant, normalizer, stats,args.warmup_steps,args.ramp_steps)
    params = sum(p.numel() for p in model.parameters())
    print(f'variant={args.variant} seed={args.seed} params={params} steps={args.steps}',flush=True)
    trainer = L.Trainer(accelerator='gpu', devices=1, max_steps=args.steps, max_epochs=-1,
                        num_sanity_val_steps=0, precision='32-true',
                        enable_checkpointing=False, logger=False, enable_progress_bar=False,
                        enable_model_summary=False, gradient_clip_val=1.0, deterministic='warn')
    torch.cuda.reset_peak_memory_stats()
    trainer.fit(model, train_dataloaders=train,val_dataloaders=val)
    model.exact_validation = True
    val_trainer = L.Trainer(accelerator='gpu', devices=1, logger=False, precision='32-true',
                            enable_progress_bar=False, enable_model_summary=False, enable_checkpointing=False)
    val_trainer.validate(model, dataloaders=val, verbose=False)
    peak = torch.cuda.max_memory_allocated()/2**20
    metrics = model.metrics.cpu()
    conservation = (model.physics_metrics[:5]/model.physics_metrics[5]).tolist()
    names = ('mass_residual_scaled','energy_residual_scaled','well_temp_mre_percent','well_heat_mre_percent','injector_bhp_mre_percent')
    conservation[2:] = [100*x for x in conservation[2:]]
    exists = args.results.exists()
    with args.results.open('a', newline='') as f:
        w = csv.writer(f,delimiter='\t',lineterminator='\n')
        if not exists:
            w.writerow(['stage','variant','seed','steps','slice','target','rmse','mre_percent','sse','abs_rel_sum','count','peak_mib','params',*names])
        for i,slice_name in enumerate(SLICES):
            for j,field in enumerate(('pressure_mpa','temperature_c')):
                sse, re, count = metrics[:,i,j].tolist()
                w.writerow(['m1.5',args.variant,args.seed,args.steps,slice_name,field,(sse/count)**.5,
                            100*re/count,sse,re,int(count),peak,params,*conservation])
    print(f'complete variant={args.variant} seed={args.seed} peak_alloc_mib={peak:.1f}',flush=True)


if __name__ == '__main__':
    main()
