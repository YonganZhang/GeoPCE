"""Paired synthetic-data benchmark, with a capped allocator on one GPU per job."""
import argparse
import csv
from hashlib import file_digest
import json
from pathlib import Path

import lightning as L
import numpy as np
import torch
from torch.utils.data import DataLoader, Sampler

from .ema import CPUEMA
from .data import SLICES, fit_normalizer
from .m2_data import DartCases, IDENTITY_STATS, partitions
from .models import M2_PADDING
from .m25 import heat_samples, heat_summary, plateau, set_direction
from .train import PCNOComparison

ALLOCATOR_FRACTION = .36  # Keep headroom for the CUDA context within the 40% device budget.
VARIANTS = ('geopce_v31','geopce_v3','base','joint','geopce_v21','fno4d','unet3d')


class EpochOrder(Sampler):
    def __init__(self,n,seed):
        self.n,self.seed,self.epoch = n,seed,0

    def __len__(self):
        return self.n

    def __iter__(self):
        return iter(torch.randperm(self.n,generator=torch.Generator().manual_seed(self.seed+self.epoch)).tolist())


class SetEpochOrder(L.Callback):
    def __init__(self,sampler):
        self.sampler = sampler

    def on_train_epoch_start(self,trainer,pl_module):
        self.sampler.epoch = trainer.current_epoch


class ValidationHistory(L.Callback):
    def __init__(self):
        self.history = []

    def state_dict(self):
        return {'history':self.history}

    def load_state_dict(self,state_dict):
        self.history = state_dict['history']

    def on_validation_end(self,trainer,model):
        if trainer.state.fn == "fit":
            self.history.append((100*model.metrics[1,0]/model.metrics[2,0]).cpu().tolist())


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,required=True)
    cli.add_argument('--output',type=Path,required=True)
    cli.add_argument('--variant',choices=VARIANTS,required=True)
    cli.add_argument('--seed',type=int,required=True)
    cli.add_argument('--epochs',type=int,required=True)
    cli.add_argument('--width',type=int,default=24)
    cli.add_argument('--modes',type=int,nargs=4,default=(8,8,3,6))
    cli.add_argument('--accumulate',type=int,default=4)
    cli.add_argument('--normalizer',type=Path,help='Shared fit-only statistics from the benchmark queue')
    cli.add_argument('--stage',choices=['m2.5','m3-v3','m3-v31'],default='m2.5')
    cli.add_argument('--prior-epochs',type=int,default=12)
    cli.add_argument('--initialize',type=Path,help='M2 checkpoint for a fresh continuation optimizer')
    cli.add_argument('--direction',choices=['both','p2t','t2p','none'],default='both')
    cli.add_argument('--audit-only',action='store_true')
    cli.add_argument('--resume',action='store_true',help='Continue an interrupted run with identical settings')
    cli.add_argument('--probe',action='store_true',help='Two-step acceptance probe, no benchmark metrics')
    args = cli.parse_args()
    if args.width%8 or args.width<8 or args.epochs<1 or args.accumulate<1:
        cli.error('Width must be a positive multiple of eight; epochs and accumulation must be positive.')
    if args.audit_only and not args.initialize:
        cli.error('Audit mode requires --initialize.')
    if args.direction != 'both' and args.variant != 'geopce_v21':
        cli.error('Direction overrides require GeoPCE v2.1.')
    resume = args.output/'last.ckpt' if args.resume else None
    if args.resume and (args.probe or not resume.is_file()):
        cli.error('Resume requires a last.ckpt from a benchmark run.')
    if resume is None and args.output.exists() and any(args.output.iterdir()):
        cli.error('Output directory has an existing run.')
    if torch.cuda.device_count()!=1:
        cli.error('Expose exactly one approved GPU through CUDA_VISIBLE_DEVICES.')
    torch.cuda.set_per_process_memory_fraction(ALLOCATOR_FRACTION)
    L.seed_everything(args.seed)
    v31=args.stage=='m3-v31'
    if args.probe and not v31:
        accepted = [json.loads(path.read_text()) for path in sorted(args.root.glob('m2-*/accepted.json'))]
        accepted = [case for case in accepted if case['split'] in ('fit','val')]
        if len(accepted)<2:
            cli.error('A probe requires at least two independent accepted cases.')
        split = {role:[case] for role,case in zip(('fit','val'),accepted[:2])}
        snapshot_digest = None
    else:
        split = partitions(args.root)
        with (args.root/'snapshot.json').open('rb') as stream:
            snapshot_digest = file_digest(stream,'sha256').hexdigest()
        if args.probe:
            split={role:split[role][:1] for role in ('fit','val')}

    args.output.mkdir(parents=True,exist_ok=True)
    if args.normalizer:
        cached = torch.load(args.normalizer,map_location='cpu',weights_only=True)
        if not snapshot_digest or cached['snapshot_sha256']!=snapshot_digest:
            cli.error('Shared statistics belong to a different snapshot.')
        normalizer = cached['normalizer']
    else:
        normalizer = fit_normalizer(DartCases(args.root,split['fit'],verify=True))
    torch.save(normalizer,args.output/'normalizer.pt')
    order = EpochOrder(len(split['fit']),args.seed)
    loaders = {
        role:DataLoader(DartCases(args.root,split[role],normalizer,verify=role=='val'),batch_size=1,
                        sampler=order if role=='fit' else None)
        for role in ('fit','val')
    }
    batches = len(loaders['fit'])
    steps_per_epoch = (batches+args.accumulate-1)//args.accumulate
    extension = args.initialize is not None
    order.epoch = 0
    if extension:
        order.seed += args.prior_epochs
    physics_stats = dict(IDENTITY_STATS,m25_well_boundary=extension and not args.audit_only)
    if v31:
        physics_stats['training_heat_floor']=1e6
    model = PCNOComparison(args.variant,normalizer,physics_stats,
                           warmup_steps=-1 if extension else (1 if args.probe else steps_per_epoch),
                           ramp_steps=1 if extension else 3*steps_per_epoch,
                           width=args.width,modes=args.modes,cosine_steps=args.epochs*steps_per_epoch,
                           padding=M2_PADDING,learning_rate=2.5e-4 if v31 else (9e-5 if extension else 9e-4),
                           v31_steps_per_epoch=steps_per_epoch if v31 else None)
    set_direction(model.model,args.direction) if args.variant=='geopce_v21' else None
    if extension and not resume:
        initial = torch.load(args.initialize,map_location='cpu',weights_only=True)
        diff = model.load_state_dict(initial['state_dict'],strict=args.variant not in ('geopce_v3','geopce_v31'))
        if diff.unexpected_keys or any(not k.startswith(('model.refinement.','model.thermo_skip.','model.front.')) for k in diff.missing_keys):
            raise ValueError(f'Unexpected initialization keys: {diff}')
        del initial
    params = sum(p.numel() for p in model.parameters())
    config = dict(variant=args.variant,seed=args.seed,width=args.width,modes=args.modes,
                  epochs=args.epochs,params=params,accumulate=args.accumulate,
                  fit=batches,val=len(loaders['val']),snapshot_sha256=snapshot_digest,probe=args.probe,
                  allocator_fraction=ALLOCATOR_FRACTION,padding=M2_PADDING)
    if extension:
        config.update(initialize=str(args.initialize),direction=args.direction,audit_only=args.audit_only,
                      well_boundary=physics_stats['m25_well_boundary'])
        if args.stage!='m2.5':
            config.update(stage=args.stage,prior_epochs=args.prior_epochs)
    config_path = args.output/'config.json'
    encoded = json.dumps(config,indent=2)+'\n'
    if resume and config_path.read_text()!=encoded:
        cli.error('Refusing to resume with changed training or snapshot settings.')
    config_path.write_text(encoded)
    print(config,flush=True)
    checkpoint = L.pytorch.callbacks.ModelCheckpoint(dirpath=args.output,save_last=True,
                                                    monitor='val/overall_mre_percent',mode='min')
    history = ValidationHistory()
    ema=CPUEMA() if v31 else None
    callbacks=[SetEpochOrder(order)]
    if ema:
        callbacks.append(ema)
    if not args.probe:
        callbacks.extend((history,checkpoint))
    trainer = L.Trainer(accelerator='gpu',devices=1,max_epochs=2 if args.probe else args.epochs,
                        max_steps=2 if args.probe else -1,limit_val_batches=0 if args.probe else 1.0,
                        accumulate_grad_batches=1 if args.probe else args.accumulate,
                        callbacks=callbacks,
                        enable_checkpointing=not args.probe,logger=False,num_sanity_val_steps=0,
                        enable_progress_bar=False,enable_model_summary=False,
                        gradient_clip_val=1.,default_root_dir=args.output)
    torch.cuda.reset_peak_memory_stats()
    if not args.audit_only:
        trainer.fit(model,train_dataloaders=loaders['fit'],val_dataloaders=loaders['val'],ckpt_path=resume)
    if args.probe:
        print(f'probe peak reserved MiB={torch.cuda.max_memory_reserved()/2**20:.2f}',flush=True)
        return

    fit_steps = trainer.global_step
    endpoints = [('m2',checkpoint.best_model_path)]
    if args.audit_only:
        endpoints = [('m2.5-audit',None)]
    elif extension:
        endpoints = [(f'{args.stage}-best',checkpoint.best_model_path),(f'{args.stage}-final',checkpoint.last_model_path)]
        spans = plateau(history.history[-3:]) if len(history.history)>=3 else [None,None]
        (args.output/'stability.json').write_text(json.dumps(dict(history=history.history,
            relative_range=list(spans),passed=all(x is not None and x<=.01 for x in spans)),indent=2)+'\n')
    temporary = args.output/'results.partial.tsv'
    with temporary.open('w',newline='') as stream:
        rows = csv.writer(stream,delimiter='\t',lineterminator='\n')
        for stage,path in endpoints:
            report_step = fit_steps
            if path:
                saved = torch.load(path,map_location='cpu',weights_only=True)
                model.load_state_dict(saved['state_dict'])
                if ema:
                    ema.load_state_dict(saved['callbacks'][ema.state_key])
                    ema.install(model)
                if extension:
                    report_step = int(saved['global_step'])+args.prior_epochs*steps_per_epoch
                del saved
            samples = []
            if extension:
                model.heat_audit = lambda predictions,truths: samples.append(heat_samples(predictions,truths))
            model.exact_validation = True
            trainer.validate(model,dataloaders=loaders['val'],verbose=False)
            metrics = model.metrics.cpu()
            conservation = (model.physics_metrics[:5]/model.physics_metrics[5]).tolist()
            conservation[2:] = [100*x for x in conservation[2:]]
            peak = torch.cuda.max_memory_reserved()/2**20
            variant = args.variant if args.direction=='both' else f'{args.variant}_{args.direction}'
            for i,slice_name in enumerate(SLICES):
                for j,field in enumerate(('pressure_mpa','temperature_c')):
                    sse,rel,n = metrics[:,i,j].tolist()
                    rows.writerow([stage,variant,args.seed,report_step,slice_name,field,
                                   (sse/n)**.5,100*rel/n,sse,rel,int(n),peak,params,*conservation])
            if samples:
                pairs = np.concatenate(samples)
                np.save(args.output/f'{stage}-heat-pairs.npy',pairs)
                heat = heat_summary(pairs)
                (args.output/f'{stage}-heat.json').write_text(json.dumps(heat,indent=2)+'\n')
                n = heat['count']
                rows.writerow([stage,variant,args.seed,report_step,'well_heat','heat_mw',heat['rmse_mw'],
                               heat['mape_percent'],n*heat['rmse_mw']**2,
                               n*heat['mape_percent']/100,n,peak,params,*conservation])
    temporary.replace(args.output/'results.tsv')


if __name__=='__main__':
    main()
