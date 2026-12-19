"""Shared PCNO branches and bounded bidirectional state correction."""
import sys
from pathlib import Path

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from .v31 import CausalTemperatureHead, crop, darcy, upwind

CAPSULE_PADDING = (8,8,2,2,16,16,16,16)
M2_PADDING = (3,3,1,1,4,4,4,4)

UPSTREAM = Path(__file__).resolve().parents[2] / 'upstream/capsule-8000337/code'
if not UPSTREAM.is_dir():
    UPSTREAM = Path(__file__).resolve().parents[2] / 'code_ocean_capsule/code/upstream/capsule-8000337/code'
previous_bytecode_setting = sys.dont_write_bytecode
sys.dont_write_bytecode = True
sys.path.insert(0, str(UPSTREAM))
try:
    from PCNO_Model_4D import EnhancedP_T_Net, UNet3D_Lite, physical_loss, PDE_F, extract_wellData, process_wellResult, wellbore_model_run
    from PCNO_Train_4D import ModelConfig
finally:
    sys.path.pop(0)
    sys.dont_write_bytecode = previous_bytecode_setting


class LatentBridge(nn.Module):
    """Exchange both latent states through local pressure-gradient features."""
    def __init__(self, width):
        super().__init__()
        self.gate = nn.Conv3d(2*width+5, 2*width, kernel_size=1)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)

    def forward(self, p, t, context):
        # The final axis is time. 3-D convolution shares the same rule each year.
        b,c,x,y,z,n = p.shape
        head = p.mean(dim=1,keepdim=True)
        gradients = [torch.diff(head,dim=dim,prepend=head.narrow(dim,0,1))
                     for dim in (2,3,4)]
        features = torch.cat((p,t,*gradients,context),1)
        features = features.permute(0,5,1,2,3,4).reshape(b*n,-1,x,y,z)
        p_gate,t_gate = self.gate(features).reshape(b,n,2*c,x,y,z).permute(0,2,3,4,5,1).chunk(2,1)
        return p+p_gate.tanh()*t, t+t_gate.tanh()*p



class AsymmetricBridge(nn.Module):
    """Decouple pressure gradients from the temperature optimizer path."""
    def __init__(self,width):
        super().__init__()
        self.direction = "both"
        self.pressure_from_temperature=nn.Conv3d(width+2,width,1)
        self.temperature_from_pressure=nn.Conv3d(width+5,width,1)
        for layer in (self.pressure_from_temperature,self.temperature_from_pressure):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self,pressure,temperature,context):
        b,c,x,y,z,n=pressure.shape

        def spatial(value):
            return value.permute(0,5,1,2,3,4).reshape(b*n,-1,x,y,z)

        def temporal(value):
            return value.reshape(b,n,c,x,y,z).permute(0,2,3,4,5,1)

        head=pressure.detach()
        flow_head=head.mean(dim=1,keepdim=True)
        gradients=[]
        for dim in (2,3,4):
            left=flow_head.roll(1,dim)
            right=flow_head.roll(-1,dim)
            left.select(dim,0).copy_(flow_head.select(dim,0))
            right.select(dim,-1).copy_(flow_head.select(dim,-1))
            gradients.append((right-left)*.5)
        if self.direction in ('both','p2t'):
            thermal = self.temperature_from_pressure(spatial(torch.cat((head,*gradients,context),1)))
            thermal = temporal(thermal)
        else:
            thermal = 0
        if self.direction in ('both','t2p'):
            press = self.pressure_from_temperature(spatial(torch.cat((temperature,context),1)))
            press = temporal(torch.nn.functional.avg_pool3d(press,(3,3,1),stride=1,padding=(1,1,0),
                                                          count_include_pad=False))
        else:
            press = 0
        return pressure+press,temperature+thermal


def log_permeability_context(permeability,well_map):
    """Normalize static per-case input geology; preserve the time axis."""
    logk=permeability.clamp_min(1e-4).log()
    logk=logk-logk[:,0:1,0:1,0:1,0:1]
    static=logk[...,0:1]
    mean=static.mean(dim=(1,2,3,4),keepdim=True)
    scale=static.std(dim=(1,2,3,4),keepdim=True,correction=0).clamp_min(1e-6)
    return torch.stack(((logk-mean)/scale,well_map),dim=-1)

def lift(net, x, g, padding=CAPSULE_PADDING):
    latent = net.fno_core.fc0(x).permute(0,5,1,2,3,4).contiguous()
    latent = torch.nn.functional.pad(latent,padding)
    features = torch.cat((latent,net.global_fusion(g,latent.shape)),dim=1)
    return net.norm_fusion(net.fusion_conv1d(features.flatten(2))).reshape_as(latent)


def unet_skip(block, x):
    b,c,nx,ny,nz,n = x.shape
    moved = x.permute(0,5,1,2,3,4).reshape(b*n,c,nx,ny,nz)
    return block.alpha*block.unet(moved).reshape(b,n,c,nx,ny,nz).permute(0,2,3,4,5,1)


class LocalWellRefinement(nn.Module):
    """Zero-initialized spatial correction from local gradients and distance."""
    def __init__(self, width):
        super().__init__()
        self.local = nn.Conv3d(width+2,8,3,padding=1)
        self.output = nn.Conv3d(8,width,1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, latent, distance, hydraulic):
        b,c,x,y,z,n = latent.shape

        def pack(value):
            return value.permute(0,5,1,2,3,4).reshape(b*n,-1,x,y,z)

        gate = .15+.85*torch.exp(-.5*(distance/.10).square())
        update = self.output(torch.nn.functional.gelu(self.local(pack(
            torch.cat((latent,distance,hydraulic),dim=1)))))
        return gate*update.reshape(b,n,c,x,y,z).permute(0,2,3,4,5,1)


def block_step(block, j, x, skip):
    flux = block.conv_layers[j](x)
    local = block.linear_layers[j](x.flatten(2)).reshape_as(x)
    return torch.nn.functional.gelu(block.norm_layers[j](flux+local+skip))


def decode(block, x, padding=CAPSULE_PADDING):
    t,_,z,_,y,_,h,_ = padding
    x = x[:,:,h:-h,y:-y,z:-z,t:-t].permute(0,2,3,4,5,1)
    return block.fc2(torch.nn.functional.gelu(block.fc1(x))).squeeze(-1)


def initial_residual(delta, anchor):
    return torch.cat((anchor,anchor+delta[...,1:,:]),dim=-2)


class PairedPCNO(nn.Module):
    def __init__(self, coupled=False, width=8, modes=(1,1,1,1), asymmetric=False, spectral_only=False, padding=CAPSULE_PADDING, refinement=False, thermo_front=False):
        super().__init__()
        self.refinement = nn.ModuleList(LocalWellRefinement(width) for _ in range(1 if thermo_front else 2)) if refinement else None
        self.thermo_skip = CausalTemperatureHead(width+9,24,width) if thermo_front else None
        self.front = CausalTemperatureHead(width+11,32,1,dilated=True) if thermo_front else None
        self.pressure = EnhancedP_T_Net(*modes,width,width,train_mode='pres')
        self.temperature = EnhancedP_T_Net(*modes,width,width,train_mode='temp')
        self.padding = padding
        self.spectral_only = spectral_only
        if spectral_only:
            del self.pressure.pressure_net.fno_core.conv.unet
            del self.temperature.temperature_net.fno_core.conv.unet
        bridge = AsymmetricBridge if asymmetric else LatentBridge
        self.bridges = nn.ModuleList(bridge(width) for _ in range(4)) if coupled else None

    def coupled_fields(self, x, g, context, recompute):
        pn, tn = self.pressure.pressure_net, self.temperature.temperature_net
        def run(fn, *args):
            return checkpoint(fn,*args,use_reentrant=False) if recompute else fn(*args)

        p, t = run(lift,pn,x,g,self.padding), run(lift,tn,x,g,self.padding)
        pc, tc = pn.fno_core.conv, tn.fno_core.conv
        ps, ts = run(unet_skip,pc,p), run(unet_skip,tc,t)
        context = torch.nn.functional.pad(context.permute(0,5,1,2,3,4),self.padding)
        for j, bridge in enumerate(self.bridges):
            def stage(p,t,ps,ts,context,j=j,bridge=bridge):
                return bridge(block_step(pc,j,p,ps),block_step(tc,j,t,ts),context)
            p, t = run(stage,p,t,ps,ts,context)
        return torch.stack((decode(pc,p,self.padding),decode(tc,t,self.padding)),dim=-1)

    def v31_fields(self,x,g,context,pn,tn,run):
        raw,mobility,dz,p_scale = context
        p,t = run(lift,pn,x,g,self.padding),run(lift,tn,x,g,self.padding)
        pc,tc = pn.fno_core.conv,tn.fno_core.conv
        nearest=raw[...,8:10].amin(-1).unsqueeze(1)
        distance=torch.nn.functional.pad(nearest,self.padding,value=1.)
        head=p.detach().mean(dim=1,keepdim=True)
        gradient=sum(head.diff(dim=i,prepend=head.narrow(i,0,1)).square() for i in (2,3,4)).sqrt()
        ps=run(unet_skip,pc,p)+run(self.refinement[0],p,distance,gradient)
        for j in range(4):
            p=run(block_step,pc,j,p,ps)
        pressure=decode(pc,p,self.padding)

        velocity=darcy(pressure*p_scale,mobility,dz)
        scaled=[v/1e-6 for v in velocity]
        speed=sum(v.square() for v in scaled).sqrt()
        swept=speed.clone()
        swept[...,0]=0
        swept=swept.cumsum(-1).asinh()
        vx,vy,vz=[v.asinh() for v in scaled]
        logk=log_permeability_context(raw[...,6],raw[...,2])[...,0]
        # The published channel counts have one slot beyond the listed features.
        # Supply zero in that slot rather than adding an undocumented predictor.
        zero=torch.zeros_like(vx)
        common=(vx,vy,vz,swept,logk,raw[...,8],raw[...,9],zero)
        skip_context=torch.stack((*common,speed.asinh()),1)
        ts=run(unet_skip,tc,t)+run(self.thermo_skip,t,torch.nn.functional.pad(skip_context,self.padding))
        for j in range(4):
            t=run(block_step,tc,j,t,ts)
        coarse=decode(tc,t,self.padding)
        derivative=coarse.diff(dim=-1,prepend=coarse[...,:1])
        advection=upwind(coarse,velocity,dz)*31_536_000.
        correction=run(self.front,crop(t,self.padding),torch.stack((coarse,derivative,advection,*common),1))
        return torch.stack((pressure,coarse+correction[:,0]),-1)

    def forward(self, x, g, context=None):
        recompute = self.training and torch.is_grad_enabled() and x.is_cuda
        if self.refinement is not None:
            def run(fn,*args):
                return checkpoint(fn,*args,use_reentrant=False) if recompute else fn(*args)

            pn,tn = self.pressure.pressure_net,self.temperature.temperature_net
            if self.front is not None:
                return self.v31_fields(x,g,context,pn,tn,run)
            p,t = run(lift,pn,x,g,self.padding),run(lift,tn,x,g,self.padding)
            distances = [torch.nn.functional.pad(value,self.padding,value=1.)
                         for value in context.permute(0,5,1,2,3,4).split(1,dim=1)]
            head = p.detach().mean(dim=1,keepdim=True)
            gradient = sum(head.diff(dim=axis,prepend=head.narrow(axis,0,1)).square()
                           for axis in (2,3,4)).sqrt()
            outputs = []
            for state,net,distance,refinement in zip((p,t),(pn,tn),distances,self.refinement):
                block = net.fno_core.conv
                skip = run(unet_skip,block,state)+run(refinement,state,distance,gradient)
                for j in range(4):
                    state = run(block_step,block,j,state,skip)
                outputs.append(decode(block,state,self.padding))
            return torch.stack(outputs,dim=-1)
        if self.bridges is None and (self.spectral_only or self.padding != CAPSULE_PADDING):
            def branch(net):
                def run(fn,*args):
                    return checkpoint(fn,*args,use_reentrant=False) if recompute else fn(*args)

                hidden = run(lift,net,x,g,self.padding)
                block = net.fno_core.conv
                skip = 0 if self.spectral_only else run(unet_skip,block,hidden)
                for j in range(4):
                    hidden = run(block_step,block,j,hidden,skip)
                return decode(block,hidden,self.padding)
            return torch.stack((branch(self.pressure.pressure_net),
                                branch(self.temperature.temperature_net)),-1)
        if self.bridges is not None:
            return self.coupled_fields(x,g,context,recompute)
        if recompute:
            p = checkpoint(self.pressure,x,g,use_reentrant=False)
            t = checkpoint(self.temperature,x,g,use_reentrant=False)
        else:
            p,t = self.pressure(x,g),self.temperature(x,g)
        return torch.stack((p,t),dim=-1)


class SpatialUNet(nn.Module):
    """3-D U-Net with a global embedding of the complete injection schedule."""
    def __init__(self,width):
        super().__init__()
        self.encode = nn.Linear(14+4+21,width)
        self.layers = UNet3D_Lite(width,base_channels=width//2)
        self.decode = nn.Linear(width,2)

    def forward(self,x,g,context=None):
        b,nx,ny,nz,nt,_ = x.shape
        if nt != 21:
            raise ValueError('3-D U-Net expects the complete twenty-year schedule')
        schedule = x[...,3].sum((1,2,3))
        condition = torch.cat((g,schedule),dim=-1)
        condition = condition[:,None,None,None,None].expand(-1,nx,ny,nz,nt,-1)
        encoded = self.encode(torch.cat((x,condition),dim=-1))
        packed = encoded.permute(0,4,5,1,2,3).reshape(b*nt,-1,nx,ny,nz)
        hidden = checkpoint(self.layers,packed,use_reentrant=False) if self.training else self.layers(packed)
        return self.decode(hidden.reshape(b,nt,-1,nx,ny,nz).permute(0,3,4,5,1,2))
