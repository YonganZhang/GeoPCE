"""Local thermo-hydraulic features and causal temperature corrections."""
import torch
from torch import nn
from torch.nn import functional as F


def shifted(x,axis,offset):
    indices=(torch.arange(x.size(axis),device=x.device)+offset).clamp(0,x.size(axis)-1)
    return x.index_select(axis,indices)


def darcy(pressure,mobility,dz):
    """m/s, reservoir axes X/Y/Z and a trailing annual axis."""
    pressure=pressure.detach()
    spacing=(10.,10.,dz)
    return tuple(-mobility*ratio*(shifted(pressure,i,1)-shifted(pressure,i,-1))/(2*h)
                 for i,h,ratio in zip((1,2,3),spacing,(1.,1.,.1)))


def upwind(temperature,velocity,dz):
    forcing=0
    for i,v,h in zip((1,2,3),velocity,(10.,10.,dz)):
        back=temperature-shifted(temperature,i,-1)
        forward=shifted(temperature,i,1)-temperature
        forcing=forcing+torch.where(v>=0,v*back,v*forward)/h
    return -forcing


def crop(value,padding):
    t,_,z,_,y,_,x,_=padding
    return value[:,:,x:-x,y:-y,z:-z,t:-t]


class CausalTemperatureHead(nn.Module):
    def __init__(self,in_channels,width,out_channels,dilated=False):
        super().__init__()
        spatial=[nn.Conv3d(in_channels,width,3,padding=1)]
        if not dilated:
            spatial.append(nn.GroupNorm(8,width))
        spatial.append(nn.GELU())
        if dilated:
            spatial.extend([nn.Conv3d(width,width,3,padding=(2,2,1),dilation=(2,2,1)),nn.GELU()])
        self.spatial=nn.Sequential(*spatial)
        self.temporal=nn.Conv1d(width,width,3)
        self.output=nn.Conv3d(width,out_channels,1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self,latent,features):
        b,_,x,y,z,t=latent.shape
        value=torch.cat((latent,features),1).permute(0,5,1,2,3,4).reshape(b*t,-1,x,y,z)
        value=self.spatial(value)
        width=value.size(1)
        value=value.reshape(b,t,width,x*y*z).permute(0,3,2,1).reshape(-1,width,t)
        value=self.temporal(F.pad(value,(2,0)))
        value=value.reshape(b,x*y*z,width,t).permute(0,3,2,1).reshape(b*t,width,x,y,z)
        out=self.output(value)
        return out.reshape(b,t,-1,x,y,z).permute(0,2,3,4,5,1)


def scheduled_lr(step,steps_per_epoch):
    import math

    epoch=step/steps_per_epoch
    if epoch<2:
        return 3e-5+(2.5e-4-3e-5)*epoch/2
    if epoch<20:
        return 3e-6+(2.5e-4-3e-6)*.5*(1+math.cos(math.pi*(epoch-2)/18))
    return 2e-6
