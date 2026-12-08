"""Batch schedule search for a frozen reservoir surrogate."""
from dataclasses import dataclass

import numpy as np
import torch

from .data import CONTROLS, normalize_global
from .models import PDE_F
from .physics import bounded_pde_inputs, conservative_production, water_viscosity
from .wellbore import interpolate_cp, liquid_wellhead

YEARS = 20
SECONDS = 365*86400
THREE = np.repeat([.88,1.12,.95],[6,8,6])


def limits(operation, drawdown):
    heat, temp, qin, qout, pin, pout = np.moveaxis(operation,-1,0)
    return (np.isfinite(operation).all(axis=(-1,-2)) & (temp.min(axis=-1)>=100)
            & (pin.max(axis=-1)<=35) & (pout.min(axis=-1)>=8)
            & ((temp[:,0]-temp.min(axis=-1))<=drawdown)
            & (heat.min(axis=-1)>0) & (qout.min(axis=-1)>0)
            & (qout<=2*qin).all(axis=-1))


def power(operation, depth, plant):
    heat,temp,qin,qout,pin,pout = np.moveaxis(operation,-1,0)
    load = np.clip(heat/plant.design_heat_mw,0,1)
    efficiency = np.clip(1-(273.15+plant.sink_c)/(273.15+temp),0,1)*plant.carnot_fraction
    gross = np.minimum(heat,plant.design_heat_mw)*efficiency*(1-plant.part_load_penalty*(1-load)**2)
    hydro = plant.density_kg_m3*9.81*depth/1e6
    pump = ((pin-hydro+plant.delivery_pressure_mpa).clip(min=0)*qin
            +(hydro+plant.delivery_pressure_mpa-pout).clip(min=0)*qout)/(plant.density_kg_m3*plant.pump_efficiency)
    return gross,pump


def value(operation, depth, plant, prices, *, protect=True):
    """Price columns are positive and signed negative price-hours, then covered hours."""
    gross,pump = power(operation,depth,plant)
    net = gross-pump
    positive,negative,hours = prices.T
    balance = np.minimum(net,0) if protect else net
    loss = (-net*negative).clip(min=0) if not protect else np.zeros_like(net)
    cash = net*positive+balance*negative-plant.annual_fixed_opex*np.minimum(hours/8760,1)
    return (cash/(1+plant.discount_rate)**np.arange(1,21)).sum(axis=-1)-plant.capex,loss.sum(axis=-1)


@dataclass
class Search:
    model: torch.nn.Module
    raw: torch.Tensor
    rock: torch.Tensor
    normalizer: tuple
    batch: int = 4

    @torch.inference_mode()
    def __call__(self, schedules, *, details=False):
        outputs = []
        diagnostics = []
        xm,xs,gm,gs,*_ = self.normalizer
        depth = self.rock[0]
        thickness = self.rock[3]
        dz = thickness/5
        table = self.model.cp_table
        base = self.raw
        initial_temp = base[...,0,1].max()
        injector_mask = (base[...,0,3]!=0).any(dim=2)
        injectors = injector_mask.nonzero().tolist()
        producers = (base[...,0,5]!=0).any(dim=2).nonzero().tolist()
        schedules = np.asarray(schedules)
        if (schedules.ndim not in (2,3) or not len(schedules) or schedules.shape[1]!=YEARS
                or (schedules.ndim==3 and schedules.shape[2]!=len(injectors))
                or not np.isfinite(schedules).all() or (schedules<=0).any()):
            raise ValueError("Expected positive annual multipliers with optional injector axis")
        for start in range(0,len(schedules),self.batch):
            rates = torch.as_tensor(schedules[start:start+self.batch], device=base.device,dtype=base.dtype)
            raw = base.expand(len(rates),*base.shape).clone()
            rates = torch.cat((rates[:,:1],rates),dim=1)
            if rates.ndim==2:
                raw[...,3] *= rates[:,None,None,None,:]
            else:
                for well,(i,j) in enumerate(injectors):
                    raw[:,i,j,:,:,3] *= rates[:,:,well].unsqueeze(1)
            global_ = self.rock.expand(len(rates),-1)
            x = (raw-xm)/xs
            for ch in CONTROLS:
                x[...,ch].masked_fill_(raw[...,ch]==0,0)
            pred = self.model.physical_units(self.model(dict(spatial=raw,features=x,global_original=global_,
                parameters=normalize_global(global_,gm,gs))))
            pressure,temp = bounded_pde_inputs(pred)
            rho = PDE_F.den(pressure*1000,temp).clamp(500,2000)
            inject = raw[...,1:,3]*(1001.7/86400)
            pwf = -raw[...,1:,5]/1000
            active = pwf>0
            index = 2*torch.pi*raw[...,1:,6]*9.86923e-16*dz/np.log(.249*np.sqrt(200/np.pi)/.0762)
            conductance = index*rho[...,1:]/water_viscosity(temp[...,1:]).clamp_min(1e-4)
            production = conservative_production(rho,raw[...,7]*100*dz,inject,conductance*active,SECONDS)
            inlet = raw[...,1:,4].amax(dim=(1,2,3))
            heads, flows, heat, pin, pout, qin = [],[],[],[],[],[]
            for i,j in injectors:
                valid = raw[:,i,j,:,1:,3]>0
                qin.append(inject[:,i,j].sum(1))
                pin.append(((pressure[:,i,j,:,1:]+inject[:,i,j]/conductance[:,i,j]/1e6)
                           *valid).sum(1)/valid.sum(1))
            for i,j in producers:
                valid = active[:,i,j]
                q = production[:,i,j].sum(1)
                t = (temp[:,i,j,:,1:]*valid).sum(1)/valid.sum(1)
                p = pwf[:,i,j].sum(1)/valid.sum(1)
                h,_ = liquid_wellhead(t,p,q,depth,initial_temp/depth,table)
                heat.append(q*interpolate_cp(p,h,table)*(h-inlet)/1e6)
                heads.append(h)
                flows.append(q)
                pout.append(p)
            total = torch.stack(flows).sum(0)
            wellhead = (torch.stack(heads)*torch.stack(flows)).sum(0)/total.clamp_min(1e-6)
            values = torch.stack((torch.stack(heat).sum(0),wellhead,inject.sum((1,2,3)),
                                  total,torch.stack(pin).amax(0),torch.stack(pout).amin(0)),dim=-1)
            outputs.append(values.cpu().numpy())
            if details:
                initial = raw[...,0,1]
                cooling = initial[...,None]-temp[...,1:]
                porosity = raw[...,0,7]
                volumetric_capacity = (1-porosity)*self.rock[1]+porosity*rho[...,0]*4180
                stored = (volumetric_capacity*(initial-inlet[:,None,None,None,0]).clamp_min(0)
                          ).sum((1,2,3))*100*dz
                diagnostics.append(dict(
                    sweep=(cooling>=10).float().mean((1,2,3)).cpu().numpy(),
                    initial_heat_j=stored.cpu().numpy(),
                    producer_c=torch.stack(heads,dim=1).cpu().numpy(),
                    production_kg_s=torch.stack(flows,dim=1).cpu().numpy(),
                    production_bhp_mpa=torch.stack(pout,dim=1).cpu().numpy(),
                    injection_kg_s=torch.stack(qin,dim=1).cpu().numpy(),
                    injection_bhp_mpa=torch.stack(pin,dim=1).cpu().numpy(),
                ))
        operation = np.concatenate(outputs)
        if not details:
            return operation
        return operation,{key:np.concatenate([d[key] for d in diagnostics]) for key in diagnostics[0]}


def respect_envelope(candidates, envelope, prefix):
    """Clip only uncommitted actions to a shared cumulative throughput cap."""
    actions=candidates.copy()
    for year in range(prefix,YEARS):
        remaining=envelope[year]-actions[:,:year].sum(axis=1)
        actions[:,year]=np.minimum(actions[:,year],remaining).clip(.70,1.30)
    return actions


def cem(evaluate, depth, plant, prices, drawdown, rng, reference, *, prefix=(), rounds=3,
        population=8, envelope=None):
    """Search online using only the objective passed by the caller."""
    width = YEARS-len(prefix)
    mean = reference[len(prefix):].copy()
    std = np.full(width,.18)
    best_score = -np.inf
    best = reference.copy()
    top_unsafe = False
    top_score = -np.inf
    for _ in range(rounds):
        suffix = np.clip(rng.normal(mean,std,(population-2,width)),.70,1.30)
        candidates = np.vstack((best,np.r_[prefix,mean],np.column_stack((
            np.broadcast_to(prefix,(population-2,len(prefix))),suffix))))
        if envelope is not None:
            candidates=respect_envelope(candidates,envelope,len(prefix))
        operation = evaluate(candidates)
        score,_ = value(operation,depth,plant,prices)
        safe = limits(operation,drawdown)
        if envelope is not None:
            safe &= (candidates.cumsum(axis=1)<=envelope+1e-8).all(axis=1)
        winner = np.argmax(score)
        if score[winner] > top_score:
            top_score,top_unsafe = score[winner],not safe[winner]
        feasible = np.flatnonzero(safe)
        if len(feasible):
            chosen = feasible[np.argsort(score[feasible])[-3:]]
            if score[chosen[-1]]>best_score:
                best_score,best = float(score[chosen[-1]]),candidates[chosen[-1]].copy()
            tail = candidates[chosen,len(prefix):]
            mean = tail.mean(axis=0)
            std = np.maximum(.05,tail.std(axis=0))
        else:
            std = np.maximum(.06,std*.65)
    return best,best_score,top_unsafe
