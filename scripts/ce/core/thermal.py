from orc import dispatch,friction,water
import numpy as np
from functools import lru_cache
from pathlib import Path
from common2 import *
@lru_cache(maxsize=300)
def geology(path):
    with np.load(path) as data:
        return float(data['rock'][0]),float(data['ti'][...,0].max()),digest(Path(path))
def npv(net):
    return float(np.dot(8760*60*np.asarray(net)-35000,1.07**-np.arange(1.,21))-2e6)
def evaluate(w,depth,floor,**options):
    q=w['production_kg_s']
    t=w['producer_c']
    inj=w['injection_kg_s']
    pi=w['injection_bhp_mpa']
    po=w['production_bhp_mpa']
    qtot=q.sum(0)
    assert (q>0).all() and np.all(inj>0)
    tt,hh=water()
    assert np.all((t>tt[0])&(t<tt[-1]))
    tin=np.interp((q*np.interp(t,tt,hh)).sum(0)/qtot,hh,tt)
    r=dispatch(tin,np.broadcast_to(floor,tin.shape),qtot,**options)
    h=990*9.81*depth/1e6
    lift=((h+.5-po).clip(min=0)*q).sum(0)/(990*.75)
    pump=((pi-h+.5).clip(min=0)*inj).sum(0)/(990*.75)
    r.update(lift_MW=lift,injection_MW=pump,net_MW=r['cycle_MW']-lift-pump,hot_C=tin,flow_kgs=qtot)
    return r
def real(path):
    with np.load(path/'annual-operation.npz') as z,np.load(path/'well-labels.npz') as v:
        return dict(**z,producer_c=v['Temp_wh'].astype(float)),v['Heat_wh'].sum(0)/1e6
def simple(q,t):
    return np.minimum(q,8.)*.5*(1-298.15/(273.15+t))*(1-.25*(1-(q/8).clip(0,1))**2)
def output(path):
    meta=read(path/'simulation-complete.json')
    dep,floor,sha=geology(meta['custom_inputs'])
    assert sha==meta['geology_sha256']
    w,q=real(path)
    row=evaluate(w,dep,floor)
    t=(w['producer_c']*w['production_kg_s']).sum(0)/row['flow_kgs']
    row['old_heat_MW']=q
    row['old_net_MW']=simple(q,t)-row['lift_MW']-row['injection_MW']
    row['matched_simple_MW']=simple(row['potential_MW'],row['hot_C'])-row['lift_MW']-row['injection_MW']
    row['year']=np.arange(1,21)
    row['min_T_C']=w['producer_c'].min(0)
    row['peak_MPa']=w['injection_bhp_mpa'].max(0)
    row['drop_C']=(w['producer_c'][:,0:1]-w['producer_c']).max(0)
    for diameter in (.14,.18,.22):
        loss=friction(w['production_kg_s'],dep,diameter).sum(0)
        row['net_D%d'%round(1000*diameter)]=row['net_MW']-loss
    for eta in (.6,.9):
        row['net_eta%d'%round(100*eta)]=row['cycle_MW']-(row['lift_MW']+row['injection_MW'])*.75/eta
    return row
