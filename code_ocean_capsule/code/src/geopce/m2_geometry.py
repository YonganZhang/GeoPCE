"""Deterministic geometry and well schedules shared by simulation and ML."""
import hashlib

from iapws import IAPWS97
import numpy as np

PATTERNS = {
    '1+1': ([(20,40)],[(60,40)]),
    '1+4': ([(40,40)],[(18,18),(18,62),(62,18),(62,62)]),
    '2+2': ([(20,25),(20,55)],[(60,25),(60,55)]),
    '4+1': ([(18,18),(18,62),(62,18),(62,62)],[(40,40)]),
}


def case(pattern, seed, profile='pilot'):
    rng=np.random.default_rng(seed)
    i,j,k=np.indices((80,80,5))
    perm=90*np.exp(.35*np.sin(i/11+rng.random())+.28*np.cos(j/12+rng.random())+.06*k)
    poro=(.19+.02*np.sin(i/11)*np.cos(j/8)).astype(np.float64)
    if profile == 'pilot':
        depth,thickness,temp0,p0,total,temperature_in,production=2450.,225.,155.,21800.,24.,65.,19500.
    else:
        depth,thickness,temp0,total,temperature_in=rng.uniform([1850,150,110,18,48],[3000,330,175,32,72])
        p0=(depth-thickness)*rng.uniform(9.4,10.5)
        production=p0-2600
        perm*=rng.uniform(.65,1.5)
        poro*=rng.uniform(.85,1.12)
    p=np.broadcast_to((p0+(460 if profile=="pilot" else thickness/5*10.22)*k)[...,None],(80,80,5,21))
    t=np.broadcast_to((temp0+5*k)[...,None],p.shape)
    q,ti,pwf=(np.zeros(p.shape) for _ in range(3))
    injectors, producers=PATTERNS[pattern]
    for x,y in injectors:
        q[x,y,1:4,:]=86400*total/(1001.7*len(injectors))
        ti[x,y,1:4,:]=temperature_in
    for x,y in producers:
        pwf[x,y,1:4,:]=-production
    sat=IAPWS97(T=float(t.max())+273.15,x=0).P
    margin=float(-pwf[pwf<0].max()/1000-sat)
    if margin<=1:
        raise ValueError('Pre-simulation phase margin fails')
    years=np.arange(20)
    if profile=='constant':
        controls=np.ones(20)
    elif profile=='three-stage':
        low,high=rng.uniform(.65,.90),rng.uniform(1.10,1.30)
        controls=np.r_[np.linspace(low,high,6),np.full(9,high),np.linspace(high,low,5)]
    elif profile=='dynamic':
        controls=rng.uniform(.70,1.30,20)
    else:
        controls=1+.20*np.sin(years*1.3)+.1*np.cos(years/3)
    geology=np.stack((perm,poro))
    fingerprint=hashlib.sha256(geology.astype('<f8').tobytes()).hexdigest()
    inputs=(p,t,q,ti,pwf,perm[...,None],poro[...,None])
    return inputs,(depth,2.45e6,195000.,thickness),controls,fingerprint,margin


def apply_control(fields, multipliers, production_delta_mpa):
    """Apply a bounded annual BHP perturbation to active producers."""
    modifiers = np.asarray(multipliers,dtype=float)
    delta = np.asarray(production_delta_mpa,dtype=float)
    p,t,q,ti,pwf,k,phi=fields
    injectors = np.argwhere((q[...,0]!=0).any(axis=2))
    if (modifiers.shape not in ((20,),(20,len(injectors))) or delta.shape!=(20,)
            or not np.isfinite(delta).all()
        or not ((modifiers>=.70)&(modifiers<=1.30)).all() or (np.abs(delta)>.20).any()):
        raise ValueError('Control is outside the prototype search bounds')
    if modifiers.ndim==2:
        q = q.copy()
        factors = np.vstack((modifiers[:1],modifiers))
        for well,(i,j) in enumerate(injectors):
            q[i,j] *= factors[:,well]
        modifiers = np.ones(20)
    pwf = np.where(pwf!=0,pwf-1000*np.r_[delta[0],delta],0.)
    sat=IAPWS97(T=float(t.max())+273.15,x=0).P
    if -pwf[pwf<0].max()/1000<=sat+1:
        raise ValueError('Production BHP violates the liquid-phase margin')
    return (p,t,q,ti,pwf,k,phi),modifiers
