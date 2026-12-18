"""SI units internally. Temperatures in K unless marked C. Steady states, sliding pressure."""
import numpy as np
import CoolProp.CoolProp as cp
from functools import lru_cache
@lru_cache(None)
def turbine(fluid='R245fa',tc=35.,design=95.,rec=.6,step=.25,rating=8.):
    ref=cp.AbstractState('HEOS',fluid)
    def sat(t,x):
        ref.update(cp.QT_INPUTS,x,t+273.15)
        return ref.p(),ref.hmass(),ref.smass()
    def pt(p,t):
        ref.update(cp.PT_INPUTS,p,t+273.15)
        return ref.hmass(),ref.smass()
    def ph(p,h):
        ref.update(cp.HmassP_INPUTS,h,p)
        return ref.T()-273.15
    def ps(p,s):
        ref.update(cp.PSmass_INPUTS,p,s)
        return ref.hmass()
    pl,hg,_=sat(tc,1.)
    _,hl,_=sat(tc,0.)
    h1,s1=pt(pl,tc-3)
    def state(te,ratio):
        p,hf,_=sat(te,0.)
        _,hv,_=sat(te,1.)
        h2=h1+(ps(p,s1)-h1)/.72
        t2=ph(p,h2)
        h3,s3=pt(p,te+4)
        eta=.8*(1-.45*(1-ratio)**2)
        h4=h3-eta*(h3-ps(pl,s3))
        t4=ph(pl,h4)
        assert h4>hg
        reg=rec*max(0,min(h4-pt(pl,max(tc+.01,t2+5))[0],pt(p,min(te-.01,t4-5))[0]-h2))
        hb=h2+reg
        tb=ph(p,hb)
        hd=h4-reg
        w=h3-h4
        q=h3-hb
        reject=hd-h1
        wp=h2-h1
        assert abs(q+wp-w-reject)<1e-6 and hb<hf and hd>=hg
        if reg>0:assert min(t4-tb,ph(pl,hd)-t2)>=5-1e-6
        return [te,p,eta,q,w,wp,reject,reg,tb,h3-hf,h3-hv,hg-h1,hl-h1]
    pd=sat(design,0.)[0]
    kd=np.sqrt((pd**2-pl**2)/(design+277.15))
    md=rating*1e6/state(design,1.)[3]
    rows=[]
    for te in np.arange(tc+10,design+1e-8,step):
        p=sat(te,0.)[0]
        r=np.sqrt((p**2-pl**2)/(te+277.15))/kd
        if r<.20:continue
        rows.append([*state(te,r),md*r])
    te,p,eta,q,w,wp,reject,reg,tb,bubble,dew,vap,liq,m=np.array(rows).T
    # cooling water in at 20 C, allowable rise 8 K, minimum approach 5 K
    rise=np.minimum.reduce([np.full_like(te,8.),(tc-20-5)*reject/vap,(tc-3-20-5)*np.ones_like(te)])
    assert np.all(rise>0)
    cooling=m*reject/(4180*rise)*9.81*18/.75
    a=dict(tev_C=te,p_high_Pa=p,p_low_Pa=np.full_like(p,pl),eta_is=eta,organic_kgs=m,
           admitted_MW=m*q/1e6,shaft_MW=w*m/1e6,gross_MW=.96*w*m/1e6,
           pump_MW=m*wp/.9/1e6,cooling_MW=cooling/1e6,reject_MW=m*reject/1e6,
           recuperated_MW=m*reg/1e6,preheat_C=tb,bubble_MW=m*bubble/1e6,dew_MW=m*dew/1e6,
           condenser_pinch_K=np.minimum(tc-3-20,tc-20-rise*vap/reject))
    assert np.all(a['condenser_pinch_K']>=5-1e-8)
    return a
@lru_cache(None)
def water():
    t=np.arange(5.,260.,.05)
    return t,cp.PropsSI('H','P',10e6,'T',t+273.15,'Water')
def dispatch(T,floor,rate,cap=8.,pinch=5.,**kw):
    a=turbine(**kw)
    t,h=water()
    T,floor,rate=[np.asarray(x,float).reshape(-1) for x in (T,floor,rate)]
    assert len(T)==len(rate)==len(floor) and np.all(rate>0) and np.all((T<t[-1])&(floor>=t[0])&(T>floor))
    hi=np.interp(T,t,h)
    qav=(hi-np.interp(floor,t,h))*rate/1e6
    def temp(q):return np.interp(hi[:,None]-q*1e6/rate[:,None],h,t)
    te=a['tev_C']
    out=temp(a['admitted_MW'])
    dT=np.minimum.reduce([T[:,None]-te-4,temp(a['dew_MW'])-te,temp(a['bubble_MW'])-te,out-a['preheat_C']])
    ok=(dT>=pinch)&(out>=floor[:,None]-1e-7)&(a['admitted_MW']<=cap+1e-9)
    work=a['gross_MW']-a['pump_MW']-a['cooling_MW']
    idx=np.where(ok,work,-np.inf).argmax(1)
    on=ok.any(1)&(work[idx]>0)
    pick=lambda x:x[np.arange(len(idx)),idx]
    r={k:np.where(on,x[idx],0.) for k,x in a.items()}
    r.update(on=on,hot_pinch_K=np.where(on,pick(dT),np.nan),return_C=np.where(on,pick(out),T),
             potential_MW=qav,unrecovered_MW=qav-r['admitted_MW'],cycle_MW=np.where(on,work[idx],0.))
    assert np.min(r['unrecovered_MW'])>-1e-6
    return r
def friction(flow,depth,diam=.18,rho=980.,mu=.00035,rough=.000045,eta=.75):
    v=4*np.abs(flow)/(np.pi*rho*diam**2)
    Re=np.maximum(1.,rho*v*diam/mu)
    f=np.where(Re<2300,64/Re,.25/np.log10(rough/(3.7*diam)+5.74/Re**.9)**2)
    return f*(depth/diam)*.5*v*v*np.abs(flow)/eta/1e6
