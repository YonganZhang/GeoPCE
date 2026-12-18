"""Frozen selection stage. The physical labels of test candidates are read by score_gate.py only."""
import argparse, math
import pandas as pd
from design import *
from thermal import evaluate,npv,geology
def features(w,depth,floor):
    t=w['producer_c']
    q=w['production_kg_s']
    p=w['injection_bhp_mpa']
    safe_keys=['producer_c','production_kg_s','injection_bhp_mpa','production_bhp_mpa','injection_kg_s']
    valid=all(np.isfinite(w[k]).all() for k in safe_keys) and not np.any(w['invalid_field'])
    mean={k:w[k].mean(0) for k in safe_keys}
    d=(t[:,:,:1]-t).max((1,2))
    m=p.max((1,2))
    dr=(mean['producer_c'][:,:1]-mean['producer_c']).max()
    valid=bool(valid and (mean['production_kg_s']>0).all() and (mean['producer_c']>floor).all())
    value=npv(evaluate(mean,depth,floor)['net_MW']) if valid else -1e30
    return dict(drop=float(dr),peak=float(mean['injection_bhp_mpa'].max()),sd_drop=float(d.std(ddof=1)),sd_peak=float(m.std(ddof=1)),
                min_temp=float(mean['producer_c'].min()),min_prod=float(mean['production_bhp_mpa'].min()),negative=int((q<=0).sum()),
                invalid=int(not valid),value=value,negative_perf=int(np.sum(w['neg_perf'])))
def predict(path,i):
    dep,floor,_=geology(inp(i))
    with np.load(path) as z:
        assert str(z['run_id'])==path.stem and np.array_equal(z['seeds'],[7,19,31]) and arrayid(z['m'])==path.stem.split('-')[-1]
        return features(dict(z),dep,floor)
def calibrate(folder):
    rows=[]
    for i,m in cal():
        k=f'{i:04}-{arrayid(m)}'
        ref=read(D/'calibration_cpu'/k/'result.json')
        assert ref['run_id']==k
        z=predict(folder/f'{i:04}-cal-{arrayid(m)}.npz',i)
        rows.append(dict(reservoir=i,pattern=records[i]['pattern'],true_drop=ref['max_drawdown_c'],true_peak=ref['max_injector_bhp_mpa'],**z))
    f=pd.DataFrame(rows)
    assert len(f)==123 and np.isfinite(f[['drop','peak']].values).all()
    f['errT']=f.true_drop-f['drop']
    f['errP']=f.true_peak-f.peak
    r=read(Path('experiments/lifecycle-safety.json'))
    margins={'legacy':[r['drawdown_c'],r['injector_mpa']]}
    for target in (90,95):
        for tests,label in [(1,'marginal'),(2,'joint')]:
            k=math.ceil(124*(1-(100-target)/(100*tests)))
            margins[label+str(target)]=np.sort(f[['errT','errP']].values,axis=0)[k-1].clip(min=0).tolist()
    return f,margins
def route(frame,margin,budget=10):
    f=frame.copy()
    f['slackT']=budget-margin[0]-f['drop'];f['slackP']=35-margin[1]-f.peak
    valid=(f.invalid==0)&(f.min_temp>=100)&(f.min_prod>=8)
    f['pass0']=valid&(f.slackT>=0)&(f.slackP>=0)
    # distance to the nearer standardized limiting face, with 0.1 C/0.05 MPa floors.
    f['signed_distance']=np.minimum(f.slackT/(f.sd_drop+.1),f.slackP/(f.sd_peak+.05))
    f['priority']=1/(1+abs(f.signed_distance))+.25*f.value.rank(pct=True)
    f['position']=999
    pools=[f[valid&(f.pass0==ok)].sort_values(['priority','candidate'],ascending=[False,True]).index.tolist() for ok in (True,False)]
    for j in range(len(f)):
        pool=pools[j%2] or pools[1-j%2]
        if not pool:break
        f.loc[pool.pop(0),'position']=j+1
    return f
def generate(variant,full):
    folder=D/'forecasts'/variant
    out=D/'gate'/variant
    out.mkdir(exist_ok=True,parents=True)
    f,ms=calibrate(folder)
    f.to_csv(out/'calibration.csv',index=False)
    save(out/'margins.json',ms)
    cfg=read(manifest)
    for i in (cfg['all41']+cfg['selected22'] if full else CASES):
        files=sorted(folder.glob(f'{i:04}-s*.npz'))
        assert len(files)==77
        freeze=hashlib.sha256((digest(Path(__file__))+digest(D/'thermal.py')+digest(D/'orc.py')+digest(out/'margins.json')+''.join(digest(x) for x in files)).encode()).hexdigest()
        dest=out/f'{i:04}.csv'
        if dest.exists() and pd.read_csv(dest).run_id.eq(freeze).all():continue
        data=pd.DataFrame([dict(case=i,candidate=int(x.stem.split('-')[1][1:]),control=x.stem.split('-')[2],run_id=freeze,**predict(x,i)) for x in files])
        assert list(data.candidate)==list(range(77))
        pd.concat([route(data,margin,b).assign(method=key,budget=b) for key,margin in ms.items() for b in [3,5,10]]).to_csv(dest.with_suffix('.tmp'),index=False)
        dest.with_suffix('.tmp').replace(dest)
        print(i,freeze,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--resume',action='store_true',required=True)
    p.add_argument('--full',action='store_true')
    p.add_argument('--variant',default='geopce_v31-1')
    a=p.parse_args()
    generate(a.variant,a.full)
