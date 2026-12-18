from design import *
from thermal import *
import pandas as pd,argparse
def truth(i):
    if i in CASES:
        hist=pd.read_csv(Path(os.environ['K'])/'data/static231.csv')
        hist=hist[hist.case==i].sort_values('candidate')
        paths=[Path(read(Path(os.environ['E'])/'static'/x/'result.json')['path']) for x in hist.key]
    else:
        paths=[D/'physics'/f'{i:04}-{arrayid(m)}'/'darts' for m in static_grid(i)]
    rows=[]
    for p in paths:
        info=read(p/'simulation-complete.json')
        h=arrayid(info['submitted_control']['injection'])
        w,_=real(p)
        d=output(p)
        rows.append(dict(control=h,obsD=d['drop_C'].max(),obsP=d['peak_MPa'].max(),obsT=d['min_T_C'].min(),obsB=w['production_bhp_mpa'].min(),NPV=npv(d['net_MW'])))
    return pd.DataFrame(rows)
def score(gate,obs):
    f=gate.merge(obs,on='control',validate='many_to_one')
    assert len(f)==len(gate)
    rows=[];logs=[]
    for (name,b),x in f.groupby(['method','budget']):
        true=(x.obsD<=b)&(x.obsP<=35)&(x.obsT>=100)&(x.obsB>=8)
        for fraction in (0,5,10):
            ask=x.position<=(len(x)*fraction//100)
            admit=x.pass0.where(~ask,true)
            fp=admit&~true;fr=~admit&true
            y=x[admit].copy()
            y['estimated']=y.value.where(~ask,y.NPV)
            win=y.sort_values(['estimated','candidate'],ascending=[False,True]).iloc[0] if len(y) else None
            ratio=lambda a,z:a.sum()/z.sum() if z.sum() else None
            rows.append(dict(method=name,budget=b,percent=fraction,case=x.case.iloc[0],calls=int(ask.sum()),n=len(x),eligible=true.sum(),admit=admit.sum(),false_pass=fp.sum(),false_reject=fr.sum(),FP_unsafe=ratio(fp,~true),FR_safe=ratio(fr,true),FP_admitted=ratio(fp,admit),mean_retained_NPV=x.loc[admit&true,'NPV'].mean(),winner=None if win is None else win.candidate,chosen_NPV=None if win is None else win.NPV,chosen_safe=None if win is None else true[win.name]))
            logs.append(x.assign(percent=fraction,queried=ask,admitted=admit,safe=true))
    return pd.DataFrame(rows),pd.concat(logs)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--resume',action='store_true',required=True)
    p.add_argument('--variant',default='geopce_v31-1')
    p.add_argument('--full',action='store_true')
    args=p.parse_args()
    root=D/'gate'/args.variant
    design=read(manifest)
    items=[]
    for i in (design['all41']+design['selected22'] if args.full else CASES):
        frozen=root/f'{i:04}.csv'
        stem=digest(frozen)+digest(Path(__file__))[:10]
        item=root/f'scored-{i:04}-{stem}.csv'
        if not item.exists():
            g=pd.read_csv(frozen)
            rows,logs=score(g,truth(i))
            logs.to_csv(item.with_suffix('.slots.csv'),index=False)
            rows.to_csv(item.with_suffix('.tmp'),index=False)
            item.with_suffix('.tmp').replace(item)
        items.append(pd.read_csv(item))
    pd.concat(items).to_csv(root/('summary-full.csv' if args.full else 'summary-three.csv'),index=False)
