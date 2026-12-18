"""GPU rolling DARTS with past-only updates, per-round immutable predictions and per-cell receipts."""
from replays import *
from models2 import load,setup,SEEDS,SPLIT,torch
from design import inp,manifest,records,static_grid
from gate import features
from thermal import geology,output,npv
from geopce.m4_control import cem
from geopce.m2_geometry import PATTERNS
from contextlib import redirect_stdout,redirect_stderr,chdir
import pandas as pd
class Deadline(Exception):pass
def flags(x,margin,b):
    reasons=[]
    if x['invalid']:reasons.append('invalid')
    if x['min_temp']<100:reasons.append('cold')
    if x['min_prod']<8:reasons.append('producer_BHP')
    if x['drop']+margin[0]>b:reasons.append('drawdown')
    if x['peak']+margin[1]>35:reasons.append('injection_BHP')
    return reasons
def anchor(static,margin,b):
    valid=static[static.pass0]
    if len(valid):
        return int(valid.sort_values(['value','candidate'],ascending=[False,True]).candidate.iloc[0]),False
    x=static.copy()
    x['penalty']=x.invalid*1e4+(-x.slackT).clip(lower=0)/b+(-x.slackP).clip(lower=0)/35+(100-x.min_temp).clip(lower=0)/100+(8-x.min_prod).clip(lower=0)/8
    return int(x.sort_values(['penalty','value','candidate'],ascending=[True,False,True]).candidate.iloc[0]),True
class Decision:
    def __init__(self,search,variant,i,b,seed,stop):
        self.i,self.b,self.seed,self.stop=i,b,seed,stop
        self.search=search
        self.root=D/'decisions'/variant/f'{i:04}'/str(b)/str(seed)
        self.root.mkdir(parents=True,exist_ok=True)
        folder=D/'gate'/variant
        src=folder/f'{i:04}.csv'
        static=pd.read_csv(src)
        static=static[(static.method=='joint95')&(static.budget==b)]
        assert len(static)==77
        self.margin=read(folder/'margins.json')['joint95']
        self.grid=static_grid(i)
        self.choice,self.fallback=anchor(static,self.margin,b)
        self.static=self.grid[self.choice]
        self.staged=(self.static*np.repeat([.87,1.13,.95],[6,8,6])[:,None]).clip(.7,1.3)
        self.rock=inp(i)
        self.depth,self.floor,sha=geology(self.rock)
        with np.load(self.rock) as z:self.temp=z['t'][...,0]
        self.pat=records[i]['pattern']
        self.ids=PATTERNS[self.pat][0]
        self.run_id=hashlib.sha256(json.dumps([variant,i,b,seed,sha,static.run_id.iloc[0],digest(Path(__file__)),digest(manifest)]).encode()).hexdigest()
        file=self.root/'run.json'
        if file.exists():assert read(file)['run_id']==self.run_id
        else:save(file,dict(run_id=self.run_id,case=i,budget=b,seed=seed,variant=variant,margin=self.margin,choice=self.choice,static_fallback=self.fallback))
        self.cache={}
        for _,r in static.iterrows():
            assert arrayid(self.grid[r.candidate])==r.control
            self.cache[r.control]={k:r[k] for k in ['drop','peak','sd_drop','sd_peak','min_temp','min_prod','negative','invalid','value','negative_perf']}
        for f in sorted(self.root.glob('round-*.json')):
            for r in read(f)['rows']:self.cache[r['hash']]=r['prediction']
    def check(self):
        if time.time()>=self.stop:raise Deadline
    def evaluation(self,m):
        h=arrayid(m)
        if h not in self.cache:
            self.check()
            seed=[s(m[None],details=True)[1] for s in self.search]
            w={k:np.stack([x[k][0] for x in seed]) for k in seed[0]}
            x=features(w,self.depth,self.floor)
            for k,v in x.items():
                if not np.isfinite(v):
                    x['invalid']=1
                    x[k]=-1.e30 if k in ('value','min_prod','min_temp') else 1.e30
            self.cache[h]=x
        x=self.cache[h]
        return dict(hash=h,control=m.tolist(),prediction=x,reasons=flags(x,self.margin,self.b))
    def optimize(self,ref,year,cube,tag,rng,rounds):
        bias=np.zeros(len(self.ids))
        if cube is not None:
            cool=np.array([(self.temp[x-8:x+9,y-8:y+9]-cube[x-8:x+9,y-8:y+9,:,1]).mean() for x,y in self.ids])
            bias=np.clip((cool.mean()-cool)/45,-.09,.09)
        rd=0
        def score(plans):
            nonlocal rd
            rd+=1
            if rd==1:plans[1,year:]=self.static[year:]
            plans[-3:,year:]=np.clip(plans[-3:,year:]+bias,.7,1.3)
            assert np.all(plans[:,:year]==ref[:year])
            rows=[dict(slot=k,**self.evaluation(m)) for k,m in enumerate(plans)]
            values=np.array([r['prediction']['value'] for r in rows])
            ok=np.array([not r['reasons'] for r in rows])
            indices=np.flatnonzero(ok)
            elite=indices[np.argsort(values[indices])[-3:]]
            path=self.root/f'round-{tag}-{year:02}-{rd:02}.json'
            if path.exists():assert [r['hash'] for r in read(path)['rows']]==[r['hash'] for r in rows]
            else:save(path,dict(run_id=self.run_id,year=year+1,round=rd,bias=bias.tolist(),rows=rows,elites=elite.tolist(),winner=int(elite[-1]) if len(elite) else None))
            return values,ok
        plan,v,_=cem(score,self.depth,None,None,self.b,rng,ref,prefix=ref[:year],rounds=rounds,population=8,objective=lambda x:x)
        assert rd==rounds
        return np.clip(plan,.7,1.3),not np.isfinite(v)
    def run(self):
        done=self.root/'result.json'
        if done.exists():assert read(done)['run_id']==self.run_id;return
        self.check()
        base=self.evaluation(self.staged)
        ref=self.staged if not base['reasons'] else self.static
        plans=self.root/'plans.json'
        if not plans.exists():
            openplan,fall=self.optimize(ref,0,None,'open',np.random.default_rng(self.seed),60)
            save(plans,dict(run_id=self.run_id,case=self.i,controls=dict(static=self.static.tolist(),staged=self.staged.tolist(),open=openplan.tolist()),staged_reasons=base['reasons'],static_fallback=self.fallback,open_fallback=fall,predictions=dict(static=self.evaluation(self.static),staged=base,open=self.evaluation(openplan))))
        else:assert read(plans)['run_id']==self.run_id
        self.check()
        rng=np.random.default_rng(self.seed)
        committed=ref.copy()
        def policy(year,cube):
            self.check()
            plan,fall=self.optimize(committed,year,cube,'closed',rng,3)
            committed[year:]=plan[year:]
            save(self.root/f'year-{year+1:02}.json',dict(run_id=self.run_id,year=year+1,fallback=fall,action=committed[year].tolist(),selection=self.evaluation(committed)))
            return committed[year]
        out=self.root/'darts'
        if not (out/'simulation-complete.json').exists():
            if out.exists():out.rename(self.root/f'interrupted-{time.time_ns()}')
            with chdir(self.root), (self.root/'solver.log').open('a',buffering=1) as log,redirect_stdout(log),redirect_stderr(log):
                pilot.simulate(SimpleNamespace(output=out,inputs=self.rock,controls=None,pattern=self.pat,seed=0,profile='pilot',years=20),policy=policy)
        info=read(out/'simulation-complete.json')
        years=[read(self.root/f'year-{y:02}.json') for y in range(1,21)]
        assert info['submitted_control']==control(np.asarray([r['action'] for r in years]))
        assert info['geology_sha256']==digest(self.rock)
        with chdir(self.root), (self.root/'audit.log').open('a') as log,redirect_stdout(log),redirect_stderr(log):v=label(out)
        z=output(out)
        np.savez_compressed(self.root/'annual.npz',**z)
        assert len(list(self.root.glob('round-*.json')))==120
        save(done,dict(run_id=self.run_id,closed_NPV=npv(z['net_MW']),n_open=480,n_closed=480,fallbacks=sum(int(r['fallback']) for r in years),**v))
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--resume',required=True,action='store_true')
    p.add_argument('--device',required=True)
    p.add_argument('--variant',required=True)
    p.add_argument('--limit',default=1116,type=int)
    p.add_argument('--stop',required=True,type=int)
    a=p.parse_args()
    torch.cuda.set_device(a.device)
    models=[load(a.variant,s,torch.device(a.device)) for s in SEEDS]
    d=read(manifest)
    order=d['all41'][:1]+d['selected22'][:1]+d['all41'][1:]+d['selected22'][1:]
    n=0
    for seed in d['search_seeds']:
        for b in [10,5,3]:
            for i in order:
                for proj in [True,False]:
                    variant=f'{a.variant}-{int(proj)}'
                    dest=D/'decisions'/variant/f'{i:04}'/str(b)/str(seed)
                    if (dest/'result.json').exists():continue
                    if n>=a.limit or time.time()>a.stop-180:return
                    dest.mkdir(parents=True,exist_ok=True)
                    with (dest/'cell.lock').open('a') as lock:
                        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                        except BlockingIOError:continue
                        if (dest/'result.json').exists():continue
                        print(time.ctime(),'start',variant,i,b,seed,flush=True)
                        search=setup(models,records[i],proj)
                        try:Decision(search,variant,i,b,seed,a.stop).run()
                        except Deadline:return
                        finally:del search
                        n+=1
                        print(time.ctime(),'done',variant,i,b,seed,flush=True)
    print('complete',a.variant,flush=True)
if __name__=='__main__':main()
