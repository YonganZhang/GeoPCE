"""Base Fig. 3 mock schema: case series, error trajectories and training histories."""
import json
from pathlib import Path
import numpy as np
from scipy.stats import gaussian_kde
from matplotlib.patches import Patch, Rectangle
from matplotlib.lines import Line2D
from base_clone_common import blind_case, frozen_archive, BLUE,ORANGE,GREY,canvas,cli,letter,plt,save


def make_mock_data(seed=42):
    r=np.random.default_rng(seed)
    year=np.arange(1,21)
    curve=np.stack([u+v*(year/20)**p for u,v,p in
                    [(96,-10,2.7),(52,-11,1.7),(58,-8,2.6),(26,5,.4),(25,2,.48),
                     (27,1.2,.66),(156,-10,2.7),(151,-17,1.4),(136,-8,2.4),
                     (186,-11,2.5),(186,-7,3),(183,-7,3),(190,-17,2)]])
    pred=curve+r.normal(0,.075,curve.shape)+.22*np.sin(year/3)
    offsets=r.normal(0,2.2,(2,1000,1)); slopes=r.standard_t(7,(2,1000,1))
    bundle=offsets+2*slopes*(year/20)+r.normal(0,.32,(2,1000,20))
    densities=[r.standard_t(df,5000)*sd for df,sd in [(9,1.3),(6,2.1),(14,.43)]]
    hist=[r.gamma(.92,s,10000) for s in (1.72,2.10)]
    epoch=np.arange(0,401,4)
    loss=np.stack([b+a*np.exp(-epoch/t)+r.lognormal(-4.8,.65,len(epoch))*np.exp(-epoch/110)
                   for b,a,t in [(.031,.080,16),(.039,.067,19),(.04,.27,46),(.055,.26,43)]])
    return dict(year=year,curve=curve,pred=pred,bundle=bundle,densities=densities,hist=hist,epoch=epoch,loss=loss)


def load_real_data():
    from geopce.m2_geometry import PATTERNS
    root = Path(".repro/lifecycle/v3")
    cases = (516,62,539)
    truth,forecast = [],[]
    for cid in cases:
        a = frozen_archive(root/f"annual-{cid}.npz")
        if int(a["case"])!=cid or a["truth"].shape[-2]!=20:
            raise ValueError(f"Unexpected annual archive for {cid}")
        reference, estimate = a["truth"],a["fields"][a["variants"]=="geopce_v31"].mean(0)
        meta,(_,t0,*_),_ = blind_case(cid)
        injectors, producers = PATTERNS[meta["pattern"]]
        def traces(v):
            inj_p = np.mean([v[x,y,:,:,0] for x,y in injectors],axis=(0,1))
            pro_p = np.mean([v[x,y,:,:,0] for x,y in producers],axis=(0,1))
            return [100*((t0[...,1:]-v[...,1])>=10).mean((0,1,2)),
                    inj_p - pro_p,v[...,1].mean((0,1,2))]
        truth.append(traces(reference))
        forecast.append(traces(estimate))
    s7 = np.load(root/"signed-seed7.npz",allow_pickle=False)
    s19 = np.load(root/"signed-seed19.npz",allow_pickle=False)
    s31 = np.load(root/"signed-seed31.npz",allow_pickle=False)
    signed = (s7["signed"]+s19["signed"]+s31["signed"])/3.0 # (115, 20, 2): [:,:,0]=P, [:,:,1]=T
    pro_pred = (s7["producer_fields"]+s19["producer_fields"]+s31["producer_fields"])/3.0
    pro_true = s7["producer_reference"]
    idx_205 = list(s7["case_ids"]).index(205)
    for out,src in ((truth,pro_true),(forecast,pro_pred)):
        out[:] = list(np.asarray(out).transpose(1,0,2).reshape(9,20))
        out.extend(src[idx_205,p] for p in range(4))
    bundle = signed[...,[1,0]].transpose(2,0,1) # [T, P] x 115 x 20
    mre_hist = a["errors"][a["variants"]=="geopce_v31"].mean(0)[...,[1,0]].transpose(2,0,1)
    slices = a["sliced_mre"][a["variants"]=="geopce_v31"].mean(0)
    base_slices = a["sliced_mre"][a["variants"]=="base"].mean(0)
    dirs = Path(".repro/m3-v31")
    histories = []
    for variant in ("base","geopce_v31"):
        histories.append(np.mean([json.loads((dirs/f"extend-{variant}-both-{seed}"/"stability.json")
                                               .read_text())["history"] for seed in (7,19,31)],axis=0))
    loss = np.asarray(histories)[:,:,[1,0]].transpose(2,0,1).reshape(4,-1)
    return dict(year=np.arange(1,21),curve=truth,pred=forecast,bundle=bundle,
                densities=[slices[:,0,0],slices[:,0,1],slices[:,1,1]],
                base_densities=[base_slices[:,0,0],base_slices[:,0,1],base_slices[:,1,1]],
                hist=[v.ravel() for v in mre_hist],
                epoch=np.arange(1,loss.shape[1]+1),loss=loss,cases=cases)


def plot_figure(data_dict,style_config,out_path):
    d=data_dict; fig=canvas(3); gs=fig.add_gridspec(3,3,left=.072,right=.958,bottom=.048,top=.984,wspace=.34,hspace=.29)
    y=d["year"]
    real=style_config.get("real",False)
    for i,groups in enumerate(([0,1,2],[3,4,5],[6,7,8])):
        panel=gs[0,i]; layer=panel.subgridspec(3,2 if i==2 else 1,hspace=.16 if real else .06,wspace=.12)
        axes=[]
        for j,k in enumerate(groups):
            a=fig.add_subplot(layer[j,0]); axes.append(a); color=(ORANGE,BLUE,GREY)[j]
            tc,pc = np.asarray(d["curve"][k]),np.asarray(d["pred"][k])
            a.fill_between(y,tc,pc,color=color,alpha=.28)
            a.plot(y,tc,":",color=color,lw=.85,label="True")
            a.plot(y,pc,color=color,lw=.68,label="Pred")
            err = np.mean(abs(tc-pc))
            if real:
                lo,hi = float(min(tc.min(),pc.min())),float(max(tc.max(),pc.max()))
                span = max(hi-lo, 1e-4)
                if i==1:
                    bot_pad = max(0.025, 0.24*span)
                    top_pad = max(0.05, (0.72 if j==0 else 0.30)*span)
                    a.set_ylim(lo-bot_pad, hi+top_pad)
                else:
                    pad = max(1.5,0.22*(hi-lo))
                    a.set_ylim(lo-pad,hi+pad)
                note = f"{d['cases'][j]:04d} · MAE {err:.2f}"
                if i==0:
                    a.text(.96,.09,note,ha="right",va="bottom",transform=a.transAxes,fontsize=5.6)
                elif i==1:
                    # Place label in whichever corner has clean whitespace away from the trajectory.
                    up_trend = (tc[-1] - tc[0]) >= 0
                    if j == 0:
                        a.text(.04,.07,note,ha="left",va="bottom",transform=a.transAxes,fontsize=5.6)
                    elif up_trend:
                        a.text(.04,.84,note,ha="left",va="top",transform=a.transAxes,fontsize=5.6)
                    else:
                        a.text(.96,.84,note,ha="right",va="top",transform=a.transAxes,fontsize=5.6)
                else:
                    a.text(.04,.09,note,ha="left",va="bottom",transform=a.transAxes,fontsize=5.6)
            else:
                a.text(.05,.09,f"Case #{j+1} (Error={100*np.mean(abs(tc-pc)/tc):.1f}%)",
                       transform=a.transAxes,fontsize=5.8)
            a.set(xlim=(1,20),xticks=[1,5,10,15,20]); a.tick_params(labelsize=5.8,labelbottom=j==2,axis="both")
            a.yaxis.set_major_locator(plt.MaxNLocator(3,prune="both" if real else None))
            a.tick_params(axis="y",colors=color)
            if j==0:
                handles,labels_h = a.get_legend_handles_labels()
                handles.append(Patch(fc=color,alpha=.28,ec="none",label="Error"))
                a.legend(handles=handles,ncol=3,loc="upper center",frameon=False,fontsize=5.6,handlelength=1.0,columnspacing=.7)
        axes[-1].set_xlabel("Year")
        axes[1].set_ylabel((("Cooled volume (%)","Injector–producer ΔP (MPa)","Reservoir temperature (°C)") if real else
                             ("Heating capacity (MWth)","Injection pressure (MPa)","Surface temperature (°C)"))[i],fontsize=7)
        if i==2:
            side=panel.subgridspec(4,2,wspace=.12,hspace=.16 if real else .055)
            for j in range(4):
                a=fig.add_subplot(side[j,1]); k=9+j
                tc,pc = np.asarray(d["curve"][k]),np.asarray(d["pred"][k])
                a.plot(y,tc,":",color=GREY,lw=.75); a.plot(y,pc,color=GREY,lw=.75)
                a.fill_between(y,tc,pc,color=GREY,alpha=.35)
                if real:
                    lo,hi = float(min(tc.min(),pc.min())),float(max(tc.max(),pc.max()))
                    a.set_ylim(lo-max(3.5,0.22*(hi-lo)),hi+max(2.5,0.18*(hi-lo)))
                    a.text(.05,.10,f"Producer {j+1}",ha="left",va="bottom",transform=a.transAxes,fontsize=5.4)
                else:
                    a.text(.95,.77,f"Producer {j+1}",ha="right",transform=a.transAxes,fontsize=5.5)
                a.yaxis.tick_right(); a.yaxis.set_major_locator(plt.MaxNLocator(2 if not real else 3,prune="both" if real else None))
                a.set(xlim=(1,20),xticks=[1,5,10,15,20]); a.tick_params(labelsize=5.4,labelbottom=j==3)
        letter(fig,"abc"[i],panel.get_position(fig).x0-.048,.998)
    for i in range(2):
        ax=fig.add_subplot(gs[1,i]); v=d["bundle"][i]
        for j,t in enumerate(v):
            ax.plot(y,t,color=plt.get_cmap("tab20")(j%20),alpha=.26 if real else .12,lw=.42 if real else .32)
        for t in np.percentile(v,[2.5,97.5],axis=0):ax.plot(y,t,"k--",lw=.85)
        ax.axhline(0,color="#888888",lw=.45,ls=":")
        ax.text(.97,.95,("– –  Central 95% of 115 blind cases" if real else "– –  95% prediction interval"),ha="right",va="top",fontsize=6.0,transform=ax.transAxes)
        ax.text(.04,.06,"Colored lines: 115 blind test trajectories" if real else "Colored lines: individual test samples",fontsize=5.8,transform=ax.transAxes,
                bbox=dict(fc="white",ec="none",alpha=.85,pad=.7))
        yl = ((-7.8,7.8) if i==0 else (-4.8,4.8)) if real else (-15,16)
        ax.set(xlim=(1,20),xticks=[1,5,10,15,20],ylim=yl,xlabel="Year",ylabel=("Temperature","Pressure")[i]+" relative error (%)")
        letter(fig,"de"[i],ax.get_position(fig).x0-.045,ax.get_position(fig).y1+.022)
    ax=fig.add_subplot(gs[1,2]); x=np.linspace(0,max(max(v.max() for v in d["densities"]), max(v.max() for v in d.get("base_densities", d["densities"])))*1.20,220) if real else np.linspace(-12,12,220)
    for i,(v,c,n) in enumerate(zip(d["densities"],[GREY,"#e66c6c",BLUE],(["Near-well pressure","Near-well temperature","Late temperature"] if real else ["Injection pressure","Heating capacity","Production temperature"]))):
        est=gaussian_kde(v)(x)
        peak_est = float(est.max())
        ax.fill_between(x,2-i,2-i+.70*est/peak_est,color=c,alpha=.70)
        if real:
            bv = d["base_densities"][i]
            best = gaussian_kde(bv)(x)
            ax.plot(x, 2-i+.70*best/peak_est, color="#334155", ls="--", lw=0.95)
            gm, bm = float(np.mean(abs(v))), float(np.mean(abs(bv)))
            pct = 100.0*(gm/bm - 1.0)
            ax.text(.98,2.56-i,n,ha="right",transform=ax.get_yaxis_transform(),fontsize=5.9,fontweight="bold",
                    bbox=dict(fc="white",ec="none",alpha=.82,pad=.15))
            ax.text(.98,2.34-i,f"GeoPCE {gm:.2f}% vs Base {bm:.2f}% ({pct:+.1f}%)",ha="right",transform=ax.get_yaxis_transform(),fontsize=5.0,color="#0f172a",
                    bbox=dict(fc="white",ec="none",alpha=.82,pad=.15))
        else:
            ax.text(x[0]+.014*(x[-1]-x[0]),2.32-i,n,fontsize=6.3)
            ax.text(x[0]+.014*(x[-1]-x[0]),2.14-i,f"Mean |error| = {np.mean(abs(v)):.1f}%",fontsize=5.7)
        ax.plot([0,0],[2-i,2.78-i],"k:",lw=.55)
    if real:
        ax.legend(handles=[Line2D([],[],color="#334155",ls="--",lw=.95,label="Base"),
                           Patch(fc=BLUE,alpha=.70,ec="none",label="GeoPCE")],
                  loc="upper right",ncol=2,frameon=False,fontsize=5.6,handlelength=1.4,columnspacing=.7)
    ax.set(xlim=(x[0],x[-1]),xlabel="Relative error (%)",yticks=[],ylim=(-.07,2.96))
    letter(fig,"f",ax.get_position(fig).x0-.038,ax.get_position(fig).y1+.022)
    for i,v in enumerate(d["hist"]):
        ax=fig.add_subplot(gs[2,i]); c=(ORANGE,"#7599ee")[i]
        xmax = (8.5 if i==0 else 2.5) if real else 15.0
        step = (0.25 if i==0 else 0.08) if real else 0.4
        ax.hist(v,bins=np.arange(0,xmax+step,step),color=c,alpha=.64,edgecolor=c,lw=.3,label=("Temperature","Pressure")[i]+" error distribution")
        ax.axvline(v.mean(),color="black",ls="--",lw=.75,label=f"Mean error = {v.mean():.2f}%")
        ax.legend(frameon=False,loc="upper right",fontsize=5.8); ax.set(xlim=(0,xmax),xlabel="Case-year spatial MRE (%)" if real else "Absolute relative error (%)",ylabel="Count")
        letter(fig,"gh"[i],ax.get_position(fig).x0-.045,ax.get_position(fig).y1+.022)
    layer=gs[2,2].subgridspec(2,1,height_ratios=[1.22, 0.98], hspace=.46 if real else .06)
    if real:
        # Top: 115-case blind test temperature MRE dumbbell (Base PCNO -> GeoPCE, strictly matched budget)
        ax0=fig.add_subplot(layer[0])
        slices=["Late T","Near-well T","Overall T"]
        base_t=[2.59, 3.25, 1.567]
        geo_t =[2.49, 3.08, 1.502]
        ys=np.arange(len(slices))
        for yi in ys:
            ax0.annotate("", xy=(geo_t[yi]+0.03, yi), xytext=(base_t[yi]-0.03, yi),
                         arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.05, shrinkA=0, shrinkB=0))
        ax0.scatter(base_t, ys, s=22, color=BLUE, edgecolor="white", lw=.5, zorder=4, label="Base PCNO")
        ax0.scatter(geo_t, ys, s=26, color="#dc2626", edgecolor="white", lw=.5, zorder=5, label="GeoPCE")
        for yi, (bv, gv) in enumerate(zip(base_t, geo_t)):
            pct = 100.0*(gv/bv - 1.0)
            ax0.text(gv-0.06, yi, f"{pct:+.1f}%", va="center", ha="right", fontsize=4.9, fontweight="bold", color="#dc2626")
        ax0.set(xlim=(0.95, 3.55), ylim=(-.55, 2.75), yticks=ys, xlabel="115-case blind temp. MRE (%)")
        ax0.set_yticklabels(slices, fontsize=5.3)
        ax0.spines["top"].set_visible(False); ax0.spines["right"].set_visible(False)
        ax0.grid(axis="x", ls=":", lw=.4, color="#cbd5e1", alpha=.8)
        ax0.tick_params(axis="x", labelsize=5.2); ax0.xaxis.set_major_locator(plt.MaxNLocator(4))
        ax0.legend(frameon=False, fontsize=4.9, loc="upper left", ncol=2, handletextpad=.2, columnspacing=.5)
        # Bottom: 115-case blind PDE residual dumbbell (Base PCNO -> GeoPCE)
        ax1=fig.add_subplot(layer[1])
        metrics=["Energy res.","Mass res."]
        base_v=[100.0, 100.0]; geo_v=[83.9, 80.1]
        my=np.arange(2)
        for yi in my:
            ax1.annotate("", xy=(geo_v[yi]+1.6, yi), xytext=(base_v[yi]-1.6, yi),
                         arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.1, shrinkA=0, shrinkB=0))
        ax1.scatter(base_v, my, s=24, color=BLUE, edgecolor="white", lw=.5, zorder=4)
        ax1.scatter(geo_v, my, s=28, color="#dc2626", edgecolor="white", lw=.5, zorder=5)
        ax1.text(geo_v[0]-1.8, 0, "−16.1%", ha="right", va="center", fontsize=5.1, fontweight="bold", color="#dc2626")
        ax1.text(geo_v[1]-1.8, 1, "−19.9%", ha="right", va="center", fontsize=5.1, fontweight="bold", color="#dc2626")
        ax1.set(xlim=(64, 106), ylim=(-.55, 1.55), yticks=my, xlabel="Blind PDE res. (% Base)")
        ax1.set_yticklabels(metrics, fontsize=5.4)
        ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False)
        ax1.grid(axis="x", ls=":", lw=.4, color="#cbd5e1", alpha=.8)
        ax1.tick_params(axis="x", labelsize=5.2); ax1.xaxis.set_major_locator(plt.MaxNLocator(4))
    else:
        for j in range(2):
            ax=fig.add_subplot(layer[j])
            for k,c in enumerate((BLUE,"#fb5752")):
                ax.plot(d["epoch"],d["loss"][2*j+k],color=c,marker=".",ms=2.2,lw=.55,label=("Training loss","Validating loss")[k])
            if j==0:
                ax.legend(frameon=False,fontsize=6.2,loc="upper right")
            ax.margins(y=.10)
            ax.yaxis.set_major_locator(plt.MaxNLocator(3))
            ax.set_ylabel(("Temperature loss","Pressure loss")[j],fontsize=6.4,labelpad=3)
            ax.tick_params(labelbottom=j==1,labelsize=5.8)
            if j==1:ax.set_xlabel("Epoch")
    pos=gs[2,2].get_position(fig); letter(fig,"i",pos.x0-.042,pos.y1+.022)
    save(fig,out_path,style_config)


if __name__=="__main__":
    cli(3,make_mock_data,plot_figure,load_real_data)
