"""Base Fig. 6 mock schema: 1,000 indexed trials per reservoir."""
import json
from pathlib import Path
import pandas as pd
import numpy as np
from scipy.stats import gaussian_kde
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.colors import BoundaryNorm,ListedColormap
from base_clone_common import BLUE,ORANGE,canvas,cli,letter,plt,save


def make_mock_data(seed=42):
    r=np.random.default_rng(seed); pools=[]
    for j in range(2):
        n=1000
        heat=(6.7 if j==0 else 11.5)+r.gamma(5 if j==0 else 2.35,1.0 if j==0 else 3.55,n)
        heat=np.minimum(heat,(16.2 if j==0 else 38.5)-r.uniform(0,.7,n))
        power=(.067 if j==0 else .122)+r.gamma(3.2,.012 if j==0 else .021,n)
        power=np.minimum(power,(.155 if j==0 else .34)-r.uniform(0,.004,n))
        shutdown=r.random(n)<.26
        score=10*(1-np.clip(.66*(heat-np.percentile(heat,1))/(np.percentile(heat,98)-np.percentile(heat,1))+
                            .34*(power-power.min())/(np.percentile(power,98)-power.min()),0,1))
        score=10*(score/10)**2.1
        drop=np.clip(r.beta(2.4,3.8,n)*.9,.08,.80)
        pools.append(dict(heat=heat,power=power,shutdown=shutdown,score=score,drop=drop,jitter=r.uniform(.04,1,(2,n))))
    return {"pools":pools}


def area(drop):
    return 3+184*np.asarray(drop)**1.65


def cloud(ax,values,jitter,color,label,*,show_legend=True,ylim=None):
    kde=gaussian_kde(values)(values)
    ax.boxplot(values,positions=[.39],widths=[.29],patch_artist=True,showmeans=True,showfliers=False,
               meanprops=dict(marker="s",mfc="black",mec="black",ms=2.2),
               boxprops=dict(facecolor=color,alpha=.56,edgecolor="#555555",lw=.7),
               medianprops=dict(color="#222222",lw=.72),
               whiskerprops=dict(lw=.72,color="#555555"),capprops=dict(lw=.72,color="#555555"))
    ax.scatter(.69+.23*kde/kde.max()*jitter,values,s=2.2,color=color,alpha=.70,linewidths=0)
    ax.set(xlim=(.04,1.03),xticks=[])
    ax.set_ylabel(label,labelpad=2)
    if ylim is not None:
        ax.set_ylim(*ylim)
    else:
        ax.margins(y=.18)
    ax.yaxis.label.set_color(color)
    ax.tick_params(axis="y",colors=color,labelsize=6.8)
    handles=[Patch(fc=color,alpha=.56,ec="#555555",label="25–75%"),
             Line2D([],[],color="#555555",ls="-",marker="|",label="1.5 IQR",lw=.7),
             Line2D([],[],color="#333333",lw=.7,label="Median"),
             Line2D([],[],color="black",ls="",marker="s",ms=2.2,label="Mean"),
             Line2D([],[],color=color,ls="",marker=".",ms=4,label="Sample distributions")]
    if show_legend:
        ax.legend(handles=handles,loc="upper left",frameon=False,ncol=2,fontsize=5.6,
                  handlelength=1.55,columnspacing=.55,labelspacing=.12,borderaxespad=.3)


def load_real_data():
    rng = np.random.default_rng(42)
    pools = []
    for cid in (675,62):
        root = Path(f".repro/lifecycle/static-{cid:04d}-5000")
        table = pd.read_csv(root/"surrogate-static.csv").sort_values("candidate")
        if not np.array_equal(table.candidate,np.arange(5000)):
            raise ValueError(f"Missing static schemes for {cid:04d}")
        all_rep = pd.read_csv("experiments/lifecycle-darts-strategy-replays.csv")
        replays = [
            all_rep[(all_rep["case_id"] == cid) & (all_rep["policy"] == pol)].copy()
            for pol in ("static", "three-stage", "feedback")
        ]
        mcols = [c for c in table.columns if "multiplier" in c]
        mvals = table[mcols].to_numpy()
        alloc_cv = 100.0 * mvals.std(axis=1) / mvals.mean(axis=1)
        for rep_df in replays:
            cvs = []
            for key_v in rep_df["key"]:
                ctrl = json.loads((root / f"{key_v}-control.json").read_text())
                arr = np.asarray(ctrl["injection"], dtype=float)
                cvs.append(float((100.0 * arr.std(axis=-1) / arr.mean(axis=-1)).mean()))
            rep_df["alloc_cv"] = cvs
        uniformity = pd.Series(1.0 - mvals.std(axis=1) / mvals.mean(axis=1), index=table.index)
        score_heat = 10.0 * table.heat_npv.rank(pct=True)
        score_power = 10.0 * table.power_npv.rank(pct=True)
        composite = 10.0 * (
            0.35 * table.heat_npv.rank(pct=True)
            + 0.35 * table.power_npv.rank(pct=True)
            + 0.30 * uniformity.rank(pct=True)
        ).rank(pct=True)
        pools.append(dict(heat=table.lcoh.to_numpy(),power=table.lcoe.to_numpy(),
            alloc_cv=alloc_cv,
            heat_npv=table.heat_npv.to_numpy()/1e6,power_npv=table.power_npv.to_numpy()/1e6,
            shutdown=~np.isfinite(table.lcoe),score=composite.to_numpy(),
            score_heat=score_heat.to_numpy(),score_power=score_power.to_numpy(),
            drop=table.end_drawdown_c.clip(lower=0).to_numpy()/5,jitter=rng.uniform(.04,1,(2,len(table))),
            top=table[table.safe].nlargest(10,"power_npv").candidate.to_numpy(),
            frontier={key:table.index[table[flag]].to_numpy()
                      for key,flag in (("heat","pareto_heat"),("power","pareto_power"))},
            replays=replays,case=cid))
    return {"pools":pools}


def _place_top_labels(ax, xs, ys, ranks):
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    xr, yr = max(x1 - x0, 1e-6), max(y1 - y0, 1e-6)
    placed = []
    # Candidate offsets in points (dx, dy)
    candidates = [
        (0, 10), (0, -10), (9, 10), (-9, 10), (9, -10), (-9, -10),
        (0, 17), (0, -17), (15, 13), (-15, 13), (15, -13), (-15, -13),
        (0, 24), (20, 18), (-20, 18), (0, -24), (20, -18), (-20, -18),
    ]
    order = np.argsort(xs)
    for idx in order:
        px, py, rk = float(xs[idx]), float(ys[idx]), int(ranks[idx])
        nx, ny = (px - x0) / xr, (py - y0) / yr
        chosen = candidates[0]
        for dx, dy in candidates:
            # Approximate shift in normalized axes coords (fig ~8x8 in, panel ~5.5x1.8 in)
            tx = nx + dx * 0.0024
            ty = ny + dy * 0.0072
            if ty < 0.06 or ty > 0.88 or tx < 0.02 or tx > 0.84:
                continue
            if all(abs(tx - ox) > 0.028 or abs(ty - oy) > 0.065 for ox, oy in placed):
                chosen = (dx, dy)
                placed.append((tx, ty))
                break
        else:
            tx = nx + chosen[0] * 0.0024
            ty = max(0.07, min(0.87, ny + chosen[1] * 0.0072))
            placed.append((tx, ty))
        va = "bottom" if chosen[1] >= 0 else "top"
        arrow = dict(arrowstyle="-", lw=0.45, color="#333333", shrinkA=0, shrinkB=2) if (abs(chosen[0]) > 4 or abs(chosen[1]) > 11) else None
        ax.annotate(str(rk), (px, py), xytext=chosen, textcoords="offset points",
                    ha="center", va=va, fontsize=5.4, fontweight="bold", color="#111111",
                    arrowprops=arrow, zorder=7)


def plot_figure(data_dict,style_config,out_path):
    real=style_config.get("real",False)
    fig=canvas(6); g=fig.add_gridspec(2,2,left=.068 if real else .054,right=.934 if real else .94,
                                      bottom=.042 if real else .037,top=.946 if real else .949,
                                      wspace=.19 if real else .155,hspace=.26 if real else .245,
                                      width_ratios=(.37,1))
    cmap=ListedColormap(plt.get_cmap("RdBu_r")(np.linspace(.10,.86,10))*.83+.17)
    norm=BoundaryNorm(np.arange(11),cmap.N)
    for row,d in enumerate(data_dict["pools"]):
        n=len(d["heat"]); index=np.arange(1,n+1)
        xlim = (-160,6100) if real else (-70,1070)
        ticks = [0,1000,2000,3000,4000,5000,5520] if real else np.arange(0,n+1,n//5)
        xtick_labels = ["0","1000","2000","3000","4000","5000","DARTS"] if real else None
        if real:
            power_min = min(d["power"].min(),*(t.lcoe.min() for t in d["replays"]))
            power_hi = float(np.quantile(d["power"],0.97)) if row==1 else float(max(d["power"].max(),*(t.lcoe.max() for t in d["replays"])))
            span_p = power_hi - power_min
            power_ylim = (power_min - 0.14*span_p, power_hi + (0.14 if row==1 else 0.14)*span_p)
        left=g[row,0].subgridspec(2,1,hspace=.13 if real else .0)
        right=g[row,1].subgridspec(2,1,hspace=.10) if real else g[row,1].subgridspec(3,1,height_ratios=(1,.87,.13),hspace=0)
        units=("LCOH ($ MWh⁻¹)","LCOE ($ MWh⁻¹)" if real else "LCOE ($ kWh⁻¹)")
        for i,key in enumerate(("heat","power")):
            ax=fig.add_subplot(left[i]); mask=np.ones(n,dtype=bool) if i==0 else ~d["shutdown"]
            c_ylim = power_ylim if (real and row==1 and i==1) else None
            cloud(ax,d[key][mask],d["jitter"][i][mask],(BLUE,ORANGE)[i],units[i],ylim=c_ylim)
            if real and i==1:
                ax.yaxis.set_major_locator(plt.MaxNLocator(4,prune="upper" if row==0 else None))
            if i==0:ax.set_title(f"Reservoir {row+1} · {d['case']:04d}" if real else f"Reservoir {row+1}",loc="left",fontsize=8,pad=5)
        axes=[fig.add_subplot(right[j]) for j in range(2 if real else 3)]
        top=d["top"] if real else np.argsort(d["score"])[-10:][::-1]
        for j,(ax,key) in enumerate(zip(axes[:2],("heat","power"))):
            values=d[key]
            mask=np.ones(n,dtype=bool) if j==0 else ~d["shutdown"]
            color_vals = (d["score_heat"] if j==0 else d["score_power"]) if real else d["score"]
            x_vals = d["alloc_cv"] if real else index
            ax.scatter(x_vals[mask],values[mask],c=color_vals[mask],s=area(d["drop"][mask]),
                       cmap=cmap,norm=norm,lw=0,alpha=.74)
            if real:
                ax.set(ylabel=units[j])
                if j == 1:
                    ax.set_xlabel("Between-injector variation in rate multipliers (%)", fontsize=6.8)
                ax.xaxis.set_major_locator(plt.MaxNLocator(5))
            else:
                ax.set(xlim=xlim,ylabel=units[j],xticks=ticks)
            ax.tick_params(labelbottom=(j==1 and real),labelsize=6.6 if real else 6.8,axis="both")
            ax.tick_params(axis="y",colors=(BLUE,ORANGE)[j]); ax.yaxis.label.set_color((BLUE,ORANGE)[j])
            if real:
                if j==1:
                    y_lo_p, y_hi_p = power_ylim
                    ax.set_ylim(y_lo_p, y_hi_p)
                else:
                    h_min = min(float(values.min()), *(float(t.lcoh.min()) for t in d["replays"]))
                    h_max = max(float(values.max()), *(float(t.lcoh.max()) for t in d["replays"]))
                    y_lo_p, y_hi_p = h_min - 0.14*(h_max - h_min), h_max + 0.14*(h_max - h_min)
                    ax.set_ylim(y_lo_p, y_hi_p)
                frontier = d["frontier"][key]
                ax.scatter(x_vals[frontier],values[frontier],marker="D",s=18,edgecolor="#111111",
                           facecolor="none",lw=.75,zorder=4)
                for policy,replays in enumerate(d["replays"]):
                    metric = replays["lcoh" if j==0 else "lcoe"]
                    rx = replays["alloc_cv"]
                    if policy == 0:
                        ax.scatter(rx,metric,s=28,marker="^",edgecolor="white",facecolor="#205e8a",lw=.55,zorder=6)
                    elif policy == 1:
                        ax.scatter(rx,metric,s=48,marker="o",edgecolor="#ba5e45",facecolor="none",lw=1.05,zorder=7)
                    else:
                        ax.scatter(rx,metric,s=24,marker="s",edgecolor="white",facecolor="#48865c",lw=.55,zorder=8)
            else:
                ax.margins(y=.14)
                valid_top = [k for k in top if mask[k]]
                valid_ranks = [r_i for r_i,k in enumerate(top,1) if mask[k]]
                for k in valid_top:
                    ax.scatter(index[k],values[k],facecolor="none",edgecolor="#333333",linewidth=.52,
                               s=area(d["drop"][k])+14,zorder=5)
                for rank,k in zip(valid_ranks,valid_top):
                    ax.annotate(str(rank),(index[k],values[k]),xytext=(0,-5-4*(rank%2)),
                                textcoords="offset points",ha="center",va="top",fontsize=5.8,zorder=6)
        if real:
            axes[0].text(.02,.96,"Diamonds: 5,000-scheme static Pareto frontier   |   Markers: open-DARTS replays",
                         transform=axes[0].transAxes,fontsize=5.5,va="top",
                         bbox=dict(fc="white",ec="none",alpha=.85,pad=.3),zorder=8)
            darts_handles = [
                Line2D([],[],ls="",marker="^",ms=5.2,mfc="#205e8a",mec="white",mew=.4,label="DARTS Static"),
                Line2D([],[],ls="",marker="o",ms=5.5,mfc="none",mec="#ba5e45",mew=1.0,label="DARTS 3-stage"),
                Line2D([],[],ls="",marker="s",ms=4.8,mfc="#48865c",mec="white",mew=.4,label="DARTS Agent (GeoPCE)"),
            ]
            axes[1].legend(handles=darts_handles,loc="upper right",ncol=3,frameon=True,
                           facecolor="white",edgecolor="none",framealpha=.88,fontsize=5.8,
                           handletextpad=.2,columnspacing=.7,borderpad=.25)
        else:
            axes[1].text(.02,.96,"1–10: Top cases with the highest total scores",
                         transform=axes[1].transAxes,fontsize=6.9,va="top")
            zero=axes[2]
            zero.scatter(index[d["shutdown"]],np.zeros(d["shutdown"].sum()),color=cmap(0),alpha=.75,
                         s=area(d["drop"][d["shutdown"]]),lw=0)
            zero.set(xlim=xlim,ylim=(-.25,.25),xticks=ticks,yticks=[0],xlabel="Case index")
            zero.tick_params(labelsize=7)
            zero.spines["top"].set_visible(False); axes[1].spines["bottom"].set_visible(False)
            for x in (0,1):
                for dy in (-.016,.016):
                    axes[1].plot([x-.021,x+.021],[-.035+dy,.015+dy],color="#666666",lw=.62,
                                 transform=axes[1].transAxes,clip_on=False)
        bbox=g[row,1].get_position(fig); yy=bbox.y1+.010
        fig.text(bbox.x0+.11,yy+.012,("Temperature drop (°C):" if real else "Temperature drop:"),ha="center",fontsize=7)
        scale=fig.add_axes([bbox.x0+.20,yy,.37,.032]); scale.axis("off"); scale.set(xlim=(0,9),ylim=(0,1))
        for k,p in enumerate(range(80,0,-10),1):
            scale.scatter(k,.28,s=area(p/100)*.58,facecolor="white",edgecolor="#444444",lw=.7)
            scale.text(k,.73,(f"{p/20:g}°" if real else f"{p}%"),ha="center",fontsize=6.7)
        bar=fig.add_axes([bbox.x1+.012,bbox.y0,.025,bbox.height*.94])
        c=fig.colorbar(plt.cm.ScalarMappable(norm=norm,cmap=cmap),cax=bar,ticks=np.arange(11))
        c.ax.tick_params(labelsize=6.5,length=0); c.outline.set_visible(False)
        c.ax.set_title("Objective\nscore / 10" if real else "Total\nscore",fontsize=6.6 if real else 7,pad=4)
        ll=g[row,0].get_position(fig)
        letter(fig,"ac"[row],.005,ll.y1+.023); letter(fig,"bd"[row],bbox.x0-.055,bbox.y1+.023)
    save(fig,out_path,style_config)


if __name__=="__main__":
    cli(6,make_mock_data,plot_figure,load_real_data)
