"""Base Fig. 5 mock schema: two reservoir populations and drop-class densities."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde
from base_clone_common import blind_case, canvas,cli,letter,save
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
import matplotlib.ticker as mticker

COLORS=["#f69f77","#b6a5cf","#84b3f3","#b2b2b2","#9edafa","#ffce8c","#92cce1","#ffcb87"]
BINS=["#f58f75","#bba8c8","#aaaaaa","#ffce81","#719fec"]


def make_mock_data(seed=42):
    r=np.random.default_rng(seed); out=[]
    for i in range(2):
        mix=r.choice(5,1000,p=[.11,.14,.22,.24,.29])
        heat=r.gamma(4+mix,58/(1+2*i),1000)
        produce=(102 if i else 118)+r.normal(mix*3,9,1000)
        power=heat*r.uniform(.12,.23,1000)
        out.append(dict(mix=mix,heat=heat,power=power,values=[heat,heat*105,power,power*95,
                         produce,r.uniform(14+17*i,32+21*i,1000),produce,r.uniform(28,51,1000)]))
    return {"reservoirs":out,"drop":[r.beta(2.1,4.5,1000)*100,r.beta(1.8,4.8,1000)*100]}


def load_real_data():
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiments"))
    from lifecycle_runner import PLANT
    from geopce.lifecycle import lifecycle
    from geopce.m4_control import power, SECONDS
    reservoirs,drops = [],[]
    keys = ("operation","initial_heat_j","sweep","producer_c","production_kg_s",
            "production_bhp_mpa","injection_kg_s","injection_bhp_mpa")
    for cid in (675,62):
        root = Path(f".repro/lifecycle/static-{cid:04d}-5000")
        seeds = []
        for seed in (7,19,31):
            shards = {key:[] for key in keys}
            for start in range(0,5000,32):
                with np.load(root/f"seed-{seed}-{start:05d}.npz",allow_pickle=False) as a:
                    for key in keys:
                        shards[key].append(a[key])
            seeds.append({key:np.concatenate(parts) for key,parts in shards.items()})
        ensemble = {key:np.mean([d[key] for d in seeds],axis=0) for key in keys}
        operation = ensemble.pop("operation")
        if operation.shape!=(5000,20,6):
            raise ValueError(f"Invalid static scan for {cid:04d}")
        _,_,rock = blind_case(cid)
        outcomes = lifecycle(operation,ensemble,rock[0],PLANT,heat_price=35,electricity_price=60)
        gross,_ = power(operation,rock[0],PLANT)
        net = np.maximum(0,gross*(1-outcomes["annual_pump_ratio"]))
        heat = operation[...,0]
        t = ensemble["producer_c"]
        drop = (100*(t[...,0]-t[...,-1])/t[...,0]).max(axis=-1)
        peak_bhp = ensemble["injection_bhp_mpa"].max(axis=(-2,-1))
        cuts = np.quantile(peak_bhp,[.2,.4,.6,.8])
        mix = np.searchsorted(cuts,peak_bhp)
        edges = np.r_[peak_bhp.min(),cuts,peak_bhp.max()]
        fmt = ".3f" if (edges[-1] - edges[0]) < 0.25 else ".2f"
        band_labels = [f"{edges[k]:{fmt}}–{edges[k+1]:{fmt}}" for k in range(5)]
        hours_gwh = SECONDS/3.6e6
        temperature = operation[:,-1,1]
        pump_ratio = 100.0 * outcomes["annual_pump_ratio"].mean(axis=1)
        reservoirs.append(dict(mix=mix,heat=heat.max(1),power=net.max(1),
            values=[heat.max(1),heat.sum(1)*hours_gwh,net.max(1),net.sum(1)*hours_gwh,
                    temperature,pump_ratio,temperature,pump_ratio],bands=band_labels))
        drops.append(drop)
    return dict(reservoirs=reservoirs,drop=drops)


def _pad_ylim(ax, vals_list, top_frac=0.44, bot_frac=0.10):
    lo = min(float(np.min(v)) for v in vals_list)
    hi = max(float(np.max(v)) for v in vals_list)
    span = max(hi - lo, 1e-6)
    ax.set_ylim(lo - bot_frac * span, hi + top_frac * span)


def plot_figure(data_dict,style_config,out_path):
    real=style_config.get("real",False)
    fig=canvas(5)
    gs=fig.add_gridspec(4,3,left=.086 if real else .042,right=.972 if real else .977,
                        bottom=.042 if real else .038,top=.968 if real else .969,
                        width_ratios=(1.02,1.0,2.14) if real else (1,1,2.18),
                        wspace=.66 if real else .51,hspace=.30 if real else .29)
    res=data_dict["reservoirs"]
    labels=["Installed heating capacity (MWth)","Total thermal energy (GWh)","Installed power capacity (MWe)",
            "Total electrical energy (GWh)","Production temperature (°C)","Injection pressure (MPa)",
            "Production temperature (°C)","Injection pressure (MPa)"]
    if real:
        labels[:8] = ["Peak useful heat (MWth)","Total useful heat (GWh)","Peak net power (MWe)",
                      "Exported power (GWh)","Year-20 wellhead (°C)",r"Parasitic pump ratio $\eta_{\mathrm{pump}}$ (%)",
                      "Year-20 wellhead (°C)",r"Parasitic pump ratio $\eta_{\mathrm{pump}}$ (%)"]
    for i in range(8):
        ax=fig.add_subplot(gs[i%4,i//4]); c=COLORS[i]
        group=(0,1) if i<4 else (0,) if i<6 else (1,)
        values=[res[j]["values"][i] for j in group]
        dual_cd = real and i in (2,3)
        if dual_cd:
            art=ax.boxplot(values[:1],positions=[1],widths=.47,patch_artist=True,showmeans=True,
                           showfliers=False,medianprops=dict(color="#444444",lw=.8),
                           meanprops=dict(marker="o",mfc="black",mec="black",markersize=2.2),
                           boxprops=dict(facecolor=c,edgecolor="#777777",lw=.75),
                           whiskerprops=dict(color="#777777",lw=.75),
                           capprops=dict(color="#777777",lw=.75))
            ax.set_xlim(.48,2.52)
            _pad_ylim(ax,[values[0]],top_frac=.52,bot_frac=.12)
            right=ax.twinx()
            right.boxplot(values[1:2],positions=[2],widths=.47,patch_artist=True,showmeans=True,
                          showfliers=False,medianprops=dict(color="#444444",lw=.8),
                          meanprops=dict(marker="o",mfc="black",mec="black",markersize=2.2),
                          boxprops=dict(facecolor=c,hatch="\\",edgecolor="#555555",lw=.75),
                          whiskerprops=dict(color="#555555",lw=.75),
                          capprops=dict(color="#555555",lw=.75))
            _pad_ylim(right,[values[1]],top_frac=.52,bot_frac=.12)
            right.set_ylabel(f"{labels[i]}\n(Reservoir 2, right axis)",color="#475569",fontsize=5.8,labelpad=3)
            right.tick_params(axis="y",colors="#475569",labelsize=6.1)
            right.yaxis.set_major_locator(mticker.MaxNLocator(4))
        else:
            art=ax.boxplot(values,positions=np.arange(len(group))+1,widths=.47,patch_artist=True,showmeans=True,
                           showfliers=False,medianprops=dict(color="#444444",lw=.8),
                           meanprops=dict(marker="o",mfc="black",mec="black",markersize=2.2),
                           boxprops=dict(edgecolor="#777777",lw=.75),whiskerprops=dict(color="#777777",lw=.75),
                           capprops=dict(color="#777777",lw=.75))
            for j,b in enumerate(art["boxes"]):
                b.set_facecolor(c)
                if j==1 or i in (6,7):b.set_hatch("\\")
        if i in (4,6):
            ax.set_xlim(.48,2.52)
            right=ax.twinx()
            drop_vals = data_dict["drop"][0 if i==4 else 1]
            right.boxplot(drop_vals,positions=[2],widths=.47,patch_artist=True,
                          showmeans=True,showfliers=False,
                          boxprops=dict(facecolor="#a6d7e0",edgecolor="#777777",lw=.7),
                          meanprops=dict(marker="o",mfc="black",mec="black",ms=2.2),
                          medianprops=dict(color="#333333"))
            right.set(ylabel="Temperature drop (%)")
            if real:
                _pad_ylim(right,[drop_vals],top_frac=.52,bot_frac=.12)
            else:
                right.set_ylim(0,100)
            right.yaxis.label.set(color="#5599af",size=6.5)
            right.tick_params(axis="y",colors="#5599af",labelsize=6.1)
        if i in (4,6) and real:
            positions=[1.5]
            xlabels=[f"Reservoir {group[0]+1}"]
            ax.tick_params(axis="x",length=0)
        elif i in (4,6):
            positions=[1,2]
            xlabels=["Reservoir 1","Reservoir 2"]
        else:
            positions=np.arange(len(group))+1
            xlabels=[f"Reservoir {min(j,1)+1}" for j in group]
        ax.set(xticks=positions,xticklabels=xlabels)
        ax.set_ylabel(labels[i],labelpad=3)
        ax.tick_params(axis="y",colors=c,labelsize=6.5)
        ax.yaxis.label.set_color(c); ax.yaxis.label.set_size(7.3); ax.tick_params(axis="x",labelsize=6.8)
        if not real and i in (1,3):ax.ticklabel_format(axis="y",style="sci",scilimits=(3,3))
        if real:
            if not dual_cd:
                _pad_ylim(ax,values,top_frac=.52 if i>=4 else .48,bot_frac=.12)
        else:
            ax.margins(y=.13)
        ax.yaxis.set_major_locator(mticker.MaxNLocator(4 if real else 5))
        leg_loc = "upper left" if (real and i<4 and np.median(values[1])>np.median(values[0])) else "upper right"
        ax.legend(handles=[Patch(fc=c,ec="#777777",label="25–75%"),
                          Line2D([],[],color="#777777",marker="|",label="1.5 IQR",lw=.7),
                          Line2D([],[],color="#444444",label="Median",lw=.7),
                          Line2D([],[],ls="",marker="o",color="black",ms=2,label="Mean")],
                  loc=leg_loc,ncol=2 if real else 1,frameon=False,fontsize=5.8,
                  labelspacing=.14,columnspacing=.7,handlelength=1.2)
        pos=ax.get_position()
        letter(fig,"abcdefgh"[i],.007 if (real and i<4) else pos.x0-.036,pos.y1+.023)
    for row in range(4):
        panel=gs[row,2]; sub=panel.subgridspec(2,1,height_ratios=(.17,1),hspace=0)
        ax=fig.add_subplot(sub[1]); rug=fig.add_subplot(sub[0],sharex=ax)
        d=res[row//2]; key=("heat","power")[row%2]; vals=d[key]
        if real:
            vmin = float(np.quantile(vals,.006)) if row==3 else float(vals.min())
            vmax = float(vals.max())
            pad = .05*(vmax-vmin)
            x=np.linspace(vmin-pad,vmax+pad,250)
            kdes=[gaussian_kde(vals[d["mix"]==k])(x) for k in range(5)]
            peak=max(float(kde.max()) for kde in kdes)
            for k,color in enumerate(BINS):
                cloud=vals[d["mix"]==k]; kde=kdes[k]*(0.66/peak)
                ax.fill_between(x,kde,color=color,alpha=.34,lw=.6,edgecolor=color,
                                label=d["bands"][k])
                rug.eventplot(cloud,lineoffsets=k+.5,linelengths=.66,colors=color,linewidths=.5,alpha=.78)
        else:
            x=np.linspace(max(0,np.quantile(vals,.001)-8),np.quantile(vals,.996)*1.07,250)
            for k,color in enumerate(BINS):
                cloud=vals[d["mix"]==k]; kde=gaussian_kde(cloud)(x); kde*=.51/max(kde)*(1-.08*k)
                ax.fill_between(x,kde,color=color,alpha=.34,lw=.54,edgecolor=color,label=(">40%","30–40%","20–30%","10–20%","<10%")[k])
                rug.eventplot(cloud,lineoffsets=k+.5,linelengths=.66,colors=color,linewidths=.55,alpha=.81)
        rug.set(ylim=(0,5),yticks=[]); rug.tick_params(axis="x",bottom=False,labelbottom=False)
        ax.set(xlim=(x[0],x[-1]),ylim=(0,1.18 if real else .95),
               xlabel=(("Peak useful heat (MWth)","Peak net power (MWe)") if real else ("Installed heating capacity (MWth)","Installed power capacity (MWe)"))[row%2],
               ylabel="Density")
        ax.tick_params(labelsize=6.5)
        ax.text(.04 if (real and row==3) else .04 if real else .13,.89,f"Reservoir {row//2+1}",transform=ax.transAxes,fontsize=7.3)
        ax.legend(loc="upper left" if (real and row==3) else "upper right",
                  bbox_to_anchor=(.02,.83) if (real and row==3) else (1.0,1.0),
                  ncol=2,title="Peak injector BHP (MPa)" if real else "ΔT · temperature drop",
                  title_fontsize=5.8,fontsize=5.4 if real else 5.7,frameon=False,columnspacing=.65)
        pos=panel.get_position(fig); letter(fig,"ijkl"[row],pos.x0-.028,pos.y1+.023)
    save(fig,out_path,style_config)


if __name__=="__main__":
    cli(5,make_mock_data,plot_figure,load_real_data)
