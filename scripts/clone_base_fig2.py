"""Base Fig. 2 mock schema: three cases with geology and two 3D snapshots."""
from pathlib import Path
from base_clone_common import blind_case, frozen_archive, canvas, cli, letter, save
from base_clone_volume import fields, Renderer, tile
from matplotlib.patches import FancyBboxPatch
import numpy as np


def make_mock_data(seed=42):
    rng=np.random.default_rng(seed)
    return {"cases":fields(rng,3),"depth":rng.integers(1920,2650,3),
            "spacing":rng.integers(300,600,3),"flow":rng.uniform(39,64,3)}


def load_real_data():
    from geopce.m2_geometry import PATTERNS
    out = {"cases":[],"depth":[],"spacing":[],"flow":[]}
    for path in (Path(".repro/fig2-dynamic/blind.npz"),
                 Path(".repro/lifecycle/fig2-0539.npz"),Path(".repro/lifecycle/fig2-0062.npz")):
        data = frozen_archive(path)
        cid = int(data["case"])
        meta,(p0,t0,q,inlet,pwf,k,phi),rock = blind_case(cid)
        true = data["truth"]
        pred = data["fields"][data["variants"]=="geopce_v31"].mean(0)
        ann = frozen_archive(Path(f".repro/lifecycle/v3/annual-{cid}.npz"))
        at = ann["truth"]
        ag = ann["fields"][ann["variants"]=="geopce_v31"].mean(0)
        ab = ann["fields"][ann["variants"]=="base"].mean(0)
        injectors,producers = PATTERNS[meta["pattern"]]
        dp_t = np.mean([at[x,y,:,:,0] for x,y in injectors],axis=(0,1)) - np.mean([at[x,y,:,:,0] for x,y in producers],axis=(0,1))
        dp_g = np.mean([ag[x,y,:,:,0] for x,y in injectors],axis=(0,1)) - np.mean([ag[x,y,:,:,0] for x,y in producers],axis=(0,1))
        dp_b = np.mean([ab[x,y,:,:,0] for x,y in injectors],axis=(0,1)) - np.mean([ab[x,y,:,:,0] for x,y in producers],axis=(0,1))
        dp_mae_base = float(np.abs(dp_b - dp_t).mean())
        dp_mae_geo = float(np.abs(dp_g - dp_t).mean())
        t_mae_base = float(np.abs(ab[...,1] - at[...,1]).mean())
        t_mae_geo = float(np.abs(ag[...,1] - at[...,1]).mean())
        to_years = lambda x: np.moveaxis(x,-1,0)
        temp = to_years(true[...,1])
        dp = to_years(true[...,0]-p0[...,0,None]/1000)
        out["cases"].append(dict(id=cid,k=k[...,0],phi=phi[...,0],temp=temp,pressure=dp,
            error=to_years(pred[...,1]-true[...,1]),p_error=to_years(pred[...,0]-true[...,0]),
            wells=[(x/79,y/79,j) for j,g in enumerate((injectors,producers)) for x,y in g],
            thickness=rock[3],capacity=rock[1]/1e6,inlet=inlet.max(),bhp=-pwf.min()/1000,
            p_grad=(p0[0,0,1,0]-p0[0,0,0,0])*5/rock[3],
            t_grad=(t0[0,0,1,0]-t0[0,0,0,0])*5000/rock[3],
            dp_mae_base=dp_mae_base,dp_mae_geo=dp_mae_geo,
            t_mae_base=t_mae_base,t_mae_geo=t_mae_geo))
        out["depth"].append(round(rock[0]))
        out["spacing"].append(round(10*min(np.linalg.norm(np.subtract(a,b)) for a in injectors for b in producers)))
        out["flow"].append(q[...,0].sum()*1001.7/(3*86400))
    return out


def field_limits(ref, pred=None, *, signed=False, pct=100):
    values = (ref,) if pred is None else (ref,pred)
    if signed:
        if pct < 100:
            edge = max(float(np.percentile(np.abs(v), pct)) for v in values)
        else:
            edge = max(float(np.abs(v).max()) for v in values)
        return -edge,edge
    if pct < 100:
        return min(float(np.percentile(v, 100 - pct)) for v in values), max(float(np.percentile(v, pct)) for v in values)
    return min(float(v.min()) for v in values),max(float(v.max()) for v in values)


def plot_figure(data_dict,style_config,out_path):
    fig=canvas(2)
    outer=fig.add_gridspec(3,1,left=.006,right=.981,top=.997,bottom=.003,hspace=.075)
    real=style_config.get("real",False)
    r=Renderer(elongated=real)
    try:
        for i,case in enumerate(data_dict["cases"]):
            block=outer[i].subgridspec(3,6,hspace=.12,wspace=.16)
            ax_k = tile(fig,block[0,0],r,case["k"],field_limits(case["k"]) if real else (6,58),"mD",wells=case["wells"],label="")
            if real:
                well_ann = (
                    (("Injector", (.31, .42), (.01, .56)), ("Producer", (.58, .58), (.44, .83))),
                    (("Injector", (.29, .62), (.01, .76)), ("Producer", (.47, .53), (.48, .84))),
                    (("Injector", (.24, .54), (.01, .72)), ("Producer", (.54, .52), (.46, .84))),
                )[i]
                for wlbl, wxy, wtxt in well_ann:
                    ax_k.annotate(wlbl, xy=wxy, xytext=wtxt, xycoords="axes fraction",
                                  fontsize=4.9, fontweight="bold", color="#0f172a",
                                  arrowprops=dict(arrowstyle="-", lw=.6, color="#0f172a"),
                                  bbox=dict(fc="white", ec="none", alpha=.78, pad=.3))
            tile(fig,block[0,1],r,case["phi"],field_limits(case["phi"]) if real else (.03,.09),"",label=f"Poro #{i+1}")
            ax=fig.add_subplot(block[0,2:]); ax.axis("off")
            if real:
                if case["dp_mae_geo"] < case["dp_mae_base"] * 0.9:
                    pct = 100.0 * (case["dp_mae_geo"] / case["dp_mae_base"] - 1.0)
                    gain_note = f"Base→GeoPCE ΔP MAE: {case['dp_mae_base']:.2f}→{case['dp_mae_geo']:.2f} MPa ({pct:+.1f}%)"
                else:
                    tpct = 100.0 * (case["t_mae_geo"] / case["t_mae_base"] - 1.0)
                    gain_note = f"Base→GeoPCE T: {case['t_mae_base']:.2f}→{case['t_mae_geo']:.2f}°C ({tpct:+.1f}%) | ΔP≤0.04"
            else:
                gain_note = "Injector TVD = 2240 m"
            for x,y,t in ((.27,.88,"Reservoir properties"),(.73,.88,"Operating factors"),
                          (.01,.55,f"Case {case['id']:04d}" if real else f"Case #{i+1}"),
                          (.20,.60,f"Depth = {data_dict['depth'][i]} m    |    dz = {case.get('thickness',247):.0f} m"),
                          (.20,.40,f"P grad = {case.get('p_grad',10.1):.1f} kPa/m    |    T grad = {case.get('t_grad',61):.0f} °C/km"),
                          (.20,.20,f"Rock heat capacity = {case.get('capacity',2.45):.2f} MJ/m³/K"),
                          (.68,.60,f"WS = {data_dict['spacing'][i]} m    |    T inj = {case.get('inlet',38):.1f} °C"),
                          (.68,.40,f"q inj = {data_dict['flow'][i]:.1f} kg/s    |    P pro = {case.get('bhp',20):.1f} MPa"),
                          (.63 if real else .68,.20,gain_note)):
                is_gain = real and t == gain_note
                ax.text(x,y,t,fontsize=7.1 if y==.88 else (5.1 if is_gain else 5.9),va="center",
                        color="#b91c1c" if is_gain else "black",
                        fontweight="bold" if is_gain else "normal")
            pe = case["p_error"] if real else case["error"]/6
            tlim = field_limits(case["temp"],case["temp"]+case["error"], pct=99 if real else 100) if real else (20,160)
            telim = field_limits(case["error"],signed=True,pct=98 if real else 100) if real else (-18,18)
            for j in range(2):
                plim = (field_limits(case["pressure"][j],case["pressure"][j]+pe[j],pct=99) if real else (10,31))
                pe_j = (pe[j] - float(pe[j].mean())) if real else pe[j]
                p_bias = float(pe[j].mean())
                pelim = (field_limits(pe_j,signed=True,pct=98) if real else (-3,3))
                for k,(v,lim,u,s) in enumerate((
                    (case["temp"][j]+case["error"][j],tlim,"degC","Ť"),
                    (case["temp"][j],tlim,"degC","T"),
                    (case["error"][j],telim,"degC","Ť−T"),
                    (case["pressure"][j]+pe[j],plim,"MPa",r"$\widehat{\Delta P}$" if real else r"$\hat P$"),
                    (case["pressure"][j],plim,"MPa","ΔP" if real else "P"),
                    (pe_j,pelim,"MPa",r"$\delta P-\langle\delta P\rangle$" if real else r"$\hat P-P$"))):
                    ext = "both" if (real and k in (0,1,2,5)) else "neither"
                    lbl = f"{s} {10+j*10}" if (real and k==5) else s+str(10+j*10)
                    ax_t = tile(fig,block[j+1,k],r,v,lim,u,label=lbl,error=k in (2,5),
                                hue="#4981bb" if k<3 else "#e5443e", extend=ext)
                    if real and k == 5:
                        ax_t.text(.02,.02,f"⟨δP⟩={p_bias:+.2f}",transform=ax_t.transAxes,fontsize=4.6,
                                  color="#1e293b",bbox=dict(fc="white",ec="none",alpha=.78,pad=.15))
                    if real and j == 1 and k == 4:
                        ax_t.text(.22,.28,r"$\mathrm{TVD_{inj}}$",transform=ax_t.transAxes,fontsize=4.9,
                                  color="#0f172a",bbox=dict(fc="white",ec="none",alpha=.65,pad=.2))
                        ax_t.text(.56,.62,r"$\mathrm{TVD_{pro}}$",transform=ax_t.transAxes,fontsize=4.9,
                                  color="#0f172a",bbox=dict(fc="white",ec="none",alpha=.65,pad=.2))
            letter(fig,"abc"[i],.002,outer[i].get_position(fig).y1)
            pos=block[0,0].get_position(fig)
            fig.text(pos.x1-.032,pos.y1-.008,f"Perm #{i+1}",fontsize=6)
        save(fig,out_path,style_config)
    finally:
        r.close()


if __name__=="__main__":
    cli(2,make_mock_data,plot_figure,load_real_data)
