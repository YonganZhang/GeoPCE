"""Base Fig. 4 mock schema: two reservoirs, six temperature/pressure plans each."""
import json
from pathlib import Path
from matplotlib.patches import FancyBboxPatch
from base_clone_common import blind_case, canvas,cli,letter,save
from base_clone_volume import fields,Renderer,tile
import numpy as np


def make_mock_data(seed=42):
    cases=fields(np.random.default_rng(seed),12)
    return {"reservoirs":[cases[:6],cases[6:]]}


def load_real_data():
    from geopce.m2_geometry import PATTERNS
    specs = {
        675: [
            ("static-02139", "Static 1 (ref)", False),
            ("static-02643", "Static 5 (biased)", False),
            ("three-stage-0", "3-stage 1", False),
            ("three-stage-4", "3-stage 5", True),
            ("feedback-0", "Feedback 1", False),
            ("feedback-4", "Feedback 5", True),
        ],
        62: [
            ("static-04907", "Static 5 (ref)", False),
            ("static-03754", "Static 1 (biased)", False),
            ("three-stage-0", "3-stage 1", False),
            ("three-stage-3", "3-stage 4 (high-Q)", False),
            ("three-stage-4", "3-stage 5 (protect)", True),
            ("feedback-1", "Feedback 2 (=3-st.)", False),
        ],
    }
    result = []
    for cid in (675,62):
        meta,(p0,_,_,_,_,perm,_),rock = blind_case(cid)
        run = Path(f".repro/lifecycle/static-{cid:04d}-5000")
        points = [(x/79,y/79,j) for j,g in enumerate(PATTERNS[meta["pattern"]]) for x,y in g]
        plans = []
        for key, label, highlight in specs[cid]:
            volume = np.load(run/f"darts-{key}"/"year-20.npy",allow_pickle=False)
            ctrl_path = run/f"{key}-control.json"
            inj = np.asarray(json.loads(ctrl_path.read_text())["injection"], dtype=float) if ctrl_path.exists() else None
            plans.append(dict(k=perm[...,0],temp=[None,volume[...,1]],
                pressure=[None,volume[...,0]-p0[...,0]/1000],wells=points,
                label=label,highlight=highlight,inj=inj))
        result.append(plans)
    return {"reservoirs":result,"cases":(675,62)}


def plot_figure(data_dict,style_config,out_path):
    fig=canvas(4)
    real=style_config.get("real",False)
    outer=fig.add_gridspec(2,1,left=.005,right=.970,top=.978 if real else .975,bottom=.028 if real else .014,hspace=.16 if real else .22)
    r=Renderer(elongated=real)
    try:
        for i,cases in enumerate(data_dict["reservoirs"]):
            if real:
                block=outer[i].subgridspec(4,7,height_ratios=(.18,.90,.90,.34),wspace=.18,hspace=.08)
            else:
                block=outer[i].subgridspec(3,7,height_ratios=(.20,1,1),wspace=.18,hspace=.10)
            head=fig.add_subplot(block[0,:]); head.axis("off")
            head.text(.02,.53,f"Reservoir {i+1}",fontsize=8)
            if real:
                cid = data_dict["cases"][i]
                _,_,rock = blind_case(cid)
                detail = (f"Blind case {cid:04d}    |    Depth = {rock[0]:.0f} m    |    dz = {rock[3]:.0f} m"
                          "    |    open-DARTS    |    col 1: Balanced static ref, cols 2–6: δT & de-meaned δΔP−⟨δΔP⟩")
            else:
                detail = (f"Reservoir properties:  Depth = {1819+1024*i} m     |     dz = {295-91*i} m     |     "
                          "P grad = 9 MPa/km     |     T grad = 81 °C/km     |     Rock heat capacity = 2.45 MJ/m³/K")
            head.text(.18,.53,detail,fontsize=6.2 if real else 6.4)
            limits = lambda arrays: (min(float(a.min()) for a in arrays),max(float(a.max()) for a in arrays))
            k = cases[0]["k"]
            tile(fig,block[1,0],r,k,limits([k]) if real else (6,58),"mD",label=f"Perm #{i+1}",
                 wells=cases[0]["wells"] if real else ())
            axes=fig.add_subplot(block[2,0]); axes.axis("off")
            axes.text(.04,.52,"row 1: T / δT\n\nrow 2: ΔP / δΔP−⟨δΔP⟩" if real else
                      "row 1: T year 20\n\nrow 2: P year 20",fontsize=6.5 if real else 6.8)
            if real:
                ref_t, ref_p = cases[0]["temp"][1], cases[0]["pressure"][1]
                tlim = (float(ref_t.min()), float(ref_t.max()))
                plim = (float(ref_p.min()), float(ref_p.max()))
                dt_arrs = [c["temp"][1] - ref_t for c in cases[1:]]
                dp_raws = [c["pressure"][1] - ref_p for c in cases[1:]]
                dp_means = [float(a.mean()) for a in dp_raws]
                dp_dms = [a - m for a, m in zip(dp_raws, dp_means)]
                dt_edge = max(float(np.percentile(np.abs(a), 98)) for a in dt_arrs)
                dp_edge = max(float(np.percentile(np.abs(a), 98)) for a in dp_dms)
                dtlim, dplim = (-dt_edge, dt_edge), (-dp_edge, dp_edge)
                for j,c in enumerate(cases,1):
                    points = c["wells"]
                    t_vol = ref_t if j == 1 else dt_arrs[j-2]
                    p_vol = ref_p if j == 1 else dp_dms[j-2]
                    lbl = c["label"]
                    ax_t = tile(fig,block[1,j],r,t_vol,tlim if j==1 else dtlim,"degC",wells=points,
                                error=(j>1),extend="both" if j>1 else "neither")
                    ax_p = tile(fig,block[2,j],r,p_vol,plim if j==1 else dplim,"MPa",wells=points,
                                label=lbl,error=(j>1),extend="both" if j>1 else "neither",center_label=True)
                    if j > 1:
                        ax_p.text(.02,.02,f"⟨δΔP⟩={dp_means[j-2]:+.2f}",transform=ax_p.transAxes,
                                  fontsize=4.3,color="#1e293b",bbox=dict(fc="white",ec="none",alpha=.78,pad=.15))
                # Row 3: Column-aligned Agent annual multi-well injection rate trajectories
                ax_leg = fig.add_subplot(block[3,0]); ax_leg.axis("off")
                wcols = ("#438ef7","#ff6c3b","#48865c","#777777")
                ax_leg.text(.04,.74,"row 3: Agent q_inj(t)\n(× nominal, Yr 1–20)",fontsize=5.3,va="center",color="#0f172a")
                n_w = 4 if i == 0 else 2
                for wi in range(n_w):
                    ax_leg.plot([.06+wi*.23,.14+wi*.23],[.22,.22],color=wcols[wi],lw=1.2)
                    ax_leg.text(.15+wi*.23,.22,f"I{wi+1}",fontsize=4.5,va="center",color="#334155")
                yrs = np.arange(1, 21)
                yl_i = (0.98, 1.33) if i == 0 else (0.67, 1.13)
                yt_i = [1.0, 1.3] if i == 0 else [0.7, 1.0]
                for j,c in enumerate(cases,1):
                    ax_a = fig.add_subplot(block[3,j])
                    ax_a.axhline(1.0, color="#94a3b8", ls=":", lw=.45)
                    inj = c.get("inj")
                    if inj is not None:
                        for wi in range(inj.shape[1]):
                            ax_a.step(yrs, inj[:, wi], where="mid", color=wcols[wi % len(wcols)], lw=.82)
                    ax_a.set(xlim=(1,20), ylim=yl_i, xticks=[1,10,20], yticks=yt_i)
                    ax_a.tick_params(labelsize=4.6, length=2, pad=1.2, labelleft=(j==1))
            else:
                tlim,plim = [(21,159),(7,28)]
                for j,c in enumerate(cases,1):
                    tile(fig,block[1,j],r,c["temp"][1],tlim,"degC",wells=())
                    tile(fig,block[2,j],r,c["pressure"][1],plim,"MPa",wells=(),label=c.get("label",f"Strategy {j}"))
            letter(fig,"ab"[i],.007,outer[i].get_position(fig).y1+.025)
        save(fig,out_path,style_config)
    finally:
        r.close()


if __name__=="__main__":
    cli(4,make_mock_data,plot_figure,load_real_data)
