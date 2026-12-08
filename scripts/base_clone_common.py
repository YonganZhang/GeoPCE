"""Shared CLI and layout primitives for the mock reference plates."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SIZES = {2:(787,874),3:(799,696),4:(800,376),5:(799,746),6:(798,800)}
BLUE, ORANGE, GREY = "#438ef7", "#ff6c3b", "#777777"
plt.rcParams.update({"font.family":["Liberation Sans","DejaVu Sans"],"font.size":8,"axes.linewidth":.55,
                     "pdf.fonttype":42,"axes.edgecolor":"#777777","xtick.direction":"in","ytick.direction":"in",
                     "xtick.major.size":3,"ytick.major.size":3,"legend.fontsize":8})


def canvas(number):
    w,h = SIZES[number]
    return plt.figure(figsize=(w/100,h/100),facecolor="white")


def letter(fig, char, x, y):
    fig.text(x,y,char,weight="bold",va="top",fontsize=10)


def save(fig,path,style):
    fig.savefig(path,dpi=style.get("dpi",240),facecolor="white")
    if style.get("real") and path.suffix.lower()==".png":
        fig.savefig(path.with_suffix(".pdf"),dpi=style["dpi"],facecolor="white")
    plt.close(fig)


def cli(number, make_mock_data, plot_figure, load_real_data):
    parser = argparse.ArgumentParser(description=f"Render Base Figure {number}'s template.")
    parser.add_argument("--mode",choices=("mock","real"),default="mock")
    parser.add_argument("--dpi",type=int)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--output","--out",type=Path)
    args = parser.parse_args()
    real = args.mode=="real"
    output = args.output or Path(f"figures/final/fig{number}.png" if real else
                                 f"figures/mock_clone/mock_fig{number}.png")
    output.parent.mkdir(parents=True,exist_ok=True)
    plot_figure(load_real_data() if real else make_mock_data(args.seed),
                {"dpi":args.dpi or (300 if real else 240),"real":real},output)


def blind_case(case_id):
    from geopce.m2_data import partitions
    from geopce.m2_geometry import case
    metadata, = (r for r in partitions(Path("data/m2/darts"))["test"] if r["id"]==case_id)
    fields,rock,_,digest,_ = case(metadata["pattern"],metadata["seed"],metadata["profile"])
    if digest!=metadata["geology_sha256"]:
        raise ValueError(f"Case {case_id:04d} geology differs from the held-out manifest")
    return metadata,fields,rock


def frozen_archive(path):
    from hashlib import file_digest
    import numpy as np
    with Path("experiments/m3-frozen.json").open("rb") as f:
        expected = file_digest(f,"sha256").hexdigest()
    with np.load(path,allow_pickle=False) as archive:
        result = dict(archive)
    if result["manifest_digest"].item()!=expected or len(np.unique(result["case_ids"]))!=115:
        raise ValueError(f"Invalid frozen blind-test archive: {path}")
    return result
