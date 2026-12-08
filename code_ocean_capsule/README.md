# GeoPCE Reproducible Code Ocean Capsule

**Paper:** *A physics-coupled neural operator agent for autonomous lifecycle geothermal resource development*  
**Authors:** Yongan Zhang (1,2), Junwei Zhang* (2,3), Yizheng Li (1,2), Yuntian Chen* (2), Zhangxing Chen* (2)  
**Funding:** None

## Overview

This capsule follows the standard Code Ocean layout (`environment/`, `code/`, `data/`, `results/`) and packages the core GeoPCE physics-coupled neural operator modules, unit and physics-conservation test suite, and an offline CPU smoke verification pipeline over bundled blind-test reservoir trajectories (`m2-0675` and `m2-0062`), validation safety calibration (`n = 123`), the 10,000-plan design-space summary, and the 30 full-physics open-DARTS verification replays.

> **Verification Scope Note:** The capsule has been verified locally offline on CPU across all 23 unit/physics tests and the end-to-end smoke pipeline (`code/run`), and is structured cleanly in Code Ocean format for hosted execution. Full 962-case training checkpoints and raw open-DARTS grid archives are hosted separately to keep this reproducible capsule lightweight (10-50 MB class).

## Directory Layout

```text
code_ocean_capsule/
├── README.md
├── LICENSE
├── environment/
│   └── requirements.txt
├── code/
│   ├── run                    # Executable Code Ocean entrypoint (pytest + offline CPU smoke)
│   ├── smoke_eval.py          # Offline CPU physics, operator, safety, and lifecycle verification
│   ├── src/geopce/            # Core GeoPCE modules (no __pycache__)
│   ├── tests/                 # 23 invariant, operator, and lifecycle unit tests
│   └── upstream/              # Required upstream PCNO backbone definitions
├── data/
│   ├── normalizer.pt
│   ├── safety.json
│   ├── val_residuals.npz
│   ├── sample_reservoirs/     # Blind Case 0675 (4+1 channeling) & Case 0062 (2+2 tight-zone)
│   ├── summaries/             # Blind geology, 10,000-plan static exploration, 30 DARTS replays
│   └── figures/               # Final publication figures (fig1..6.png)
└── results/                   # Output directory populated by code/run
```

## Local Offline Execution

```bash
bash code/run
```
