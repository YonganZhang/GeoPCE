# GeoPCE reproducibility capsule

**Study** · Lifecycle power planning for multi-well geothermal systems with a physics-guided agent

**Target journal** · Communications Engineering

**Authors** · Yongan Zhang, Junwei Zhang, Yizheng Li, An Gong, Yuntian Chen and Zhangxing Chen

This work was supported by the Major Scientific and Technological Projects of CNPC (Grant No. ZD2019-183-004) and the Fundamental Research Funds for the Central Universities (Grant No. 20CX05019A).

## Run offline

Use Python 3.12 with the packages in `environment/requirements.txt`. From the capsule root run

```bash
sha256sum -c SHA256SUMS.txt
bash code/run
```

The first step checks the distributed files. The second runs 23 tests, then a CPU smoke test of the operator, pore-volume mass balance and calibration. It reads the bundled 20-year blind trajectories for cases 0675 and 0062. Reports in `results/` are regenerated on each run and are excluded from the manifest. The small smoke network checks execution only.

The older 10,000-control exploration and 30 simulator runs in `data/summaries/` are retained as smoke-test fixtures. For the current 31-reservoir comparison use the [source tables and trained models](https://huggingface.co/datasets/ZhangYA9989/GeoPCE-Geothermal-Benchmark) and [verification scripts](https://github.com/YonganZhang/GeoPCE/tree/main/scripts/ce). The live inference endpoint loads the trained seed-7 checkpoint separately.

`data/figures/` contains the five main and five supplementary figures. Upstream PCNO code retains its [own license](code/upstream/capsule-8000337/code/LICENSE).
