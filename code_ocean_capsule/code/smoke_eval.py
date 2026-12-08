#!/usr/bin/env python3
"""Offline CPU smoke verification for GeoPCE Code Ocean Capsule."""
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

CAPSULE_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = CAPSULE_ROOT / "code/src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from geopce.lifecycle import SafetyMargin, lifecycle
from geopce.market_backtest import Plant
from geopce.models import M2_PADDING, PairedPCNO
from geopce.physics import conservative_production
from geopce.v31 import darcy, upwind


def verify_operator_cpu_smoke() -> dict:
    """Verify directed Darcy-advective coupling forward & gradient isolation on CPU."""
    t0 = time.perf_counter()
    model = PairedPCNO(width=8, padding=M2_PADDING, refinement=True, thermo_front=True).eval()
    x = torch.rand(1, 8, 8, 5, 21, 14)
    g = torch.rand(1, 4)
    context = (x, torch.full_like(x[..., 0], 1e-11), 5.0, 1e6)
    with torch.no_grad():
        pred = model(x, g, context)
    vel = darcy(pred[..., 0], context[1], 5.0)
    adv = upwind(pred[..., 1], vel, 5.0)
    dt = time.perf_counter() - t0
    assert pred.shape == (1, 8, 8, 5, 21, 2)
    assert torch.isfinite(pred).all() and torch.isfinite(adv).all()
    return {
        "cpu_smoke_shape": list(pred.shape),
        "cpu_smoke_elapsed_s": round(dt, 4),
        "darcy_components": len(vel),
    }


def verify_pore_volume_conservation() -> dict:
    """Verify parameter-free pore-volume mass conservation closure."""
    rho = torch.tensor([1000.0, 1002.0, 1004.0, 1003.0, 1001.0, 1001.0]).reshape(1, 2, 1, 1, 3)
    volume = torch.tensor([3.0, 5.0]).reshape(1, 2, 1, 1, 1)
    injection = torch.tensor([12.0, 14.0, 8.0, 8.0]).reshape(1, 2, 1, 1, 2)
    weights = torch.tensor([1.0, 1.0, 3.0, 3.0]).reshape(1, 2, 1, 1, 2)
    production = conservative_production(rho, volume, injection, weights, 10.0)
    residual = float((production.sum((1, 2, 3)) - (injection.sum((1, 2, 3)) - (rho * volume).sum((1, 2, 3)).diff() / 10.0)).abs().max())
    assert residual < 1e-6
    return {"mass_projection_max_residual": residual}


def verify_safety_calibration(data_dir: Path) -> dict:
    """Verify 123-case validation safety envelope calibration."""
    vr = np.load(data_dir / "val_residuals.npz")
    margin = SafetyMargin.calibrate(vr["predicted"], vr["observed"], coverage=None)
    ref = json.loads((data_dir / "safety.json").read_text(encoding="utf-8"))
    assert abs(margin.drawdown_c - ref["drawdown_c"]) < 1e-6
    assert abs(margin.injector_mpa - ref["injector_mpa"]) < 1e-6
    return {
        "validation_cases": int(len(vr["case_ids"])),
        "calibrated_drawdown_margin_c": round(margin.drawdown_c, 4),
        "calibrated_pressure_margin_mpa": round(margin.injector_mpa, 4),
    }


def verify_bundled_reservoirs_and_summaries(data_dir: Path) -> dict:
    """Verify bundled blind reservoir trajectories (0675 & 0062) and summary artifacts."""
    res_summaries = {}
    for cid in ("m2-0675", "m2-0062"):
        cdir = data_dir / "sample_reservoirs" / cid
        inputs = json.loads((cdir / "inputs.json").read_text(encoding="utf-8"))
        balance = json.loads((cdir / "balance.json").read_text(encoding="utf-8"))
        y20 = np.load(cdir / "year-20.npy")
        wells = np.load(cdir / "well-labels.npz")
        res_summaries[cid] = {
            "pattern": inputs["pattern"],
            "year20_shape": list(y20.shape),
            "well_keys": sorted(list(wells.keys())),
            "relative_balance_error": balance["relative_balance_error"],
        }

    with (data_dir / "summaries/lifecycle-static-schemes.csv").open(encoding="utf-8") as f:
        static_count = sum(1 for _ in csv.DictReader(f))
    with (data_dir / "summaries/lifecycle-darts-strategy-replays.csv").open(encoding="utf-8") as f:
        replays = list(csv.DictReader(f))
    all_safe = all(r["safe"] == "True" for r in replays)
    assert static_count == 10000, f"Expected 10000 static plans, got {static_count}"
    assert len(replays) == 30 and all_safe, f"Expected 30/30 safe DARTS replays, got {len(replays)}"

    # Verify surface plant accounting module runs cleanly
    plant = Plant(8, 25, 0.5, 0.25, 0.75, 990, 0.5, 2e6, 35000, 0.07)
    op = np.full((1, 20, 6), 1.0)
    op[..., 0] = 10.0
    op[..., 1] = 155.0
    wells_dummy = {
        "injection_bhp_mpa": np.full((1, 2, 20), 20.0),
        "injection_kg_s": np.full((1, 2, 20), 20.0),
        "production_bhp_mpa": np.full((1, 2, 20), 12.0),
        "production_kg_s": np.full((1, 2, 20), 20.0),
        "sweep": np.array([0.15]),
        "initial_heat_j": np.array([1e16]),
    }
    econ = lifecycle(op, wells_dummy, 2450.0, plant, heat_price=35.0, electricity_price=60.0)
    assert np.isfinite(econ["lcoh"]).all()

    return {
        "sample_reservoirs": res_summaries,
        "static_design_space_plans": static_count,
        "darts_verified_replays": len(replays),
        "darts_all_safe": all_safe,
    }


def main() -> None:
    data_dir = CAPSULE_ROOT / "data"
    results_dir = CAPSULE_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "status": "PASS",
        "operator_smoke": verify_operator_cpu_smoke(),
        "mass_conservation": verify_pore_volume_conservation(),
        "safety_calibration": verify_safety_calibration(data_dir),
        "benchmark_verification": verify_bundled_reservoirs_and_summaries(data_dir),
    }
    out_file = results_dir / "smoke_summary.json"
    out_file.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
