"""Load the released GeoPCE seed-7 EMA once and evaluate a blind 20-year schedule."""
from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CAPSULE = ROOT / "code_ocean_capsule"
if not CAPSULE.exists():
    CAPSULE = ROOT / "submission_kit/open_science_staging/gh_push/code_ocean_capsule"
SAMPLES = CAPSULE / "data/sample_reservoirs"
MODEL_ID = "geopce_v31_seed7"
REV = "640c46a9f4d37bdc847e5e75ee5d1920e901b158"
BASE = f"https://huggingface.co/datasets/ZhangYA9989/GeoPCE-Geothermal-Benchmark/resolve/{REV}/checkpoints/{MODEL_ID}/"
DIGESTS = {
    "config.json": "1015cfe9fd5abb1df1b743d6fa3064b314ea212398b7901cdbf9719786b62c6f",
    "last.ckpt": "62d50ae78a03759ed66dfb74050afd67dedb89ca102e79a172785948ec09a006",
    "normalizer.pt": "2eafd7c79f6f03097bdb374353bd372cd97e5ec7dd3ba74617d1bae8f88d5995",
}
SECONDS = 365 * 86400
_LOCK = threading.Lock()
_loaded = None
_status = {"state": "cold", "model": MODEL_ID, "revision": REV, "device": None}


def _directory():
    override = os.environ.get("GEOPCE_CHECKPOINT_DIR")
    if override:
        return Path(override), "configured"
    for directory, source in [(ROOT / "checkpoints" / MODEL_ID, "local"),
                              (ROOT / ".repro/m3-v31/extend-geopce_v31-both-7", "training")]:
        if directory.is_dir():
            return directory, source
    return ROOT / ".cache/geopce_l4_ckpt" / MODEL_ID, "hf_cache"


def health():
    directory, source = _directory()
    return {**_status, "source": source,
            "missing": [k for k in DIGESTS if not (directory / k).is_file()],
            "sample_cases": [i for i in (62, 675) if (SAMPLES / f"m2-{i:04}/inputs.json").exists()],
            "auto_download": source == "hf_cache" and os.getenv("GEOPCE_OFFLINE") != "1"}


def _check(path, name):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != DIGESTS[name]:
            raise RuntimeError(f"SHA-256 mismatch for {name}. Restore the pinned release.")


def _weights():
    directory, source = _directory()
    for name in DIGESTS:
        path = directory / name
        if path.is_file():
            _check(path, name)
            continue
        if source != "hf_cache" or os.getenv("GEOPCE_OFFLINE") == "1":
            raise RuntimeError(f"Missing {name}. Set GEOPCE_CHECKPOINT_DIR to a complete seed-7 directory.")
        directory.mkdir(parents=True, exist_ok=True)
        _status.update(state="downloading", file=name)
        with tempfile.TemporaryDirectory(dir=directory) as tmp:
            partial = Path(tmp) / name
            with urllib.request.urlopen(BASE + name, timeout=120) as response, partial.open("wb") as out:
                shutil.copyfileobj(response, out, length=1024 * 1024)
            _check(partial, name)
            partial.replace(path)
    return directory


def _load():
    import torch
    from geopce.ema import CPUEMA
    from geopce.m2_data import IDENTITY_STATS
    from geopce.train import PCNOComparison

    device = torch.device(os.getenv("GEOPCE_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cpu":
        torch.set_num_threads(int(os.getenv("GEOPCE_CPU_THREADS", "2")))
    directory = _weights()
    _status.pop("file", None)
    _status.update(state="loading", device=str(device))
    cfg = json.loads((directory / "config.json").read_text())
    norm = torch.load(directory / "normalizer.pt", map_location="cpu", weights_only=True)
    model = PCNOComparison(cfg["variant"], norm, IDENTITY_STATS, width=cfg["width"],
                           padding=cfg["padding"], modes=cfg["modes"])
    ck = torch.load(directory / "last.ckpt", map_location="cpu", weights_only=True, mmap=True)
    ema = CPUEMA()
    ema.load_state_dict(ck["callbacks"][ema.state_key])
    if (ck["epoch"] + 1 != cfg["epochs"] or ema.step != ck["global_step"]
            or sum(p.numel() for p in model.parameters()) != cfg["params"]):
        raise RuntimeError("Training and EMA metadata disagree")
    model.load_state_dict(ck["state_dict"], strict=True)
    ema.install(model)
    runtime = model.to(device).eval(), tuple(x.to(device) for x in norm), device
    _status.update(state="ready", parameters=cfg["params"], ema_step=ema.step,
                   accelerator=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
                   sha256=DIGESTS["last.ckpt"])
    return runtime


def _forward(runtime, case, scale, delta):
    import torch
    from geopce.data import CONTROLS, normalize_global
    from geopce.m2_data import control_features
    from geopce.models import PDE_F
    from geopce.physics import bounded_pde_inputs, conservative_production, water_viscosity
    from geopce.wellbore import liquid_wellhead

    model, norm, device = runtime
    folder = SAMPLES / f"m2-{case:04}"
    meta = json.loads((folder / "inputs.json").read_text())
    meta["years"] = 20
    # Regenerate the fingerprint-checked geology. Replace the historical schedule
    # with a uniform multiplier, as in the 77-plan static benchmark.
    raw, rock, _ = control_features(meta, controls=(np.full(20, scale), np.full(20, delta)))
    raw = raw.unsqueeze(0).to(device)
    rock = rock.to(device)
    xm, xs, gm, gs = norm[:4]
    x = (raw - xm) / xs
    for ch in CONTROLS:
        x[..., ch].masked_fill_(raw[..., ch] == 0, 0)
    g = rock.unsqueeze(0)
    pred = model.physical_units(model(dict(spatial=raw, features=x, global_original=g,
                                           parameters=normalize_global(g, gm, gs))))
    if not torch.isfinite(pred).all():
        raise RuntimeError("Non-finite model field")
    p, t = bounded_pde_inputs(pred)
    rho = PDE_F.den(p * 1000, t).clamp(500, 2000)
    dz = rock[3] / 5
    volume = raw[..., 7] * 100 * dz
    inj = raw[..., 1:, 3] * (1001.7 / 86400)
    pwf = -raw[..., 1:, 5] / 1000
    active = pwf > 0
    wi = 2 * torch.pi * raw[..., 1:, 6] * 9.86923e-16 * dz / math.log(.249 * math.sqrt(200 / math.pi) / .0762)
    mobility = wi * rho[..., 1:] / water_viscosity(t[..., 1:]).clamp_min(1e-4)
    out = conservative_production(rho, volume, inj, mobility * active, SECONDS)
    axes = (1, 2, 3)
    qin = inj.double().sum(axes)[0]
    storage = (rho.double() * volume).sum(axes)[0].diff() / SECONDS
    qout = out.double().sum(axes)[0]
    residual = (qin - storage - qout).abs().max().item()
    if not math.isfinite(residual) or residual > 1e-4:
        raise RuntimeError("Annual mass balance failed")
    wells = []
    for i, j in active[0, ..., 0].any(-1).nonzero().tolist():
        m = active[0, i, j]
        rate = out[0, i, j].sum(0)
        temp = (t[0, i, j, :, 1:] * m).sum(0) / m.sum(0)
        bhp = pwf[0, i, j].sum(0) / m.sum(0)
        wh, _ = liquid_wellhead(temp, bhp, rate, rock[0], raw[..., 0, 1].max()/rock[0], model.cp_table)
        wells.append(dict(x=i, y=j, production_kg_s=rate.tolist(), wellhead_C=wh.tolist()))
    if len(wells) != int(meta["pattern"][-1]):
        raise RuntimeError("Producer geometry mismatch")
    y20 = pred[0, ..., -1, :].cpu().numpy()
    result = dict(engine=f"GeoPCE 4D EMA, PyTorch {torch.__version__} ({device})",
                  checkpoint=dict(_status), case_id=case, pattern=meta["pattern"],
                  geology_sha256=meta["geology_sha256"], field_shape=list(pred.shape),
                  injection_multiplier=scale, pressure_perturbation_MPa=delta,
                  q_inj_kgs=qin.mean().item(), q_prod_conserved_kgs=qout.mean().item(),
                  pore_storage_accumulation_kgs=storage.mean().item(),
                  mean_rho_shift_kg_m3=(rho[..., -1]-rho[..., 0]).mean().item(),
                  max_mass_residual_kg_s=residual, year20_mean_pressure_MPa=float(y20[..., 0].mean()),
                  year20_mean_temperature_C=float(y20[..., 1].mean()),
                  year20_field_sha256=hashlib.sha256(y20.tobytes()).hexdigest(),
                  annual=dict(injected_kg_s=qin.tolist(), storage_kg_s=storage.tolist(),
                              production_kg_s=qout.tolist()), producers=wells)
    if delta == 0 and np.all(np.asarray(meta["annual_rates_multiplier"]) == scale):
        target = np.load(folder / "year-20.npy", allow_pickle=False)
        result["year20_blind_MAE_MPa_C"] = np.abs(target-y20).mean(axis=(0, 1, 2)).tolist()
    return result


def probe(params):
    global _loaded
    started = time.perf_counter()
    case = int(params.get("case_id", 675))
    scale = float(params.get("injection_multiplier", 1))
    delta = float(params.get("pressure_perturbation_MPa", 0))
    if case not in (62, 675) or not .7 <= scale <= 1.3 or not -.2 <= delta <= .2:
        raise ValueError("Use case 62 or 675, injection_multiplier 0.70–1.30 and producer pressure offset ±0.20 MPa")
    with _LOCK:
        if _loaded is None:
            _status.pop("error", None)
            _status.update(state="loading")
            try:
                _loaded = _load()
            except Exception as exc:
                _status.update(state="unavailable", error=str(exc))
                raise RuntimeError(str(exc)) from exc
        import torch
        with torch.inference_mode():
            result = _forward(_loaded, case, scale, delta)
    result["elapsed_ms"] = round((time.perf_counter() - started) * 1000, 2)
    return result
