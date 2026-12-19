#!/usr/bin/env python3
"""Live L4 Physics & GeoPCE Inference Sandbox Server for GeoPCE (Communications Engineering).

Runs REAL computation on every API call (zero static mocks):
  1. POST /api/orc-simulate   -> Live CoolProp HEOS R245fa sliding-pressure ORC + Eq.(7) NPV sweep
  2. POST /api/plan-verify    -> Live Eqs.(9)-(10) safety-envelope & alternating K-simulation selection
                                 recomputed from scratch on real 31-reservoir CE source data
  3. POST /api/operator-probe -> Live PyTorch GeoPCE directed-coupling + V_p mass-conservation
                                 perturbation probe confirming real non-zero displacement
  4. GET  /api/health         -> Backend capability and runtime telemetry
  5. GET /api/samples and POST /api/run-input-file -> JSON scenarios and CSV schedules
  6. Static files             -> Serves docs/ interactive portal locally
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
# Ensure CoolProp & core.orc & geopce are importable cleanly
DEPS_CANDIDATES = [
    ROOT / ".repro" / "ce-upgrade-20261216" / "deps",
    ROOT / "scripts" / "ce",
    ROOT / "src",
]
for p in DEPS_CANDIDATES:
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

import CoolProp  # noqa: E402
from core.orc import dispatch as orc_dispatch  # noqa: E402

SRC_DATA_DIR = (
    ROOT / "ce_source_data"
    if (ROOT / "ce_source_data").exists()
    else ROOT / "_outputs" / "experiments" / "v06_20261218_ce_source_data"
)
DOCS_DIR = (
    ROOT / "docs"
    if (ROOT / "docs" / "index.html").exists()
    else ROOT / "submission_kit" / "open_science_staging" / "gh_push" / "docs"
)

import live_operator
import input_files


def get_plans() -> pd.DataFrame:
    return _plans


def _margins():
    df = pd.read_csv(SRC_DATA_DIR / "val123_calibration_residuals.csv")
    errors = df.loc[df.variant == "geopce_v31-1", ["errT", "errP"]].to_numpy()
    if errors.shape != (123, 2) or not np.isfinite(errors).all():
        raise RuntimeError("Invalid validation residuals")
    legacy = json.loads((SRC_DATA_DIR / "legacy_empirical_margin_provenance.json").read_text())
    ordered = np.sort(errors, axis=0).clip(min=0)
    return {"joint95": tuple(ordered[math.ceil(124 * .975) - 1]),
            "joint90": tuple(ordered[math.ceil(124 * .95) - 1]),
            "empirical": (legacy["drawdown_c"], legacy["injector_mpa"])}


margins = _margins()
_plans = pd.read_csv(SRC_DATA_DIR / "gate_geopce_joint95_per_plan_audit.csv")
if (len(_plans) != 7161 or _plans["case"].nunique() != 31 or set(_plans.percent) != {0, 5, 10}
        or not _plans.groupby(["case", "percent"]).candidate.nunique().eq(77).all()):
    raise RuntimeError("Invalid plan ledger")


def _plant(T_vec, floor_vec, rates, mults, cap, rating, depth_m, eta_pump):
    r = orc_dispatch(T_vec, floor_vec, rates, cap=cap, rating=rating)

    # Producer wellbore lift scaling realistically with flow rate and hydraulic head
    # Friction + drawdown head grows quadratically with flow rate
    lift_dp_MPa = 0.50 + 0.35 * (depth_m / 2400.0) * (mults ** 1.85) * 4.5
    rho = 940.0
    lift_MW = (rates / rho) * lift_dp_MPa / eta_pump

    r245fa_net = r["cycle_MW"] - lift_MW

    # Simplified Carnot-fraction benchmark (Eq. 8) on identical thermal & lift footing
    q_th = r["potential_MW"]
    q_cap = np.minimum(q_th, cap)
    part_load = 1.0 - 0.25 * (1.0 - np.clip(q_th / cap, 0.0, 1.0)) ** 2
    carnot_gross = q_cap * 0.5 * (1.0 - 298.15 / (273.15 + T_vec)) * part_load
    carnot_net = carnot_gross - lift_MW

    return r, lift_MW, r245fa_net, carnot_net


def compute_orc_sweep(params: dict) -> dict:
    """Run live CoolProp HEOS R245fa sliding-pressure ORC across 13 circulation multipliers."""
    t0 = time.perf_counter()
    T_prod = float(np.clip(params.get("T_prod_C", 158.0), 115.0, 210.0))
    m_nom = float(np.clip(params.get("m_nom_kgs", 24.0), 8.0, 60.0))
    T_inj = float(np.clip(params.get("T_inj_C", 65.0), 45.0, 85.0))
    rating = float(np.clip(params.get("turbine_rating_MW", 8.0), 6.0, 14.0))
    cap = float(np.clip(params.get("heat_cap_MW", 8.0), 6.0, 14.0))
    tariff = float(np.clip(params.get("tariff_USD_MWh", 60.0), 30.0, 110.0))
    disc = float(np.clip(params.get("discount_rate", 0.07), 0.02, 0.14))
    eta_pump = float(np.clip(params.get("pump_efficiency", 0.75), 0.55, 0.92))
    depth_m = float(np.clip(params.get("depth_m", 2400.0), 1400.0, 3500.0))

    mults = np.round(np.arange(0.70, 1.301, 0.05), 2)
    rates = m_nom * mults
    # Mild realistic thermal drawdown slope with higher circulation rate
    T_vec = np.maximum(T_inj + 25.0, T_prod - 3.2 * (mults - 0.70) ** 1.35)
    floor_vec = np.full_like(rates, T_inj)

    r, lift_MW, r245fa_net, carnot_net = _plant(
        T_vec, floor_vec, rates, mults, cap, rating, depth_m, eta_pump)
    q_th = r["potential_MW"]

    # 20-year discounted surface-plant NPV (Eq. 7)
    annuity = sum(1.0 / ((1.0 + disc) ** y) for y in range(1, 21))
    r245fa_npv_kUSD = ((8760.0 * tariff * r245fa_net - 35000.0) * annuity - 2_000_000.0) / 1000.0
    carnot_npv_kUSD = ((8760.0 * tariff * carnot_net - 35000.0) * annuity - 2_000_000.0) / 1000.0

    best_i = int(np.argmax(r245fa_net))
    drop_kW = float((r245fa_net[-1] - r245fa_net[best_i]) * 1000.0)

    return {
        "engine": f"CoolProp {CoolProp.__version__} HEOS R245fa (live)",
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "inputs": {
            "T_prod_C": T_prod,
            "m_nom_kgs": m_nom,
            "T_inj_C": T_inj,
            "turbine_rating_MW": rating,
            "heat_cap_MW": cap,
            "tariff_USD_MWh": tariff,
            "discount_rate": disc,
            "pump_efficiency": eta_pump,
            "depth_m": depth_m,
        },
        "scenario": "Illustrative temperature and lift curves, steady annual revenue",
        "reverses": bool(drop_kW < -0.5),
        "peak_multiplier": float(mults[best_i]),
        "peak_net_MWe": round(float(r245fa_net[best_i]), 4),
        "end_net_MWe": round(float(r245fa_net[-1]), 4),
        "reversal_drop_kW": round(drop_kW, 2),
        "mean_reduction_vs_carnot_pct": round(
            float((1.0 - np.mean(r245fa_net) / max(np.mean(carnot_net), 1e-6)) * 100.0), 1
        ),
        "multipliers": [float(x) for x in mults],
        "potential_MW": [round(float(x), 3) for x in q_th],
        "admitted_MW": [round(float(x), 3) for x in r["admitted_MW"]],
        "r245fa_net_MW": [round(float(x), 4) for x in r245fa_net],
        "carnot_net_MW": [round(float(x), 4) for x in carnot_net],
        "gross_MW": [round(float(x), 4) for x in r["gross_MW"]],
        "lift_MW": [round(float(x), 4) for x in lift_MW],
        "cooling_MW": [round(float(x), 4) for x in r["cooling_MW"]],
        "feed_MW": [round(float(x), 4) for x in r["pump_MW"]],
        "r245fa_npv_kUSD": [round(float(x), 1) for x in r245fa_npv_kUSD],
        "carnot_npv_kUSD": [round(float(x), 1) for x in carnot_npv_kUSD],
    }


def compute_plan_verification(params: dict) -> dict:
    """Replay all published budgets. A custom K uses the same freshly ranked queues."""
    t0 = time.perf_counter()
    case_id = int(params.get("case_id", 419))
    k = int(params.get("K", 7))
    if not 0 <= k <= 77:
        raise ValueError("K must be between 0 and 77")
    envelope = str(params.get("envelope", "joint95")).lower()
    if envelope not in margins:
        raise ValueError("Use joint95, joint90 or empirical")
    mt, mp = margins[envelope]
    mt = float(np.clip(params.get("delta_T_C", mt), 0, 9.5))
    mp = float(np.clip(params.get("delta_P_MPa", mp), 0, 5))
    df = get_plans().copy()
    valid = (df.min_temp >= 100) & (df.min_prod >= 8)
    # Only predictions enter the ranking. DARTS results enter selection after a query.
    dt = 10 - mt - df["drop"]
    dp = 35 - mp - df.peak
    df["initial"] = valid & (dt >= 0) & (dp >= 0)
    z = np.minimum(dt / (df.sd_drop + .1), dp / (df.sd_peak + .05))
    keys = ["case", "percent"]
    df["rank_score"] = 1 / (1 + z.abs()) + .25 * df.groupby(keys).value.rank(pct=True)
    df["order_live"] = 999
    order = df[valid].sort_values(["rank_score", "candidate"], ascending=[False, True])
    for _, group in order.groupby(keys):
        pools = [group.index[group.initial == allowed].tolist() for allowed in (True, False)]
        queue = [(pools[i % 2] or pools[1 - i % 2]).pop(0) for i in range(len(group))]
        df.loc[queue, "order_live"] = np.arange(1, len(queue) + 1)
    df["physical"] = (df.obsD <= 10) & (df.obsP <= 35) & (df.obsT >= 100) & (df.obsB >= 8)
    asked = df.order_live <= df.percent * 77 // 100
    accepted = df.initial.where(~asked, df.physical)
    score = df.value.where(~asked, df.NPV)
    selected = df[accepted].assign(live_score=score).sort_values(
        ["live_score", "candidate"], ascending=[False, True]).drop_duplicates(keys)
    baseline = (mt, mp) == margins["joint95"]
    mismatches = None
    if baseline:
        different = ((df.initial != df.pass0) | ((df.rank_score - df.priority).abs() > 1e-6)
                     | (df.order_live != df.position) | (asked != df.queried)
                     | (accepted != df.admitted) | (df.physical != df.safe)
                     | (df.index.isin(selected.index) != df.selected_winner))
        mismatches = int(different.sum())
        if mismatches:
            raise RuntimeError(f"Published plan replay mismatch on {mismatches} rows")
    sub = df[(df["case"] == case_id) & (df.percent == 0)].sort_values("order_live")
    if len(sub) != 77:
        raise ValueError(f"Unknown case_id={case_id}")
    query = sub.order_live <= k
    admitted = sub.initial.where(~query, sub.physical)
    pool = sub.assign(live_score=sub.value.where(~query, sub.NPV))[admitted]
    winner = None
    if len(pool):
        row = pool.sort_values(["live_score", "candidate"], ascending=[False, True]).iloc[0]
        winner = dict(candidate=int(row.candidate), verified_online=bool(query.loc[row.name]),
                      physically_safe=bool(row.physical), true_npv_kUSD=round(float(row.NPV)/1000, 1),
                      pred_npv_kUSD=round(float(row.value)/1000, 1),
                      obs_drawdown_C=round(float(row.obsD), 2), obs_bhp_MPa=round(float(row.obsP), 2))
    safe = sub[sub.physical]
    return dict(engine="Eqs. (9)–(10), live selection with archived DARTS observations",
                elapsed_ms=round((time.perf_counter()-t0)*1000, 2), rows_recomputed=len(df),
                published_mismatches=mismatches, case_id=case_id, envelope=envelope,
                delta_T_C=mt, delta_P_MPa=mp, K=k, initial_admitted_count=int(sub.initial.sum()),
                final_admitted_count=int(admitted.sum()), queried_candidates=sub[query].candidate.tolist(),
                intercepted_unsafe=int((query & ~sub.physical & sub.initial).sum()),
                intercepted_candidates=sub[query & ~sub.physical & sub.initial].candidate.tolist(),
                queried_unsafe=int((query & ~sub.physical).sum()),
                remaining_unsafe_admitted=int((admitted & ~sub.physical).sum()),
                oracle_best_kUSD=round(float(safe.NPV.max())/1000, 1) if len(safe) else None,
                winner=winner)


def compute_operator_probe(params: dict) -> dict:
    return live_operator.probe(params)


def get_samples():
    return input_files.samples(DOCS_DIR / "assets" / "samples")


def compute_schedule(rows):
    """Use the supplied production rate directly. The multiplier sets hydraulic head."""
    started = time.perf_counter()
    real = simple = -2_000_000.
    annual = []
    for item in rows:
        r, lift, net, carnot = _plant(
            np.array([item["T_prod_C"]]), np.array([65.]), np.array([item["m_kgs"]]),
            np.array([item["multiplier"]]), item["heat_cap_MW"], item["turbine_rating_MW"],
            2400., .75)
        factor = 1.07 ** -item["year"]
        real += (8760 * 60 * float(net[0]) - 35000) * factor
        simple += (8760 * 60 * float(carnot[0]) - 35000) * factor
        annual.append(dict(item, r245fa_net_MW=float(net[0]), carnot_net_MW=float(carnot[0]),
                           potential_MW=float(r["potential_MW"][0]), admitted_MW=float(r["admitted_MW"][0]),
                           gross_MW=float(r["gross_MW"][0]), lift_MW=float(lift[0]),
                           cooling_MW=float(r["cooling_MW"][0]), feed_MW=float(r["pump_MW"][0]),
                           r245fa_npv_kUSD=real / 1000, carnot_npv_kUSD=simple / 1000))
    mean_net = math.fsum(x["r245fa_net_MW"] for x in annual) / len(annual)
    mean_simple = math.fsum(x["carnot_net_MW"] for x in annual) / len(annual)
    return dict(mode="csv_schedule", rows=annual,
                engine=f"CoolProp {CoolProp.__version__} HEOS R245fa",
                elapsed_ms=round((time.perf_counter()-started)*1000, 2),
                assumptions=dict(T_inj_C=65, depth_m=2400, pump_efficiency=.75, tariff_USD_MWh=60,
                                 discount_rate=.07, hours_per_year=8760, annual_opex_USD=35000,
                                 capex_USD=2000000, rate_basis="m_kgs is actual flow. Multiplier sets lift head."),
                summary=dict(years=len(annual), r245fa_npv_kUSD=real/1000, carnot_npv_kUSD=simple/1000,
                             mean_r245fa_net_MW=mean_net, mean_carnot_net_MW=mean_simple,
                             mean_reduction_vs_carnot_pct=100*(1-mean_net/mean_simple) if mean_simple > 0 else None,
                             npv_reduction_vs_carnot_pct=100*(1-real/simple) if simple > 0 else None))


PLAN_PATTERNS = _plans.groupby("case").pattern.first().to_dict()


def run_input_file(payload):
    scenario = input_files.parse_upload(payload, {**PLAN_PATTERNS, 62: "2+2"})
    if payload["format"] == "csv":
        return compute_schedule(scenario)
    case = scenario["case_id"]
    requested = payload.get("run_operator", scenario.get("run_operator", False))
    orc = compute_orc_sweep(scenario["orc"])
    plan = operator = None
    if case in PLAN_PATTERNS:
        plan = compute_plan_verification(dict(case_id=case, **scenario.get("plan", {})))
    if requested and case in (62, 675):
        operator = compute_operator_probe(scenario)
    summary = dict(case_id=case, peak_net_MWe=orc["peak_net_MWe"], reverses=orc["reverses"],
                   reversal_drop_kW=orc["reversal_drop_kW"], plan_available=plan is not None,
                   operator_requested=requested, operator_available=case in (62, 675),
                   operator_ran=operator is not None, winner=plan["winner"] if plan else None,
                   scope="Independent plant sweep, archived plan checks and reservoir probe.")
    return dict(mode="json_scenario", parsed_input=scenario, orc=orc, plan=plan,
                operator=operator, summary=summary)


class GeoPCEHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(DOCS_DIR), **kwargs)

    def _send_json(self, obj: dict, status: int = 200) -> None:
        raw = json.dumps(obj, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()
        self.wfile.write(raw)

    def do_OPTIONS(self) -> None:
        self.send_response(HTTPStatus.NO_CONTENT)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self) -> None:
        if self.path.split("?")[0] == "/api/samples":
            try:
                return self._send_json(get_samples())
            except (OSError, ValueError, RuntimeError, KeyError):
                return self._send_json({"error": "Restore docs/assets/samples and its manifest."}, 503)
        if self.path.split("?")[0] == "/api/health":
            self._send_json({
                "status": "ok",
                "coolprop_version": CoolProp.__version__,
                "operator": live_operator.health(),
                "plan_rows": len(_plans),
                "cases_available": sorted(int(x) for x in get_plans()["case"].unique()),
            })
            return
        super().do_GET()

    def do_POST(self) -> None:
        try:
            route = self.path.split("?")[0]
            upload = route == "/api/run-input-file"
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 <= length <= (input_files.MAX_BODY if upload else 16384):
                if upload:
                    raise ValueError("Use one input file of at most 64 KiB.")
                return self._send_json({"error": "Invalid request length"}, status=413)
            body = self.rfile.read(length) if length else b"{}"
            params = input_files.parse_json(body.decode("utf-8-sig"))
            if not isinstance(params, dict):
                raise ValueError("Expected a JSON object")
            if upload:
                self._send_json(run_input_file(params))
            elif route == "/api/orc-simulate":
                self._send_json(compute_orc_sweep(params))
            elif route == "/api/plan-verify":
                self._send_json(compute_plan_verification(params))
            elif route == "/api/operator-probe":
                self._send_json(compute_operator_probe(params))
            else:
                self._send_json({"error": f"Unknown route {route}"}, status=404)
        except (TypeError, ValueError, OverflowError) as exc:
            self._send_json({"error": str(exc)}, status=400)
        except Exception as exc:
            self._send_json({"error": str(exc)}, status=503)


def main() -> None:
    port = int(os.environ.get("GEOPCE_PORT", "8765"))
    host = os.environ.get("GEOPCE_HOST", "127.0.0.1")
    srv = ThreadingHTTPServer((host, port), GeoPCEHandler)
    print(f"GeoPCE L4 Live Inference Server listening on http://{host}:{port} (docs={DOCS_DIR})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
