# GeoPCE verification and live inference

Run these commands from the repository root. The table verifier needs only Python, NumPy and pandas.

```bash
python3 scripts/ce/verify_ce_source_data.py --data-dir ce_source_data
python3 scripts/ce/export_site_data.py
```

The verifier checks 28 file digests and recomputes the paired intervals, plan ordering, verification choices and selected schedules across 7,161 rows. It also checks the flow comparison, the organic Rankine cycle (ORC) sweep and the Utah FORGE example. The exporter rebuilds the static website data.

## Local API

Use the Python 3.12 environment in `environment.yml`. Run `python3 scripts/ce/demo_server.py` and open [the local portal](http://127.0.0.1:8765/). GitHub Pages serves the saved results. The endpoints below run on the local server.

```bash
curl -fsS http://127.0.0.1:8765/api/health
curl -fsS http://127.0.0.1:8765/api/operator-probe -H 'Content-Type: application/json' -d '{"case_id":675,"injection_multiplier":0.7}'
curl -fsS http://127.0.0.1:8765/api/orc-simulate -H 'Content-Type: application/json' -d '{"heat_cap_MW":12,"turbine_rating_MW":12}'
curl -fsS http://127.0.0.1:8765/api/plan-verify -H 'Content-Type: application/json' -d '{"case_id":419,"K":3}'
```

- **Operator.** The first request loads the trained seed-7 exponential moving average and its normalizer. Put the three [release files](https://huggingface.co/datasets/ZhangYA9989/GeoPCE-Geothermal-Benchmark/tree/main/checkpoints/geopce_v31_seed7) in `checkpoints/geopce_v31_seed7/`, or set `GEOPCE_CHECKPOINT_DIR` to that directory. Otherwise the server downloads the pinned files (about 1.37 GB) into `.cache/geopce_l4_ckpt/` and verifies SHA-256 before loading. Set `GEOPCE_OFFLINE=1` to prevent downloads. The server selects CUDA when available. Use `GEOPCE_DEVICE=cpu` to force CPU execution.
- **Inputs and outputs.** Cases 675 and 62 use the supplied blind inputs. The server checks each geology fingerprint and replaces the original schedule with a constant injection multiplier from 0.70 to 1.30. The producer pressure offset accepts −0.20 to +0.20 MPa. The model predicts pressure and temperature on an 80 × 80 × 5 grid for the initial state and 20 annual steps. Equation (5) accounts for annual pore-water storage when converting injection to production. Flow summaries are 20-year means in kg/s. The response includes annual values, producer splits and the maximum balance residual.
- **ORC.** `core/orc.py` computes sliding-pressure R245fa properties with CoolProp HEOS. The interactive sweep uses illustrative production temperature and lift curves. Change heat acceptance and turbine size separately or together. The published reservoir trajectories are in the source tables.
- **Plans.** Each request recomputes the full reference selection using the prediction columns, then applies the requested K to one reservoir. Only queried candidates receive simulator values in the selection score. Observations come from saved open-DARTS runs. K counts simulations per 77 candidates. Compare 0, 3 and 7. A null winner means the eligible set is empty.

## Input files

[Download the examples](../../docs/assets/samples/) or request `GET /api/samples`. The response has a bilingual `manifest` array and a `files` map keyed by filename. Use the original UTF-8 text in `content`. Files are parsed in memory. The limit is 65,536 bytes per file.

```bash
python3 - <<'PY' | curl -fsS http://127.0.0.1:8765/api/run-input-file -H 'Content-Type: application/json' --data-binary @-
import json
from pathlib import Path
p = Path('docs/assets/samples/06_custom_20yr_schedule.csv')
print(json.dumps(dict(filename=p.name, format=p.suffix[1:], content=p.read_text())))
PY
```

**JSON scenario.** Supply `case_id` and an `orc` object. The plant sweep, plan selection and reservoir inference are separate calculations. The sweep uses the supplied plant conditions. Changing the plant size does not reprice the archived DARTS ledger. For the 31 cases in `/api/health`, the plan defaults to joint95 and K = 7. Other cases return `plan: null`. Set `run_operator` to true for cases 675 and 62. A request-level boolean overrides the file setting. The summary reports which calculations ran. In examples 03 and 05, increasing both thermal ratings reduces the drop from peak to final net power from 99.21 to 38.20 kW.

**CSV schedule.** Use 1 to 30 consecutive years starting at 1. Supply actual total flow in `m_kgs` (0.001–100 kg/s), wellhead `T_prod_C` (115–210 °C) and `multiplier` (0.70–1.30). The multiplier sets the demo lift head. Flow is already scaled. Optional `turbine_rating_MW` and `heat_cap_MW` columns accept 6–14 MWth each and default to 8. The example uses the staged open-DARTS replay for case 0859, seed 1401, joint95, 10 °C. The demo recomputes surface economics using a 65 °C return floor and the same illustrative lift curve as the plant sweep. Annual net power includes feed, cooling and lift. Cumulative NPV in kUSD deducts USD 2 million at year zero and discounts annual revenue (8,760 h at USD 60/MWh) less USD 35,000 at 7% through the last supplied year. A nonpositive Carnot baseline gives a null relative reduction.

**Static use.** The exporter also runs both weight-based probes. Use the same environment and checkpoint setup as the local server. The website data file contains `sample_inputs.manifest`, `sample_inputs.files` and `sample_inputs.results`. Only reuse a stored result when the original input and operator setting match. Edited files require the local server.
