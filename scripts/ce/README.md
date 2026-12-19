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
