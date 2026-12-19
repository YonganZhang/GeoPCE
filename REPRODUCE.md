# GeoPCE — Reproducibility & Verification Guide

**Manuscript:** *Lifecycle power planning for multi-well geothermal systems with a physics-guided agent*  
**Target Journal:** *Communications Engineering* (Nature Portfolio)

---

## Track 1 · Source Data Verifier (`< 5 s`, CPU)

Verify all **28 SHA-256 checksums**, recompute **Table 1** dual-perspective 20,000-resample paired bootstrap CIs, replay **Eqs. (9)–(10)** admission, priority scores, alternating query order, and winners from scratch across all **7,161 rows** (`0` mismatches), and confirm the **31-reservoir ORC sweep** and **Utah FORGE** parity using only Python stdlib + NumPy + pandas:

```bash
python3 scripts/ce/verify_ce_source_data.py --data-dir ce_source_data
```

## Track 2 · Core Physical & Mathematical Invariant Suite (`< 3 s`, CPU)

```bash
conda env create -f environment.yml && conda activate geopce
OMP_NUM_THREADS=1 PYTHONPATH=src pytest -q tests/test_m2_invariants.py
```

Checks:
- Unidirectional `P -> T` stop-gradient barrier (`0.0` temperature gradient leaked to pressure backbone)
- Step-zero baseline continuity (`+0.21%` parameters: `42.86M` vs. `42.77M`)
- Parameter-free whole-reservoir pore-volume mass conservation (`Eq. 5`)

## Track 3 · Live GeoPCE inference and real-fluid ORC (`L4`)

Launch the live local physics backend powering real-time `CoolProp` `HEOS` R245fa sliding-pressure ORC sweeps, live Eq. (9)–(10) safety-envelope selection, and PyTorch seed-7 field inference with pore-volume mass conservation:

```bash
python3 scripts/ce/demo_server.py
# Open http://127.0.0.1:8765/ in your browser, or test live via curl:
curl -s -X POST http://127.0.0.1:8765/api/orc-simulate \
  -H 'Content-Type: application/json' \
  -d '{"T_prod_C":158,"m_nom_kgs":24,"turbine_rating_MW":8,"heat_cap_MW":8}'
```

See [API inputs and checkpoint setup](scripts/ce/README.md) for the trained model, device options and offline use.
