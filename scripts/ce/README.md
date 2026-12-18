# Standalone Verification & Core Thermodynamic Scripts (`scripts/ce/`)

- **`verify_ce_source_data.py`**: Portable, zero-hardcoded-path verification script (requires only Python stdlib, NumPy, and pandas). Validates all 28 SHA-256 checksums in `ce_source_data/` and independently recomputes Table 1 (fixed-asset dispatch and symmetric pre-investment screening with exact 20,000-resample paired bootstrap CIs), Supplementary Tables 1–3, the 7,161-row deterministic per-plan safety-gating replay, the 31-reservoir 13-rate real-fluid ORC sweep, the same-net-boundary decomposition bridge, and Utah FORGE parity.
- **`core/orc.py`**: Standalone CoolProp real-fluid R245fa off-design recuperated organic Rankine cycle and Stodola sliding-pressure turbine dispatch module (uses CoolProp `Water` HEOS/IAPWS-95 10 MPa enthalpy lookup and `R245fa` equation of state; requires `CoolProp` and `numpy`).

Run end-to-end verification from the repository root:
```bash
python3 scripts/ce/verify_ce_source_data.py
```
