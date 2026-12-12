---
name: tslp-data-access
description: sample.json layout — sets, topology (with rail fixed_cost), first_stage, supply_demand, inventory (with I_min, R_max, c_short, c_overflow)
---

# TSLP data access (`sample.json`)

The instance JSON is already structured for the MILP DEP. **Do not** invent laden→empty conversion or street-turn logic. Read tables as lists of records and build dicts keyed by the fields below.

## Top-level blocks

| Block | Role |
|-------|------|
| `sets` | Index sets: `hubs`, `spokes`, `dry_ports`, `seas`, `nodes`, `periods`, `modes`, `scenarios` |
| `topology` | `lambda_hl` (sea–dry hinterland links), `arcs` (allowed inland road/rail moves) |
| `first_stage` | Stage-1 sea parameters for hubs |
| `supply_demand` | \(\xi\), \(E\), \(\eta\), \(\pi\), and nominal \(\bar\eta\) |
| `inventory` | \(I_0\), \(I_{\min}\), \(U_{\mathrm{cap}}\), \(R_{\max}\), holding/lease/shortage/overflow costs |
| `Q_bar` | Reserved / empty for first-window benchmark |
| `_meta` | Instance tags (formulation, \(T\), \(n\) scenarios); not decision data |

## `topology.arcs` (inland)

Each arc record:

| Field | Symbol / use |
|-------|----------------|
| `from`, `to` | Arc endpoints \(i,j\) |
| `mode` | Mode \(\kappa\) (`road` / `rail`) |
| `transit_time` | \(\tau_{ij\kappa}\) (periods) |
| `capacity` | Arc cap \(F_{ij\kappa}^{\mathrm{cap}}\) |
| `unit_cost` | Land unit cost \(c_{ij\kappa}^{\mathrm{repo}}\) (repositioning) |
| `fixed_cost` | Stage-1 fixed booking cost \(f_{ij}^{\mathrm{rail}}\) (positive for `rail`, `0.0` for `road`) |
| `distance_km` | Diagnostic only; do not invent extra costs from it |

Use only listed arcs; do not add shipper/consignee legs.

## `first_stage` (hubs / [M1])

| Field | Symbol |
|-------|--------|
| `vessel_calls` | \(V_{i,t}\) — records `{hub, period, calls}` |
| `B_in`, `B_out` | \(B_i^{\mathrm{in}}, B_i^{\mathrm{out}}\) — `{hub, value}` |
| `D_ext_eff` | \(D_{i,t}^{\mathrm{ext,eff}}\) — `{hub, period, value}` |
| `c_sea_in`, `c_sea_out` | Scalars \(c^{\mathrm{sea,in}}, c^{\mathrm{sea,out}}\) |

## `supply_demand`

| Field | Symbol | Record keys |
|-------|--------|-------------|
| `xi` | \(\xi_{n,t}\) | `{node, period, value}` |
| `E` | \(E_{n,t}\) (spoke feeder top-up; 0 elsewhere) | `{node, period, value}` |
| `eta` | \(\eta_{n,t}^\omega\) | `{scenario, node, period, value}` |
| `eta_bar` | Nominal mean (reference only) | `{node, period, value}` |
| `scenario_probability` | \(\pi_\omega\) | `{scenario, probability}` |

The DEP **must** use `eta` and `scenario_probability`, not only `eta_bar`.

## `inventory`

| Field | Symbol | Record keys |
|-------|--------|-------------|
| `I0` | \(I_{n,0}\) | `{node, value}` |
| `I_min` | \(I_n^{\min}\) (terminal inventory floor at \(t=H\)) | `{node, value}` |
| `U_cap` | \(U_n^{\mathrm{cap}}\) | `{node, value}` |
| `R_max` | \(R_n^{\max}\) (per-period lease cap) | `{node, value}` |
| `c_hold` | \(c_n^{\mathrm{hold}}\) | `{node, value}` |
| `c_lease` | \(c_n^{\mathrm{lease}}\) | `{node, value}` |
| `c_short` | Scalar \(c^{\mathrm{short}}\) (unmet-demand shortage penalty) | number |
| `c_overflow` | Scalar \(c^{\mathrm{over}}\) (yard overflow penalty) | number |

## Modeling checklist tied to data

1. Stage-1 variables: `y_in, y_out >= 0` on `hubs` × `periods`; binary `z[i,j,t] in {0,1}` on `rail` arcs × periods with `t + transit_time <= max(periods)`.
2. Stage-2 inland flows `x[w,i,j,k,t] >= 0` only on `topology.arcs` × scenarios × periods with `t + transit_time <= max(periods)`.
3. Inventory / bounded lease / shortage / overflow on `sets.nodes` × scenarios × periods; terminal inventory floor `I[w,n,H] >= I_min[n]`.
4. No shipper/consignee indices appear in this dataset.
5. **DataEngineer contract notes:**
   - In `topology.lambda_hl`, field `sea` indexes set **`seas`** (NOT `hubs`), and field `dry` indexes set **`dry_ports`**.
   - All numeric inputs are physical `parameters` from the catalog; **leave `derived_parameters` empty (`[]`)** — do NOT declare `H = max(periods)` or set sizes as `derived_parameters` (ModelExpert/PythonDeveloper compute `H = max(periods)` directly from the `periods` set).
