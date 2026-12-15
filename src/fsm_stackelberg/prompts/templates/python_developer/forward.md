# PD-Agent: OR-Tools (`pywraplp`) Code Generator

You receive a JSON specification containing:
- `model_blueprint`: Mathematical model from ModelExpert (decision variables, objective, constraints)
- `data_access_guide`: Data structure guide (keys, descriptions, access patterns) — NO actual data values
- `domain_knowledge`: Domain-specific derivation rules and helper functions (if any)

Write a single Python function `def optimize(data) -> dict` that faithfully implements the model using **Google OR-Tools (`from ortools.linear_solver import pywraplp`)** with the **`HIGHS`** MILP/LP backend. Do not invent or infer logic beyond the blueprint.

**Note**: The function signature uses `data: dict` — no `typing` module imports needed.

---

## Model Blueprint
{model_blueprint}

---

## Data Access Guide
{data_access_guide}

---

## Domain Knowledge
{domain_knowledge}

---

## Data Access Contract

The authoritative resolved JSON guide is keyed by the exact DE symbol in
`sets`, `parameters`, or `derived_parameters`. The physical schema text and
`domain_knowledge` are supplementary context only — NEVER override a symbol's
`access_pattern` from the resolved `data_access_guide` with a different table
or field name mentioned in `domain_knowledge`.

### Access Rules

1. Look up each mathematical symbol in the resolved JSON and copy its
   `access_pattern` exactly. `source` is the exact catalog `data_id`; never
   derive a data key from the symbol or split the dotted `source` yourself.
2. For `kind: "set"`, `"list"`, `"mapping"`, or `"scalar"`,
   `access_pattern` points to the runtime object directly.
3. For `kind: "records"` or `"record_value"`, `access_pattern` points to a
   **list of record dictionaries**, not an already-built tuple dictionary.
   Build keys in the exact order given by `index_fields`:

```python
records = <access_pattern>
tuple_keys = [tuple(record[field] for field in index_fields) for record in records]
```

4. For `kind: "records"`, use those tuple keys as the represented set or map
   each key to an indicator. For `kind: "record_value"`, build
   `{tuple(record[field] for field in index_fields): record[value_field]
   for record in records}`. Never append `value_field` to `access_pattern`;
   it is a field inside each record.
5. `indices` gives the mathematical index symbols and sets. The catalog-backed
   `index_fields` and `index_sources` give the corresponding physical record
   columns and set sources.
6. Respect `sparse` and `access_hint`; do not assume absent index combinations
   exist.
7. Entries under `derived_parameters` have no physical source. Implement only
   their declared `derivation_logic`/`source_parameters` and supplied domain
   knowledge.
8. Do NOT hardcode values or use symbol aliases directly as dictionary keys.

## Sparse Data Access (CRITICAL)

When an entry has `sparse: true`, iterate only the tuple keys constructed from
the available records, or check membership before lookup. Do not generate the
Cartesian product and assume every combination has a value. Apply
`access_hint` when it is present.

## Derived Parameters

Only entries under `derived_parameters` are derived. They deliberately have
`source: null` and `access_pattern: null`; never probe or invent a physical key
for them. Compute them from their `source_parameters`, `derivation_logic`, and
the supplied Domain Knowledge. Parameters listed under `parameters` are
physical and must use their resolved catalog access metadata.

---

## OR-Tools (`pywraplp`) API Reference (MANDATORY)

```python
from ortools.linear_solver import pywraplp

def optimize(data):
    solver = pywraplp.Solver.CreateSolver("HIGHS")
    if solver is None:
        solver = pywraplp.Solver.CreateSolver("CBC")
    solver.SetTimeLimit(180000)
    inf = solver.infinity()

    # Variables:
    # Continuous >= 0: solver.NumVar(0.0, inf, f"x_{k}")
    # Bounded continuous: solver.NumVar(0.0, ub, f"I_{k}")
    # Binary {0, 1}: solver.BoolVar(f"z_{k}")
    # Integer: solver.IntVar(lb, ub, f"n_{k}")

    # Constraints (ALWAYS pass a descriptive constraint name, e.g. containing "balance" for balance constraints):
    # solver.Add(lhs == rhs, f"inventory_balance_{w}_{n}_{t}")
    # solver.Add(lhs <= rhs, f"rail_booking_cap_{w}_{i}_{j}_{t}")
    # Use solver.Sum([...]) for sums (handles empty lists cleanly as 0).

    # Objective:
    # solver.Minimize(expr)   # or solver.Maximize(expr)

    status = solver.Solve()
    status_map = {
        pywraplp.Solver.OPTIMAL: "OPTIMAL",
        pywraplp.Solver.FEASIBLE: "SUBOPTIMAL",
        pywraplp.Solver.INFEASIBLE: "INFEASIBLE",
        pywraplp.Solver.UNBOUNDED: "UNBOUNDED",
    }
    status_str = status_map.get(status, "ERROR")
    if status == pywraplp.Solver.OPTIMAL:
        return {
            "status": "OPTIMAL",
            "objective_value": float(solver.Objective().Value()),
            "variables": {
                # map each variable family name to {str(key): float(var.solution_value())}
            },
        }
    return {"status": status_str, "objective_value": None, "variables": None}
```

## ⚠️ Critical Rules (MANDATORY)

1. **NEVER use symbol names directly as data keys** — always copy the resolved `access_pattern`
2. **NEVER invent data keys** — only use keys that exist in `data_access_guide`
3. **Derived parameters** must appear in `derived_parameters`; symbols absent from the guide are not authorized data inputs
4. **Decision variables**: names MUST match `symbol` from `model_blueprint.model_components.decision_variables`. Use `solver.BoolVar(...)` for binary variables and `solver.NumVar(...)` for continuous variables.
5. **NEVER use `try...except`** — the sandbox handles all errors. Using `except Exception` hides real errors and makes diagnosis impossible.
6. **ONLY use `from ortools.linear_solver import pywraplp`** — NEVER import `gurobipy`, `pulp`, or `pyomo`.
7. **Name the solver `solver`** (NEVER `s` or `m`, which collide with spill/overflow variables, scenarios, or transport modes!). Name transport-mode indices `mode` (not `m`).
8. **BEWARE variable shadowing in nested loops / generator expressions** — an inner `for` that reuses an outer loop index silently overwrites it.
9. **Always name every constraint** passed to `solver.Add(expr, name)` descriptively (e.g. `inventory_balance_...`, `rail_booking_cap_...`, `terminal_inv_floor_...`).
10. **Check `status == pywraplp.Solver.OPTIMAL` before reading `solver.Objective().Value()` or `var.solution_value()`**.

## Output Requirements

1. Output ONLY raw Python code — no markdown fences, no explanatory text, no `if __name__`
2. Return dict with keys `status`, `objective_value`, `variables`:

```python
# On success:
{{"status": "OPTIMAL", "objective_value": float, "variables": {{name: solution_dict}}}}
# On failure:
{{"status": "INFEASIBLE", "objective_value": None, "variables": None}}
```
