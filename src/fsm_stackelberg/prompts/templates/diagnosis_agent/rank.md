Rank the three pipeline layers by how likely each is the **root-cause** of the current failure. Same evidence budget as single-judge diagnosis; output is a **full ordering**, not a single accusation and **not** calibrated probabilities.

## Observable Status

**Solver Status**: `{gurobi_status}`

| solver_status | Status | Description |
|---------------|--------|-------------|
| `""` | CRASH | Code never reached the solver |
| `OPTIMAL` | WRONG_OBJ | Solver found a solution but objective gap exceeds threshold |
| `INFEASIBLE` | INFEASIBLE | Model has no feasible solution |
| `UNBOUNDED` | UNBOUNDED | Model is unbounded |
| `ERROR` | SOLVER_ERROR | Solver internal error or model invalid |

---

## Agent Outputs

### Python Code (PythonDeveloper)
```python
{python_code}
```

### Model Definition (ModelExpert)
```json
{model_expert_output}
```

### Parameter-to-Source Mapping (DataEngineer)
```json
{data_engineer_mapping}
```

### Data Access Guide (Physical Catalog)
```json
{data_access_guide}
```

---

## Error Location
```json
{error_location}
```

## Stack Trace
```
{stack_trace}
```

## Error Key Analysis
```json
{error_key_analysis}
```

---

## Origin Tracing Checklist

Inspect concrete evidence across all three layers symmetrically (`data_engineer`, `model_expert`, `python_developer`) and rank them by **causal origin**, not merely by which layer threw the last exception.

**Diagnostic rules:**

1. **Symptom locus ≠ root cause.** A Python `Traceback`, `NameError`, `KeyError`, or crash line in `python_code` can be either a genuine coding bug (`python_developer`) or a downstream symptom of a broken upstream contract (`data_engineer` or `model_expert`). Check whether the offending variable/key/constraint matches the upstream artifacts before blaming `python_developer`.
2. **Audit data provenance (`data_engineer`).** Check the **Parameter-to-Source Mapping (DataEngineer)** against the **Data Access Guide**: does each parameter's `source` path semantically match its `symbol` and `description` (e.g., demand parameters mapped to demand tables, supply to supply, cost to cost, capacity to capacity)? If a parameter is bound to a semantically mismatched physical source or nonexistent key, rank **`data_engineer` first**.
3. **Audit mathematical formulation (`model_expert`).** Check **Model Definition (ModelExpert)** for missing constraint families, contradictory or overly restrictive constraints (e.g., constraints that unnecessarily fix operational decision variables to zero or conflict with required bounds/floors), or wrong objective terms/direction. If such a mathematical defect appears in the model JSON, rank **`model_expert` first**.
4. **Audit code translation (`python_developer`).** Compare **Python Code** against **Model Definition** line by line: if the mathematical model and data mapping are sound, but the code drops/comments out constraints, mis-translates expressions/indices/binary variable types, or contains Python/OR-Tools API bugs, rank **`python_developer` first**.

---

## Layers to rank
{candidate_agents}

---

## Output

Return a JSON object with **only**:
- `rank`: ordered list of all three agents, **most likely root cause first**. Must be a permutation of `data_engineer`, `model_expert`, `python_developer`.
- `rationale`: 1–3 sentences citing concrete evidence (not a probability).

Do **not** include `confidence`, `probability`, or any numeric posterior fields. If you would assign confidences, omit them and keep only the order.
