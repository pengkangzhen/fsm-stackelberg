Rank the three pipeline layers by how likely each is the **root-cause** of the current failure. Same evidence budget as single-judge diagnosis; output is a **full ordering**, not a single accusation and **not** calibrated probabilities.

## Observable Status

**Solver Status**: `{gurobi_status}`

(You are in the diagnosis loop, so the solver either failed or produced a suboptimal result.)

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

Identify the observable status above, then follow the corresponding checklist symmetrically across all three layers (`data_engineer`, `model_expert`, `python_developer`). Rank the layer with a concrete causal defect first, followed by the remaining two layers in order of plausibility.

### CRASH (solver not reached)

1. **[DataEngineer]** Does the traceback show a data access or parsing error? Does `data_access_guide` or `data_engineer_mapping` have missing/wrong keys or bindings? → rank **data_engineer** first
2. **[ModelExpert]** Does the code reference variables, indices, or parameters that do NOT exist in `model_expert_output`? (e.g., code uses `x[i,j]` but model defines `x[i,j,t]`) → rank **model_expert** first
3. **[PythonDeveloper]** Is the code itself wrong? (syntax, wrong OR-Tools `pywraplp` API, wrong loop structure, wrong dictionary key format) → rank **python_developer** first

### WRONG_OBJ (OPTIMAL but gap too large)

Check all three layers for concrete defects; rank the upstream layer whose artifact is actually wrong first:

1. **[DataEngineer]** Inspect **Parameter-to-Source Mapping** against **Data Access Guide**:
   - Does every parameter's `source` path semantically match its `symbol` and `description` (e.g., demand mapped to demand, supply to supply, cost to cost)?
   - Semantic source mismatch or wrong binding → rank **data_engineer** first
2. **[ModelExpert]** Inspect `model_expert_output`:
   - Are all expected variable families, objective terms, and constraint families present?
   - Are there contradictory or overly restrictive constraints (e.g., pinning operational flows to zero)?
   - Formulation defect → rank **model_expert** first
3. **[PythonDeveloper]** Compare `model_expert_output` against the Python code line by line:
   - Is every decision variable and constraint implemented (not dropped or commented out)?
   - Are coefficients and indices translated accurately?
   - Code divergence → rank **python_developer** first

### INFEASIBLE

1. **[DataEngineer]** Check **Parameter-to-Source Mapping** for semantically mismatched sources (e.g., a parameter bound to an unintended physical table or field) or contradictory data bindings → rank **data_engineer** first
2. **[ModelExpert]** Check if the formulation has contradictory/overly restrictive constraints or missing necessary constraints (flow conservation, demand satisfaction, supply limits, capacity bounds, inventory balance) → rank **model_expert** first
3. **[PythonDeveloper]** Check if constraints are correctly translated to OR-Tools (wrong sense `<=` vs `>=`, wrong summation range, dropped/commented-out lines) → rank **python_developer** first

### UNBOUNDED

1. **[ModelExpert]** Are variable bounds and capacity constraints specified in the model? → rank **model_expert** first
2. **[PythonDeveloper]** Are bounds correctly applied in the OR-Tools code? → rank **python_developer** first

---

## Decision Rules

| Evidence | Top-Ranked Agent |
|----------|------------------|
| Code references variable/index NOT in model_expert_output | model_expert |
| model_expert_output missing expected variable family or constraint family | model_expert |
| model_expert_output missing objective cost term | model_expert |
| Model is complete but code implementation diverges | python_developer |
| Syntax error or wrong OR-Tools API usage | python_developer |
| Data access guide or parameter-to-source mapping has wrong/missing keys or bindings | data_engineer |
| LaTeX symbol used as dictionary key in code | model_expert (model used symbol instead of source key) |

---

## Layers to rank
{candidate_agents}

---

## Output

Return a JSON object with **only**:
- `rank`: ordered list of all three agents, **most likely root cause first**. Must be a permutation of `data_engineer`, `model_expert`, `python_developer`.
- `rationale`: 1–3 sentences citing concrete evidence (not a probability).

Do **not** include `confidence`, `probability`, or any numeric posterior fields. If you would assign confidences, omit them and keep only the order.
