Diagnose the failure using a two-dimensional framework: identify the observable solver outcome, then trace the error back to its origin agent.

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

Identify the observable status above, then follow the corresponding checklist. Check evidence in order; stop when you find a definitive cause.

### CRASH (solver not reached)

1. **[DataEngineer]** Does the traceback show a data access or parsing error? Does `data_access_guide` contain all expected sets/parameters with correct keys? → **data_engineer**
2. **[ModelExpert]** Does the code reference variables, indices, or parameters that do NOT exist in `model_expert_output`? (e.g., code uses `x[i,j]` but model defines `x[i,j,t]`) → **model_expert**
3. **[PythonDeveloper]** Is the code itself wrong? (syntax, wrong OR-Tools `pywraplp` API, wrong loop structure, wrong dictionary key format) → **python_developer**

### WRONG_OBJ (OPTIMAL but gap too large)

Check all three layers for concrete defects; blame the upstream layer whose artifact is actually wrong:

1. **[DataEngineer]** Inspect **Parameter-to-Source Mapping** against **Data Access Guide**:
   - Does every parameter's `source` path semantically match its `symbol` and `description` (e.g., demand mapped to demand, supply to supply, cost to cost)?
   - Semantic source mismatch or wrong binding → **data_engineer**
2. **[ModelExpert]** Inspect `model_expert_output`:
   - Are all expected variable families, objective terms, and constraint families present?
   - Are there contradictory or overly restrictive constraints (e.g., pinning operational flows to zero)?
   - Formulation defect → **model_expert**
3. **[PythonDeveloper]** Compare `model_expert_output` against the Python code line by line:
   - Is every decision variable and constraint implemented (not dropped or commented out)?
   - Are coefficients and indices translated accurately?
   - Code divergence → **python_developer**

### INFEASIBLE

1. **[DataEngineer]** Check **Parameter-to-Source Mapping** for semantically mismatched sources (e.g., a parameter bound to an unintended physical table or field) or contradictory data bindings → **data_engineer**
2. **[ModelExpert]** Check if the formulation has contradictory/overly restrictive constraints or missing necessary constraints (flow conservation, demand satisfaction, supply limits, capacity bounds, inventory balance) → **model_expert**
3. **[PythonDeveloper]** Check if constraints are correctly translated to OR-Tools (wrong sense `<=` vs `>=`, wrong summation range, dropped/commented-out lines) → **python_developer**

### UNBOUNDED

1. **[ModelExpert]** Are variable bounds and capacity constraints specified in the model? → **model_expert**
2. **[PythonDeveloper]** Are bounds correctly applied in the OR-Tools code? → **python_developer**

---

## Decision Rules

| Evidence | Agent |
|----------|-------|
| Code references variable/index NOT in model_expert_output | model_expert |
| model_expert_output missing expected variable family or constraint family | model_expert |
| model_expert_output missing objective cost term | model_expert |
| Model is complete but code implementation diverges | python_developer |
| Syntax error or wrong OR-Tools API usage | python_developer |
| Data access guide or parameter-to-source mapping has wrong/missing keys or bindings | data_engineer |
| LaTeX symbol used as dictionary key in code | model_expert (model used symbol instead of source key) |

---

## Candidate Agents
{candidate_agents}

---

## Output

Return a JSON object:
- `suspected_agent`: one of {candidate_agents}
- `confidence`: 0–1
- `reason`: 1–2 sentences referencing specific evidence from the checklist
- `evidence`: the exact code line, model component, or data field that proves the diagnosis