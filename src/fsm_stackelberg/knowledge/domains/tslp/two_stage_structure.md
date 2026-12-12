---
name: tslp-two-stage-structure
description: Window MILP DEP structure [M1]–[M2]; Stage-1 sea + binary rail bookings vs Stage-2 inland recourse
---

# Two-stage MILP structure (TSLP ECR)

For one rolling-horizon planning window \(\mathcal{T}=\{1,\dots,H\}\):

1. **Stage 1 (here-and-now, mixed-integer):**
   - Continuous hub sea flows \(y_{i,t}^{\mathrm{in}}, y_{i,t}^{\mathrm{out}}\in\mathbb{R}_+\) for \(i\in\mathcal{H}^{\mathrm{hub}}, t\in\mathcal{T}\).
   - Binary rail block-train bookings \(z_{ij,t}\in\{0,1\}\) for each rail arc \((i,j,\mathrm{rail})\in\mathcal{A}^{\mathrm{rail}}\) and admissible departure week \(t\in\mathcal{T}\) with \(t+\tau_{ij,\mathrm{rail}}\le H\), incurring fixed cost \(f_{ij}^{\mathrm{rail}}\).
2. **Stage 2 (wait-and-see, continuous per scenario \(\omega\in\Omega\)):**
   - Inland flows \(x_{ij\kappa,t}^\omega\ge 0\) only on admissible departure periods \(t+\tau_{ij\kappa}\le H\) (so no container vanishes past period \(H\)).
   - Inventories \(I_{n,t}^\omega\in[0,U_n^{\mathrm{cap}}]\) with terminal safety inventory \(I_{n,H}^\omega\ge I_n^{\min}\).
   - Bounded emergency lease \(r_{n,t}^\omega\in[0,R_n^{\max}]\), unmet-demand shortage \(u_{n,t}^\omega\ge 0\), and yard overflow \(s_{n,t}^\omega\ge 0\).

Solve the **extensive-form MILP DEP** in one OR-Tools (`pywraplp`, `HIGHS`) model. Empty supply \(\xi\) is deterministic; only export demand \(\eta^\omega\) is stochastic.

## Objective (extensive form)

\[
\begin{aligned}
\min\;
&\sum_{t\in\mathcal{T}}\sum_{i\in\mathcal{H}^{\mathrm{hub}}}\bigl(c^{\mathrm{sea,in}} y_{i,t}^{\mathrm{in}}+c^{\mathrm{sea,out}} y_{i,t}^{\mathrm{out}}\bigr)
+\sum_{(i,j,\mathrm{rail})\in\mathcal{A}^{\mathrm{rail}}}\sum_{t:\,t+\tau_{ij,\mathrm{rail}}\le H} f_{ij}^{\mathrm{rail}} z_{ij,t} \\
&+\sum_{\omega\in\Omega}\pi_\omega\sum_{t\in\mathcal{T}}\Bigl(
\sum_{(i,j,\kappa):\,t+\tau_{ij\kappa}\le H} c_{ij\kappa}^{\mathrm{repo}} x_{ij\kappa,t}^\omega
+\sum_{n\in\mathcal{N}}\bigl(c_n^{\mathrm{hold}} I_{n,t}^\omega
+c_n^{\mathrm{lease}} r_{n,t}^\omega
+c^{\mathrm{short}} u_{n,t}^\omega
+c^{\mathrm{over}} s_{n,t}^\omega\bigr)\Bigr).
\end{aligned}
\]

Request `tslp-stage1-sea`, `tslp-stage2-inland`, and `tslp-data-access` for exact constraints and JSON field mapping.
