---
name: tslp-stage2-inland
description: Scenario inland balance, admissible departure window t+tau<=H, rail booking coupling, terminal inventory floor, bounded lease, shortage, overflow
---

# Stage-2 inland recourse [M2]

Per scenario \(\omega\in\Omega\), minimize inland repositioning (`repo`) + holding + bounded leasing + unmet-demand shortage + yard overflow costs.

## Admissible departure window (no end-of-horizon leakage)

Flow variables \(x_{ij\kappa,t}^\omega\ge 0\) exist **only** for periods \(t\in\mathcal{T}\) satisfying \(t+\tau_{ij\kappa}\le H\) (equivalently \(x_{ij\kappa,t}^\omega=0\) whenever \(t+\tau_{ij\kappa}>H\)). Thus every dispatched container arrives within \(\mathcal{T}\):

- \(\mathrm{In}_{n,t}^\omega = \sum_{(i,n,\kappa)\in\mathcal{A}_n^{-},\; t-\tau_{in\kappa}\in\mathcal{T}} x_{in\kappa,\,t-\tau_{in\kappa}}^\omega\)
- \(\mathrm{Out}_{n,t}^\omega = \sum_{(n,j,\kappa)\in\mathcal{A}_n^{+},\; t+\tau_{nj\kappa}\le H} x_{nj\kappa,t}^\omega\)

## Inventory balance (for every \(\omega\in\Omega, t\in\mathcal{T}\))

- **Hub (\(i\in\mathcal{H}^{\mathrm{hub}}\)):**
  \(I_{i,t}^\omega = I_{i,t-1}^\omega + \xi_{i,t} + r_{i,t}^\omega + u_{i,t}^\omega + y_{i,t}^{\mathrm{in}} - y_{i,t}^{\mathrm{out}} + \mathrm{In}_{i,t}^\omega - \mathrm{Out}_{i,t}^\omega - \eta_{i,t}^\omega - s_{i,t}^\omega\)
- **Spoke (\(i\in\mathcal{H}^{\mathrm{spoke}}\)):**
  \(I_{i,t}^\omega = I_{i,t-1}^\omega + \xi_{i,t} + E_{i,t} + r_{i,t}^\omega + u_{i,t}^\omega + \mathrm{In}_{i,t}^\omega - \mathrm{Out}_{i,t}^\omega - \eta_{i,t}^\omega - s_{i,t}^\omega\)
- **Dry port (\(j\in\mathcal{L}\)):**
  \(I_{j,t}^\omega = I_{j,t-1}^\omega + \xi_{j,t} + r_{j,t}^\omega + u_{j,t}^\omega + \mathrm{In}_{j,t}^\omega - \mathrm{Out}_{j,t}^\omega - \eta_{j,t}^\omega - s_{j,t}^\omega\)

with \(I_{n,0}^\omega = I_{n,0}\) fixed at the start of the window.

## Capacities, terminal floor, and recourse bounds

- **Rail booking coupling:** \(0\le x_{ij,\mathrm{rail},t}^\omega \le F_{ij,\mathrm{rail}}^{\mathrm{cap}}\,z_{ij,t}\) for all \((i,j,\mathrm{rail})\in\mathcal{A}^{\mathrm{rail}}\), \(t+\tau_{ij,\mathrm{rail}}\le H\).
- **Road capacity:** \(0\le x_{ij,\mathrm{road},t}^\omega \le F_{ij,\mathrm{road}}^{\mathrm{cap}}\) for all \((i,j,\mathrm{road})\in\mathcal{A}^{\mathrm{road}}\), \(t+\tau_{ij,\mathrm{road}}\le H\).
- **Yard capacity:** \(0\le I_{n,t}^\omega \le U_n^{\mathrm{cap}}\) for all \(n\in\mathcal{N}, t\in\mathcal{T}\).
- **Terminal safety inventory floor:** \(I_{n,H}^\omega \ge I_n^{\min}\) for all \(n\in\mathcal{N}\) at the final period \(H=\max(\mathcal{T})\).
- **Bounded emergency leasing:** \(0\le r_{n,t}^\omega \le R_n^{\max}\) for all \(n\in\mathcal{N}, t\in\mathcal{T}\).
- **Relatively complete recourse:** unmet-demand shortage \(u_{n,t}^\omega\ge 0\) (penalty \(c^{\mathrm{short}}\)) and yard overflow \(s_{n,t}^\omega\ge 0\) (penalty \(c^{\mathrm{over}}\)).
