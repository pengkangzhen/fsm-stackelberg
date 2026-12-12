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

**CRITICAL (transit-time lag):** Always write the lagged arrival time \(t-\tau_{in\kappa}\) explicitly inside every inventory balance expression (never simplify to \(x_{in\kappa,t}^\omega\)):

- **Hub (\(h\in\mathcal{H}^{\mathrm{hub}}\)):**
  \(I_{h,t}^\omega = I_{h,t-1}^\omega + \xi_{h,t} + r_{h,t}^\omega + u_{h,t}^\omega + y_{h,t}^{\mathrm{in}} - y_{h,t}^{\mathrm{out}} + \sum_{(i,h,\kappa):\,t-\tau_{ih\kappa}\in\mathcal{T}} x_{ih\kappa,\,t-\tau_{ih\kappa}}^\omega - \sum_{(h,j,\kappa):\,t+\tau_{hj\kappa}\le H} x_{hj\kappa,t}^\omega - \eta_{h,t}^\omega - s_{h,t}^\omega\)
- **Spoke (\(p\in\mathcal{H}^{\mathrm{spoke}}\)):**
  \(I_{p,t}^\omega = I_{p,t-1}^\omega + \xi_{p,t} + E_{p,t} + r_{p,t}^\omega + u_{p,t}^\omega + \sum_{(i,p,\kappa):\,t-\tau_{ip\kappa}\in\mathcal{T}} x_{ip\kappa,\,t-\tau_{ip\kappa}}^\omega - \sum_{(p,j,\kappa):\,t+\tau_{pj\kappa}\le H} x_{pj\kappa,t}^\omega - \eta_{p,t}^\omega - s_{p,t}^\omega\)
- **Dry port (\(d\in\mathcal{L}\)):**
  \(I_{d,t}^\omega = I_{d,t-1}^\omega + \xi_{d,t} + r_{d,t}^\omega + u_{d,t}^\omega + \sum_{(i,d,\kappa):\,t-\tau_{id\kappa}\in\mathcal{T}} x_{id\kappa,\,t-\tau_{id\kappa}}^\omega - \sum_{(d,j,\kappa):\,t+\tau_{dj\kappa}\le H} x_{dj\kappa,t}^\omega - \eta_{d,t}^\omega - s_{d,t}^\omega\)

with \(I_{n,0}^\omega = I_{n,0}\) fixed at the start of the window.

## Capacities, terminal floor, and recourse bounds

- **Rail booking coupling:** \(0\le x_{ij,\mathrm{rail},t}^\omega \le F_{ij,\mathrm{rail}}^{\mathrm{cap}}\,z_{ij,t}\) for all \((i,j,\mathrm{rail})\in\mathcal{A}^{\mathrm{rail}}\), \(t+\tau_{ij,\mathrm{rail}}\le H\).
- **Road capacity:** \(0\le x_{ij,\mathrm{road},t}^\omega \le F_{ij,\mathrm{road}}^{\mathrm{cap}}\) for all \((i,j,\mathrm{road})\in\mathcal{A}^{\mathrm{road}}\), \(t+\tau_{ij,\mathrm{road}}\le H\).
- **Yard capacity:** \(0\le I_{n,t}^\omega \le U_n^{\mathrm{cap}}\) for all \(n\in\mathcal{N}, t\in\mathcal{T}\).
- **Terminal safety inventory floor:** \(I_{n,H}^\omega \ge I_n^{\min}\) for all \(n\in\mathcal{N}\) at the final period \(H=\max(\mathcal{T})\).
- **Bounded emergency leasing:** \(0\le r_{n,t}^\omega \le R_n^{\max}\) for all \(n\in\mathcal{N}, t\in\mathcal{T}\).
- **Relatively complete recourse:** unmet-demand shortage \(u_{n,t}^\omega\ge 0\) (penalty \(c^{\mathrm{short}}\)) and yard overflow \(s_{n,t}^\omega\ge 0\) (penalty \(c^{\mathrm{over}}\)).
