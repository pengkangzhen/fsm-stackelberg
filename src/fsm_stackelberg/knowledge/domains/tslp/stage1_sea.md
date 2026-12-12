---
name: tslp-stage1-sea
description: Stage-1 hub sea decisions y_in / y_out, vessel capacities, export floors, and binary rail block-train bookings z
---

# Stage-1 decisions [M1]

## 1. Hub sea repositioning (continuous, hubs only)

For each hub \(i\in\mathcal{H}^{\mathrm{hub}}\) and period \(t\in\mathcal{T}\):

- \(0 \le y_{i,t}^{\mathrm{in}}\le B_i^{\mathrm{in}} V_{i,t}\)
- \(0 \le y_{i,t}^{\mathrm{out}}\le B_i^{\mathrm{out}} V_{i,t}\)
- \(y_{i,t}^{\mathrm{out}}\ge D_{i,t}^{\mathrm{ext,eff}} V_{i,t}\)

Sea cost: \(c^{\mathrm{sea,in}} y_{i,t}^{\mathrm{in}} + c^{\mathrm{sea,out}} y_{i,t}^{\mathrm{out}}\).
\(y_{i,t}^{\mathrm{in}}\) uses **arrival-week** accounting (enters hub inventory in week \(t\)).

## 2. Rail block-train service booking (binary)

For each rail arc \((i,j,\mathrm{rail})\in\mathcal{A}^{\mathrm{rail}}\) and period \(t\in\mathcal{T}\) with \(t+\tau_{ij,\mathrm{rail}}\le H\):

- \(z_{ij,t}\in\{0,1\}\) (1 if rail block-train service on \((i,j)\) departing in week \(t\) is booked before demand is revealed)
- Fixed booking cost: \(f_{ij}^{\mathrm{rail}}\,z_{ij,t}\) (from `topology.arcs.fixed_cost`)
- Couples to Stage-2 rail flow via \(x_{ij,\mathrm{rail},t}^\omega \le F_{ij,\mathrm{rail}}^{\mathrm{cap}}\,z_{ij,t}\) for every scenario \(\omega\in\Omega\).
