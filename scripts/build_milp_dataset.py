"""Build the realistic Two-Stage Stochastic MILP ECR benchmark dataset (OR-Tools HIGHS).

Calibrated to Northeast China sea-land empty container repositioning (CNY / TEU, weekly):
  1. Closes the end-of-horizon in-transit black hole: dispatches are only
     admissible when t + tau_{ij,k} <= H.
  2. Adds Stage-1 binary rail block-train bookings z_{ij,t} in {0, 1} with
     realistic corridor weekly capacities (400 TEU/week sea-dry trunk, 200 TEU/week
     dry-dry lateral) and distance-scaled fixed booking costs (12,000 + 25 * km).
  3. Calibrates road weekly capacities (400 TEU/week trunk, 250 TEU/week lateral),
     yard caps (2,000 TEU seaports, 1,000 TEU dry ports), terminal safety inventory
     floors I_{n,H}^w >= I_min[n] (= 0.20 * I0[n]), and bounded emergency leasing
     R_max (200 TEU/week seaports, 100 TEU/week dry ports).
  4. Replaces unbounded leasing/big-M spill with bounded leasing + unmet-demand
     shortage recourse u (c_short = 10,000) and external yard overflow s
     (c_overflow = 20,000), ensuring relatively complete recourse.
  5. Models a realistic export-peak regional deficit (demand scaled by 1.15x vs
     local empty supply) so Stage-1 ocean inbound repositioning y_in > 0 actively
     hedges demand uncertainty against expensive local leasing/shortage.

Writes sample.json and OR-Tools HIGHS ground-truth optimal.json into
dataset/prob_tslp_ecr_milp/instances/{smoke_H4_Omega5,fam_H4_Omega10,fam_H6_Omega5}/.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from ortools.linear_solver import pywraplp

REPO = Path(__file__).resolve().parent.parent
SRC_ROOT = REPO / "dataset" / "prob_tslp_ecr_demand" / "instances"
DST_ROOT = REPO / "dataset" / "prob_tslp_ecr_milp"

INSTANCES = ("smoke_H4_Omega5", "fam_H4_Omega10", "fam_H6_Omega5")

# Realistic Northeast China sea-land ECR calibrations (TEU/week, CNY/TEU)
RAIL_CAP_TRUNK_TEU = 400.0     # ~4 block trains/week on sea-dry trunk corridors
RAIL_CAP_LATERAL_TEU = 200.0   # ~2 block trains/week on dry-dry lateral corridors
ROAD_CAP_TRUNK_TEU = 400.0     # flexible trucking on sea-dry corridors
ROAD_CAP_LATERAL_TEU = 250.0   # flexible trucking on dry-dry corridors
RAIL_FIXED_BASE = 12000.0      # fixed block-train marshaling/charter base (CNY)
RAIL_FIXED_PER_KM = 25.0       # distance-scaled rail service fixed cost (CNY/km)
YARD_CAP_SEA_TEU = 2000.0
YARD_CAP_DRY_TEU = 1000.0
TERMINAL_INV_RATIO = 0.80      # I_min = 80% of I0 (steady-state rolling-horizon floor: 400 sea, 240 dry)
LEASE_CAP_SEA_TEU = 200.0
LEASE_CAP_DRY_TEU = 100.0
C_SHORT = 10000.0              # unmet export demand penalty (CNY/TEU)
C_OVERFLOW = 20000.0           # external yard overflow penalty (CNY/TEU)
DEMAND_SCALE = 1.15            # export-peak regional deficit (~15%)

DESCRIPTION_TXT = """\
A liner operator must reposition empty containers under **export-demand
uncertainty** on a Northeast China sea–land network of hub seaports, spoke
seaports, and dry ports. There are **no** shipper or consignee street nodes.
Empty supply is an **exogenous deterministic** parameter; randomness appears
only in scenario-dependent export demand.

**Task.** For one rolling-horizon planning window, formulate and solve a
**two-stage stochastic mixed-integer linear program (MILP)** as a single
extensive-form deterministic equivalent (DEP).

- **Stage 1 (here-and-now, mixed-integer):** before demand scenarios are
  revealed, choose (i) continuous hub sea repositioning arrivals and departures
  (`y_in`, `y_out`) utilizing residual vessel slot capacities on the fixed
  weekly liner schedule (`vessel_calls`, `B_in`, `B_out`, `D_ext_eff`), and
  (ii) binary rail block-train service bookings (`z[i,j,t] in {0, 1}`) on rail
  arcs with valid in-window arrival (`t + transit_time <= H`), incurring fixed
  rail booking costs (`fixed_cost`).
- **Stage 2 (wait-and-see, continuous):** for each demand scenario, optimize
  inland repositioning flows on allowed road/rail arcs (only for departures
  arriving within the planning window, `t + transit_time <= H`, with rail flows
  bounded by booked rail capacity `capacity * z`), inventories (respecting yard
  capacities `U_cap` and terminal safety inventory floors `I_min` at period `H`),
  bounded emergency leasing (`r <= R_max`), unmet-demand shortage (`u`), and
  external yard overflow (`s`). Shortage and overflow carry high penalties and
  jointly ensure relatively complete recourse.

**Objective (categories).** Minimize Stage-1 cost (sea repositioning + fixed
rail block-train booking) plus expected Stage-2 cost (inland repositioning +
inventory holding + emergency leasing + unmet-demand shortage + yard overflow).
Exact symbols, constraints, and inventory balances are provided as optional
domain knowledge modules—request them by name from the catalog when needed.

**Data and output.** Use the numeric sets and parameters in the provided data
file (`H` simply denotes the final period `max(periods)` of the `periods` set,
not a separate derived parameter; all numeric inputs are physical catalog
parameters, so `derived_parameters` is empty). Implement the DEP in
**OR-Tools (`ortools.linear_solver.pywraplp`, `HIGHS` solver)** and report the
optimal objective value.
"""


def upgrade_sample(raw: dict[str, Any]) -> dict[str, Any]:
    """Return a realistically calibrated Two-Stage MILP sample dict."""
    sample = json.loads(json.dumps(raw))
    seas = set(sample["sets"]["seas"])
    nodes = sample["sets"]["nodes"]

    # 1. Calibrate topology.arcs: realistic trunk/lateral capacities + rail fixed cost
    for arc in sample["topology"]["arcs"]:
        is_trunk = (arc["from"] in seas) or (arc["to"] in seas)
        if arc["mode"] == "rail":
            arc["capacity"] = float(RAIL_CAP_TRUNK_TEU if is_trunk else RAIL_CAP_LATERAL_TEU)
            arc["fixed_cost"] = round(
                RAIL_FIXED_BASE + RAIL_FIXED_PER_KM * float(arc["distance_km"]), 2
            )
        else:
            arc["capacity"] = float(ROAD_CAP_TRUNK_TEU if is_trunk else ROAD_CAP_LATERAL_TEU)
            arc["fixed_cost"] = 0.0

    # 2. Calibrate export-peak demand deficit so Stage-1 y_in actively hedges uncertainty
    sd = sample["supply_demand"]
    for rec in sd["eta"]:
        rec["value"] = round(float(rec["value"]) * DEMAND_SCALE, 4)
    for rec in sd["eta_bar"]:
        rec["value"] = round(float(rec["value"]) * DEMAND_SCALE, 4)

    # 3. Calibrate inventory block: yard caps, terminal I_min, lease cap R_max, penalties
    inv = sample["inventory"]
    i0_map = {r["node"]: float(r["value"]) for r in inv["I0"]}
    inv["U_cap"] = [
        {"node": n, "value": float(YARD_CAP_SEA_TEU if n in seas else YARD_CAP_DRY_TEU)}
        for n in nodes
    ]
    inv["I_min"] = [
        {"node": n, "value": round(TERMINAL_INV_RATIO * i0_map[n], 2)} for n in nodes
    ]
    inv["R_max"] = [
        {"node": n, "value": float(LEASE_CAP_SEA_TEU if n in seas else LEASE_CAP_DRY_TEU)}
        for n in nodes
    ]
    inv["c_short"] = float(C_SHORT)
    inv.pop("c_spill", None)
    inv["c_overflow"] = float(C_OVERFLOW)

    # 4. Update metadata
    meta = dict(sample.get("_meta") or {})
    meta.update(
        {
            "problem": "tslp_ecr_milp",
            "formulation": "two_stage_MILP_DEP_M1_M2",
            "variable_domain": "mixed_integer_stage1_rail_binary_continuous_TEU",
            "admissible_departure_rule": "t + transit_time <= H",
            "demand_scale": DEMAND_SCALE,
            "solver": "ortools_HIGHS",
        }
    )
    sample["_meta"] = meta
    return sample


def solve_milp_ground_truth(
    sample: dict[str, Any],
    *,
    drop_sea: bool = False,
    swap_de: bool = False,
) -> dict[str, Any]:
    """Solve the exact extensive-form two-stage MILP with OR-Tools HIGHS."""
    sets = sample["sets"]
    hubs, spokes = sets["hubs"], sets["spokes"]
    nodes = sets["nodes"]
    T = [int(t) for t in sets["periods"]]
    H = max(T)
    Omega = [int(w) for w in sets["scenarios"]]
    arcs = sample["topology"]["arcs"]
    fs, sd, inv = sample["first_stage"], sample["supply_demand"], sample["inventory"]

    V = {(r["hub"], int(r["period"])): float(r["calls"]) for r in fs["vessel_calls"]}
    B_in = {r["hub"]: float(r["value"]) for r in fs["B_in"]}
    B_out = {r["hub"]: float(r["value"]) for r in fs["B_out"]}
    D_ext = {(r["hub"], int(r["period"])): float(r["value"]) for r in fs["D_ext_eff"]}
    xi = {(r["node"], int(r["period"])): float(r["value"]) for r in sd["xi"]}
    E = {(r["node"], int(r["period"])): float(r["value"]) for r in sd["E"]}
    eta = {
        (int(r["scenario"]), r["node"], int(r["period"])): float(r["value"])
        for r in sd["eta"]
    }
    pi = {int(r["scenario"]): float(r["probability"]) for r in sd["scenario_probability"]}

    if swap_de:
        eta_bar = {(r["node"], int(r["period"])): float(r["value"]) for r in sd["eta_bar"]}
        xi, eta = dict(eta_bar), {(w, n, t): xi[(n, t)] for w in Omega for n in nodes for t in T}

    I0 = {r["node"]: float(r["value"]) for r in inv["I0"]}
    I_min = {r["node"]: float(r["value"]) for r in inv["I_min"]}
    U_cap = {r["node"]: float(r["value"]) for r in inv["U_cap"]}
    R_max = {r["node"]: float(r["value"]) for r in inv["R_max"]}
    c_hold = {r["node"]: float(r["value"]) for r in inv["c_hold"]}
    c_lease = {r["node"]: float(r["value"]) for r in inv["c_lease"]}
    c_short = float(inv["c_short"])
    c_over = float(inv["c_overflow"])

    t0 = time.time()
    solver = pywraplp.Solver.CreateSolver("HIGHS")
    if solver is None:
        raise RuntimeError("OR-Tools HIGHS backend unavailable")
    solver.SetTimeLimit(120_000)
    inf = solver.infinity()

    # Stage-1 variables
    y_in = {(i, t): solver.NumVar(0.0, inf, f"y_in_{i}_{t}") for i in hubs for t in T}
    y_out = {(i, t): solver.NumVar(0.0, inf, f"y_out_{i}_{t}") for i in hubs for t in T}

    rail_arcs = [a for a in arcs if a["mode"] == "rail"]
    road_arcs = [a for a in arcs if a["mode"] == "road"]

    z = {}
    for a in rail_arcs:
        i, j, tau = a["from"], a["to"], int(a["transit_time"])
        for t in T:
            if t + tau <= H:
                z[(i, j, t)] = solver.BoolVar(f"z_{i}_{j}_{t}")

    # Stage-2 variables (only admissible departure windows t + tau <= H)
    x = {}
    for w in Omega:
        for a in arcs:
            i, j, k, tau, cap = (
                a["from"],
                a["to"],
                a["mode"],
                int(a["transit_time"]),
                float(a["capacity"]),
            )
            for t in T:
                if t + tau <= H:
                    x[(w, i, j, k, t)] = solver.NumVar(
                        0.0, cap, f"x_{w}_{i}_{j}_{k}_{t}"
                    )

    I = {
        (w, n, t): solver.NumVar(0.0, U_cap[n], f"I_{w}_{n}_{t}")
        for w in Omega
        for n in nodes
        for t in T
    }
    r = {
        (w, n, t): solver.NumVar(0.0, R_max[n], f"r_{w}_{n}_{t}")
        for w in Omega
        for n in nodes
        for t in T
    }
    u = {
        (w, n, t): solver.NumVar(0.0, inf, f"u_{w}_{n}_{t}")
        for w in Omega
        for n in nodes
        for t in T
    }
    s = {
        (w, n, t): solver.NumVar(0.0, inf, f"s_{w}_{n}_{t}")
        for w in Omega
        for n in nodes
        for t in T
    }

    # Stage-1 sea capacity & export floor constraints
    for i in hubs:
        for t in T:
            solver.Add(y_in[(i, t)] <= B_in[i] * V[(i, t)], f"sea_in_cap_{i}_{t}")
            solver.Add(y_out[(i, t)] <= B_out[i] * V[(i, t)], f"sea_out_cap_{i}_{t}")
            solver.Add(y_out[(i, t)] >= D_ext[(i, t)] * V[(i, t)], f"sea_export_floor_{i}_{t}")
            if drop_sea:
                solver.Add(y_in[(i, t)] == 0.0, f"sea_zero_in_{i}_{t}")
                solver.Add(y_out[(i, t)] == 0.0, f"sea_zero_out_{i}_{t}")

    # Stage-1 / Stage-2 rail booking coupling constraints
    for w in Omega:
        for a in rail_arcs:
            i, j, tau, cap = a["from"], a["to"], int(a["transit_time"]), float(a["capacity"])
            for t in T:
                if t + tau <= H:
                    solver.Add(
                        x[(w, i, j, "rail", t)] <= cap * z[(i, j, t)],
                        f"rail_booking_cap_{w}_{i}_{j}_{t}",
                    )

    # Pre-index in-window inflows and outflows
    in_map = {(n, t): [] for n in nodes for t in T}
    out_map = {(n, t): [] for n in nodes for t in T}
    for a in arcs:
        i, j, k, tau = a["from"], a["to"], a["mode"], int(a["transit_time"])
        for t in T:
            if t + tau <= H:
                out_map[(i, t)].append((i, j, k, t))
                in_map[(j, t + tau)].append((i, j, k, t))

    # Stage-2 inventory balance and terminal safety inventory floor
    for w in Omega:
        for t in T:
            for n in nodes:
                I_prev = I0[n] if t == T[0] else I[(w, n, t - 1)]
                inflow = solver.Sum(
                    x[(w, i, j, k, td)] for (i, j, k, td) in in_map[(n, t)]
                )
                outflow = solver.Sum(
                    x[(w, i, j, k, td)] for (i, j, k, td) in out_map[(n, t)]
                )
                rhs = (
                    I_prev
                    + xi[(n, t)]
                    + r[(w, n, t)]
                    + u[(w, n, t)]
                    + inflow
                    - outflow
                    - eta[(w, n, t)]
                    - s[(w, n, t)]
                )
                if n in hubs:
                    rhs = rhs + y_in[(n, t)] - y_out[(n, t)]
                elif n in spokes:
                    rhs = rhs + E.get((n, t), 0.0)
                solver.Add(I[(w, n, t)] == rhs, f"inventory_balance_{w}_{n}_{t}")

        for n in nodes:
            solver.Add(I[(w, n, H)] >= I_min[n], f"terminal_inv_floor_{w}_{n}")

    # Objective
    sea_expr = solver.Sum(
        float(fs["c_sea_in"]) * y_in[(i, t)] + float(fs["c_sea_out"]) * y_out[(i, t)]
        for i in hubs
        for t in T
    )
    rail_fixed_map = {(a["from"], a["to"]): float(a["fixed_cost"]) for a in rail_arcs}
    rail_fix_expr = solver.Sum(
        rail_fixed_map[(i, j)] * var for (i, j, t), var in z.items()
    )
    stage2_expr = 0.0
    for w in Omega:
        land_w = solver.Sum(
            float(a["unit_cost"]) * x[(w, a["from"], a["to"], a["mode"], t)]
            for a in arcs
            for t in T
            if t + int(a["transit_time"]) <= H
        )
        node_w = solver.Sum(
            c_hold[n] * I[(w, n, t)]
            + c_lease[n] * r[(w, n, t)]
            + c_short * u[(w, n, t)]
            + c_over * s[(w, n, t)]
            for n in nodes
            for t in T
        )
        stage2_expr = stage2_expr + pi[w] * (land_w + node_w)

    solver.Minimize(sea_expr + rail_fix_expr + stage2_expr)
    status = solver.Solve()
    solve_s = round(time.time() - t0, 3)
    if status != pywraplp.Solver.OPTIMAL:
        return {"status": "INFEASIBLE" if status == pywraplp.Solver.INFEASIBLE else str(status), "solve_time_sec": solve_s}

    sea_val = sum(
        float(fs["c_sea_in"]) * y_in[(i, t)].solution_value()
        + float(fs["c_sea_out"]) * y_out[(i, t)].solution_value()
        for i in hubs
        for t in T
    )
    rail_fix_val = sum(
        rail_fixed_map[(i, j)] * var.solution_value() for (i, j, t), var in z.items()
    )
    land_val = sum(
        pi[w] * float(a["unit_cost"]) * x[(w, a["from"], a["to"], a["mode"], t)].solution_value()
        for w in Omega
        for a in arcs
        for t in T
        if t + int(a["transit_time"]) <= H
    )
    hold_val = sum(
        pi[w] * c_hold[n] * I[(w, n, t)].solution_value()
        for w in Omega
        for n in nodes
        for t in T
    )
    lease_val = sum(
        pi[w] * c_lease[n] * r[(w, n, t)].solution_value()
        for w in Omega
        for n in nodes
        for t in T
    )
    short_val = sum(
        pi[w] * c_short * u[(w, n, t)].solution_value()
        for w in Omega
        for n in nodes
        for t in T
    )
    over_val = sum(
        pi[w] * c_over * s[(w, n, t)].solution_value()
        for w in Omega
        for n in nodes
        for t in T
    )
    rail_teu = sum(
        pi[w] * x[(w, a["from"], a["to"], "rail", t)].solution_value()
        for w in Omega
        for a in rail_arcs
        for t in T
        if t + int(a["transit_time"]) <= H
    )
    road_teu = sum(
        pi[w] * x[(w, a["from"], a["to"], "road", t)].solution_value()
        for w in Omega
        for a in road_arcs
        for t in T
        if t + int(a["transit_time"]) <= H
    )
    lease_teu = sum(
        pi[w] * r[(w, n, t)].solution_value() for w in Omega for n in nodes for t in T
    )
    short_teu = sum(
        pi[w] * u[(w, n, t)].solution_value() for w in Omega for n in nodes for t in T
    )
    over_teu = sum(
        pi[w] * s[(w, n, t)].solution_value() for w in Omega for n in nodes for t in T
    )
    z_booked = [
        f"{i}->{j}@t{t}" for (i, j, t), var in sorted(z.items()) if var.solution_value() > 0.5
    ]

    return {
        "status": "Optimal",
        "objective": float(solver.Objective().Value()),
        "solver": "ortools_HIGHS_MILP_DEP",
        "solve_time_sec": solve_s,
        "cost_breakdown": {
            "sea": round(sea_val, 4),
            "rail_fixed": round(rail_fix_val, 4),
            "land": round(land_val, 4),
            "hold": round(hold_val, 4),
            "lease": round(lease_val, 4),
            "shortage": round(short_val, 4),
            "overflow": round(over_val, 4),
        },
        "expected_teu": {
            "rail": round(rail_teu, 2),
            "road": round(road_teu, 2),
            "lease": round(lease_teu, 2),
            "shortage": round(short_teu, 2),
            "overflow": round(over_teu, 2),
        },
        "first_stage": {
            "y_in": {
                f"{i}_{t}": round(y_in[(i, t)].solution_value(), 4)
                for i in hubs
                for t in T
                if y_in[(i, t)].solution_value() > 1e-6
            },
            "y_out": {
                f"{i}_{t}": round(y_out[(i, t)].solution_value(), 4)
                for i in hubs
                for t in T
                if y_out[(i, t)].solution_value() > 1e-6
            },
            "y_in_total": round(sum(v.solution_value() for v in y_in.values()), 2),
            "y_out_total": round(sum(v.solution_value() for v in y_out.values()), 2),
            "z_rail_booked_count": len(z_booked),
            "z_rail_total_binary": len(z),
            "z_rail_booked": z_booked,
        },
        "num_variables": solver.NumVariables(),
        "num_binary": len(z),
        "num_constraints": solver.NumConstraints(),
        "meta": sample.get("_meta", {}),
    }


def main() -> None:
    DST_ROOT.mkdir(parents=True, exist_ok=True)
    (DST_ROOT / "description.txt").write_text(DESCRIPTION_TXT, encoding="utf-8")

    for name in INSTANCES:
        raw = json.loads((SRC_ROOT / name / "sample.json").read_text(encoding="utf-8"))
        upgraded = upgrade_sample(raw)
        opt = solve_milp_ground_truth(upgraded)
        if opt.get("status") != "Optimal":
            raise RuntimeError(f"{name} failed to solve optimally: {opt}")

        out_dir = DST_ROOT / "instances" / name
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "sample.json").write_text(
            json.dumps(upgraded, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        (out_dir / "optimal.json").write_text(
            json.dumps(opt, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        fs = opt["first_stage"]
        teu = opt["expected_teu"]
        print(
            f"[OK] {name:16s} obj={opt['objective']:12.2f} "
            f"y_in={fs['y_in_total']:6.1f} y_out={fs['y_out_total']:5.1f} "
            f"z={fs['z_rail_booked_count']}/{opt['num_binary']} "
            f"rail={teu['rail']:6.1f} road={teu['road']:5.1f} "
            f"lease={teu['lease']:4.1f} short={teu['shortage']:4.1f} over={teu['overflow']:4.1f} "
            f"time={opt['solve_time_sec']}s"
        )
        if name == "smoke_H4_Omega5":
            f_me = solve_milp_ground_truth(upgraded, drop_sea=True)
            f_de = solve_milp_ground_truth(upgraded, swap_de=True)
            print(f"     F_ME check: {f_me}")
            if f_de.get("status") == "Optimal":
                gap = abs(f_de["objective"] - opt["objective"]) / opt["objective"] * 100
                print(f"     F_DE check: obj={f_de['objective']:.2f} (gap={gap:.2f}%)")


if __name__ == "__main__":
    main()
