"""OR-Tools Two-Stage MILP batched freeze & attribution runner (desktop-wsl ready).

Freezes native OR-Tools MILP failure snapshots under
``results/snapshots_ortools_milp/`` and branches selected arms
(``causal``, ``reverse``, ``random``, ``adversarial``, ``debate``, ``reflexion``)
under ``results/mako/DeepSeek_deepseek-flash/prob_tslp_ecr_milp_k3/<prob_name>/``.

Features:
  - Strictly incremental & restartable: skips existing snapshots and completed
    ``run_manifest.json`` cells.
  - Backfills forward-contract / silent-fault freeze misses automatically until
    ``--target_usable`` usable snapshots are collected (capped by ``--seed_max``).
  - Hard spend guard (``--max_spend_cny``) at DeepSeek list rates.
  - Saves machine-readable summary JSON under ``results/ortools_milp_v1/<short>/``.

Example (Batch 1 low-cost pilot on desktop-wsl):
  .venv/bin/python scripts/run_ortools_batch.py \
      --plant de_swap_demand_supply_source --short deswap \
      --target_usable 5 --arms causal --workers 3 --max_spend_cny 3.5
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from pathlib import Path
from zoneinfo import ZoneInfo

from fsm_stackelberg.constants import GAP_THRESHOLD

CST = ZoneInfo("Asia/Shanghai")
PEAK_BUFFER_MINUTES = 2  # stop launching new LLM jobs 2 min before peak starts
# Optional env overrides (comma-separated YYYY-MM-DD):
#   DEEPSEEK_CN_HOLIDAYS: statutory holidays treated as off-peak all day
#   DEEPSEEK_CN_WORKDAYS: weekend makeup workdays treated as weekdays
_PEAK_LOCK = threading.Lock()


def is_deepseek_offpeak(
    now: datetime.datetime | None = None,
    *,
    buffer_minutes: int = PEAK_BUFFER_MINUTES,
) -> tuple[bool, datetime.datetime | None]:
    """Return ``(allowed, next_offpeak_cst)`` under DeepSeek Beijing off-peak rules.

    Peak (disallowed): Mon–Fri (excluding CN statutory holidays) 09:00–12:00 and
    14:00–18:00 CST. All other times (incl. weekends & CN statutory holidays)
    are off-peak (50% discount).
    """
    dt = (now or datetime.datetime.now(CST)).astimezone(CST)
    date_str = dt.strftime("%Y-%m-%d")
    holidays = {
        s.strip() for s in os.environ.get("DEEPSEEK_CN_HOLIDAYS", "").split(",") if s.strip()
    }
    workdays = {
        s.strip() for s in os.environ.get("DEEPSEEK_CN_WORKDAYS", "").split(",") if s.strip()
    }
    if date_str in holidays:
        return True, None
    is_weekday = (dt.weekday() < 5) or (date_str in workdays)
    if not is_weekday:
        return True, None

    mins = dt.hour * 60 + dt.minute
    if (9 * 60 - buffer_minutes) <= mins < 12 * 60:
        return False, dt.replace(hour=12, minute=0, second=5, microsecond=0)
    if (14 * 60 - buffer_minutes) <= mins < 18 * 60:
        return False, dt.replace(hour=18, minute=0, second=5, microsecond=0)
    return True, None


def wait_for_deepseek_offpeak(policy: str = "wait") -> None:
    """Enforce DeepSeek off-peak-only calling before any LLM subprocess."""
    while True:
        allowed, resume_at = is_deepseek_offpeak()
        if allowed:
            return
        now_cst = datetime.datetime.now(CST)
        if policy == "exit":
            raise SystemExit(
                f"[offpeak-gate] Refusing DeepSeek API call during peak window "
                f"(CST {now_cst:%Y-%m-%d %H:%M:%S}; next off-peak {resume_at:%H:%M:%S})."
            )
        sleep_s = max(10.0, (resume_at - now_cst).total_seconds())
        with _PEAK_LOCK:
            print(
                f"  [offpeak-gate] CST {now_cst:%H:%M:%S} in peak window — "
                f"pausing {sleep_s/60:.1f} min until {resume_at:%H:%M:%S} CST...",
                flush=True,
            )
        time.sleep(min(sleep_s, 300.0))

REPO = Path(__file__).resolve().parent.parent
SNAPSHOTS = REPO / "results" / "snapshots_ortools_milp"
OUT_ROOT = REPO / "results" / "ortools_milp_v1"
DATASET = "prob_tslp_ecr_milp"
IDLE_IN_CNY_PER_M = 1.0
IDLE_OUT_CNY_PER_M = 4.0

ARM_ARGS = {
    "causal": ["--diagnosis_mode", "stackelberg", "--probe_order", "causal"],
    "reverse": ["--diagnosis_mode", "stackelberg", "--probe_order", "reverse"],
    "random": ["--diagnosis_mode", "stackelberg", "--probe_order", "random"],
    "adversarial": ["--diagnosis_mode", "adversarial"],
    "sequential": ["--diagnosis_mode", "sequential"],
    "debate": ["--diagnosis_mode", "debate"],
    "reflexion": ["--diagnosis_mode", "reflexion"],
}


def results_root(
    prob_name: str,
    provider: str = "DeepSeek",
    model: str = "deepseek-flash",
) -> Path:
    model_tag = model.replace("/", "-").replace(":", "-")
    return (
        REPO
        / "results"
        / "mako"
        / f"{provider}_{model_tag}"
        / f"{DATASET}_k3"
        / prob_name
    )


def snapshot_dir(plant: str, prob_name: str, seed: int) -> Path:
    if prob_name == "smoke_H4_Omega5":
        return SNAPSHOTS / f"{plant}_s{seed}"
    return SNAPSHOTS / f"{prob_name}_{plant}_s{seed}"


def base_cmd(
    prob_name: str,
    provider: str = "DeepSeek",
    model: str = "deepseek-flash",
) -> list[str]:
    return [
        sys.executable,
        "-u",
        "-m",
        "fsm_stackelberg.main",
        "--dataset",
        DATASET,
        "--prob_name",
        prob_name,
        "--provider",
        provider,
        "--model",
        model,
        "--knowledge",
        "progressive",
        "--max_retries",
        "3",
        "--omega_source",
        "evidence_rank",
        "--rank_method",
        "hybrid",
    ]


def est_cny(prompt_tok: int, comp_tok: int) -> float:
    return (prompt_tok * IDLE_IN_CNY_PER_M + comp_tok * IDLE_OUT_CNY_PER_M) / 1e6


def read_manifest_cost(run_dir: Path) -> tuple[int, int, float]:
    mf = run_dir / "run_manifest.json"
    if not mf.exists():
        return 0, 0, 0.0
    try:
        m = json.loads(mf.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return 0, 0, 0.0
    cost = m.get("cost") or {}
    pt = int(cost.get("prompt_tokens") or 0)
    ct = int(cost.get("completion_tokens") or 0)
    return pt, ct, est_cny(pt, ct)


def load_cell_summary(run_dir: Path, snap_path: Path) -> dict | None:
    mf = run_dir / "run_manifest.json"
    if not mf.exists():
        return None
    m = json.loads(mf.read_text(encoding="utf-8"))
    snap = json.loads((snap_path / "snapshot_state.json").read_text(encoding="utf-8"))
    surface = snap.get("gurobi_status") or "CRASH"

    insp = m.get("inspection") or {}
    ep = insp.get("episode_payoff") or {}
    outcome = m.get("outcome") or {}
    cost = m.get("cost") or {}
    cfg = m.get("config") or {}

    gap = outcome.get("gap_percent")
    within = (gap <= GAP_THRESHOLD * 100) if gap is not None else bool(
        outcome.get("practical_optimal")
    )
    practical = bool(outcome.get("solver_optimal")) and within
    forward = int(cfg.get("snapshot_forward_tokens") or 0)
    total = int(cost.get("total_tokens") or 0)
    pt = int(cost.get("prompt_tokens") or 0)
    ct = int(cost.get("completion_tokens") or 0)
    loop_tokens = max(0, total - forward)

    # Guard against transient API/infra crashes that wrote a 0-token manifest
    # without running any diagnosis-repair loop.
    if loop_tokens == 0 and not practical:
        return None

    rank_top = None
    diag_r1 = run_dir / "artifacts" / "diagnosis_r1.json"
    if diag_r1.exists():
        d1 = json.loads(diag_r1.read_text(encoding="utf-8"))
        ip = d1.get("inspection_policy") or {}
        rk = ip.get("rank") or []
        rank_top = rk[0] if rk else d1.get("error_agent")

    return {
        "surface": surface,
        "first_probe_hit": bool(insp.get("first_probe_hit")),
        "first_probe_layer": insp.get("first_probe_layer") or rank_top,
        "verified": bool(ep.get("verified_attribution_hit")) and practical,
        "ssr": practical,
        "gap_percent": gap,
        "loop_tokens": loop_tokens,
        "est_cny": round(est_cny(pt, ct), 4),
    }


def run_subprocess(
    prob_name: str,
    suffix: str,
    extra_args: list[str],
    log_path: Path,
    *,
    provider: str = "DeepSeek",
    model: str = "deepseek-flash",
    peak_policy: str = "wait",
) -> tuple[int, float]:
    if provider.strip().lower() == "deepseek":
        wait_for_deepseek_offpeak(policy=peak_policy)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [*base_cmd(prob_name, provider=provider, model=model), *extra_args]
    env = {**os.environ, "MAKO_RESULT_SUFFIX": suffix}
    t0 = time.time()
    with log_path.open("w", encoding="utf-8") as fh:
        try:
            proc = subprocess.run(
                cmd, cwd=REPO, env=env, stdout=fh, stderr=subprocess.STDOUT, timeout=1200
            )
            rc = proc.returncode
        except subprocess.TimeoutExpired:
            rc = -9
    return rc, round(time.time() - t0, 1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--plant", required=True)
    ap.add_argument("--short", required=True)
    ap.add_argument("--prob_name", default="smoke_H4_Omega5")
    ap.add_argument("--provider", default="DeepSeek")
    ap.add_argument("--model", default="deepseek-flash")
    ap.add_argument("--seed_start", type=int, default=1)
    ap.add_argument("--seed_max", type=int, default=40)
    ap.add_argument("--target_usable", type=int, default=5)
    ap.add_argument("--arms", default="causal")
    ap.add_argument("--prefix", default="ort1")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--max_spend_cny", type=float, default=5.0)
    args = ap.parse_args()

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    for a in arms:
        if a not in ARM_ARGS:
            raise ValueError(f"Unknown arm {a!r}; choose from {sorted(ARM_ARGS)}")

    out_dir = OUT_ROOT / args.short
    log_dir = out_dir / "logs"
    out_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    state_path = out_dir / "state.json"

    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
    else:
        state = {
            "plant": args.plant,
            "short": args.short,
            "prob_name": args.prob_name,
            "usable_seeds": [],
            "failed_freezes": [],
            "est_spend_cny": 0.0,
            "cells": {},
        }

    lock = threading.Lock()

    def save_state() -> None:
        tmp = state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(state_path)

    def process_seed(seed: int) -> str:
        snap = snapshot_dir(args.plant, args.prob_name, seed)
        freeze_suffix = f"{args.prefix}_{args.short}_freeze_s{seed}"
        if not (snap / "snapshot_state.json").exists():
            rc, dur = run_subprocess(
                args.prob_name,
                freeze_suffix,
                ["--inject", args.plant, "--snapshot_dir", str(snap), "--diagnosis_mode", "stackelberg"],
                log_dir / f"{freeze_suffix}.log",
                provider=args.provider,
                model=args.model,
            )
            _, _, cny = read_manifest_cost(
                results_root(args.prob_name, args.provider, args.model) / freeze_suffix
            )
            with lock:
                state["est_spend_cny"] = round(state["est_spend_cny"] + cny, 4)
                if not (snap / "snapshot_state.json").exists():
                    if f"s{seed}" not in state["failed_freezes"]:
                        state["failed_freezes"].append(f"s{seed}")
                    save_state()
                    print(f"  [freeze s{seed:<2d}] MISS/SILENT (rc={rc}, {dur}s, ¥{cny:.3f})", flush=True)
                    return "freeze_miss"
                save_state()
            print(f"  [freeze s{seed:<2d}] OK ({dur}s, ¥{cny:.3f})", flush=True)

        # Snapshot exists: run requested arms serially for this seed
        arm_results = {}
        for arm in arms:
            with lock:
                if state["est_spend_cny"] >= args.max_spend_cny:
                    return "budget_cap"
            suffix = f"{args.prefix}_{args.short}_{arm}_s{seed}"
            run_dir = results_root(args.prob_name, args.provider, args.model) / suffix
            summary = load_cell_summary(run_dir, snap)
            skipped = summary is not None
            dur = 0.0
            if not skipped:
                extra = ["--resume_from", str(snap), *ARM_ARGS[arm]]
                if arm == "random":
                    extra.extend(["--probe_seed", str(seed)])
                rc, dur = run_subprocess(
                    args.prob_name,
                    suffix,
                    extra,
                    log_dir / f"{suffix}.log",
                    provider=args.provider,
                    model=args.model,
                )
                summary = load_cell_summary(run_dir, snap)
                if summary is None:
                    summary = {"ok": False, "rc": rc, "duration_s": dur}
                    # Surface the concrete error line immediately on startup/API failure.
                    lp = log_dir / f"{suffix}.log"
                    if lp.exists():
                        tail = [ln.strip() for ln in lp.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
                        if tail:
                            summary["err"] = tail[-1][:180]
                else:
                    summary["ok"] = rc == 0
                    summary["duration_s"] = dur
            arm_results[arm] = summary
            with lock:
                if not skipped and summary and "est_cny" in summary:
                    state["est_spend_cny"] = round(state["est_spend_cny"] + summary["est_cny"], 4)
                state["cells"].setdefault(f"s{seed}", {})[arm] = summary
                save_state()
            tag = "SKIP" if skipped else f"{dur}s"
            err_note = f" ERR={summary['err']}" if summary.get("err") else ""
            print(
                f"  [{arm:11s} s{seed:<2d}] surf={summary.get('surface','?'):10s} "
                f"FP={str(summary.get('first_probe_hit')):5s} "
                f"probe1={str(summary.get('first_probe_layer')):16s} "
                f"VA={str(summary.get('verified')):5s} SSR={str(summary.get('ssr')):5s} "
                f"tok={summary.get('loop_tokens',0):>7d} ({tag}){err_note}",
                flush=True,
            )

        with lock:
            if f"s{seed}" not in state["usable_seeds"]:
                state["usable_seeds"].append(f"s{seed}")
            save_state()
        return "usable"

    print(
        f"[ortools_batch] engine={args.provider}/{args.model} dataset={DATASET} "
        f"plant={args.plant} short={args.short} target={args.target_usable} "
        f"arms={arms} workers={args.workers} cap=¥{args.max_spend_cny:.2f}",
        flush=True,
    )

    next_seed = args.seed_start
    inflight: dict[Future, int] = {}
    seed_attempts: dict[int, int] = {}
    max_attempts_per_seed = 2
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        while True:
            with lock:
                usable_cnt = len(state["usable_seeds"])
                spend = state["est_spend_cny"]
                tried = set(state["usable_seeds"]) | set(state["failed_freezes"])
            # Check if existing usable seeds still need new arms (bounded retries)
            need_arms_seeds = []
            with lock:
                for sk in state["usable_seeds"]:
                    s_int = int(sk[1:])
                    if seed_attempts.get(s_int, 0) >= max_attempts_per_seed:
                        continue
                    done_arms = state["cells"].get(sk, {})
                    if any(
                        a not in done_arms
                        or (
                            done_arms[a].get("loop_tokens", 0) == 0
                            and not done_arms[a].get("ssr")
                        )
                        for a in arms
                    ):
                        need_arms_seeds.append(s_int)

            while len(inflight) < args.workers and spend < args.max_spend_cny:
                # Prioritize completing missing arms on already-usable seeds
                pending_existing = [s for s in need_arms_seeds if s not in inflight.values()]
                if pending_existing:
                    s = pending_existing[0]
                    seed_attempts[s] = seed_attempts.get(s, 0) + 1
                    inflight[pool.submit(process_seed, s)] = s
                    continue
                if usable_cnt + len(inflight) >= args.target_usable:
                    break
                while next_seed <= args.seed_max and (
                    f"s{next_seed}" in tried or next_seed in inflight.values()
                ):
                    next_seed += 1
                if next_seed > args.seed_max:
                    break
                s = next_seed
                next_seed += 1
                seed_attempts[s] = seed_attempts.get(s, 0) + 1
                inflight[pool.submit(process_seed, s)] = s

            if not inflight:
                break
            done, _ = wait(inflight.keys(), return_when=FIRST_COMPLETED)
            for fut in done:
                inflight.pop(fut)
                fut.result()

    # Final aggregate printout
    print("\n=== OR-Tools MILP Batch Summary ===", flush=True)
    agg = {}
    for arm in arms:
        cells = [
            state["cells"][sk][arm]
            for sk in state["usable_seeds"]
            if arm in state["cells"].get(sk, {}) and "first_probe_hit" in state["cells"][sk][arm]
        ]
        n = len(cells)
        fp = sum(1 for c in cells if c["first_probe_hit"])
        va = sum(1 for c in cells if c["verified"])
        ssr = sum(1 for c in cells if c["ssr"])
        mtok = int(sum(c["loop_tokens"] for c in cells) / n) if n else 0
        agg[arm] = {"n": n, "first_probe": fp, "verified": va, "ssr": ssr, "mean_loop_tokens": mtok}
        print(f"  {arm:12s}: FP={fp}/{n}  VA={va}/{n}  SSR={ssr}/{n}  mean_loop_tokens={mtok}", flush=True)

    state["agg"] = agg
    save_state()
    print(
        f"Saved -> {state_path} (usable={len(state['usable_seeds'])}, "
        f"freeze_misses={len(state['failed_freezes'])}, est_spend=¥{state['est_spend_cny']:.3f})",
        flush=True,
    )


if __name__ == "__main__":
    main()
