#!/usr/bin/env bash
# Nightly off-peak densifier: bring four Exp-A campaigns to 30 usable seeds.
# Registered in WSL crontab as "30 0 * * *" (DeepSeek off-peak 00:30-08:30 CST).
# Design notes:
#   - run_p4_grid.py resumes by itself (existing run_manifest.json skipped,
#     failed freezes backfilled with later seeds), so any night is safe to
#     start from whatever state is on disk.
#   - flock prevents overlap if one night's batch runs past the next 00:30.
#   - data collection only: never runs summarize_p4_grid.py, never touches
#     summary.json / figures / manuscript; crashed cells are reported, not
#     retried or deleted (daytime review decides).
#   - self-removing: once all four campaigns hold 30 usable seeds, the
#     crontab entry is deleted so no further nights fire.
# Usage: scripts/densify_night.sh [--status]   (--status = read-only check)
set -u
REPO=/home/pengkangzhen/projects/research/fsm-stackelberg
cd "$REPO" || exit 1
export PATH="$HOME/.local/bin:$PATH"
LOGDIR=results/densify_logs
mkdir -p "$LOGDIR"
NIGHT_LOG="$LOGDIR/night_$(date +%Y%m%d).log"
LOCK=/tmp/fsm_densify_night.lock

exec 9>"$LOCK"
if ! flock -n 9; then
  echo "[densify] $(date '+%F %T') another instance holds the lock; skip" >> "$NIGHT_LOG"
  exit 0
fi

CAMPAIGNS=(
  # name  state_dir  plant  short  prob_name  state_root  prefix  seed_start  seed_max  max_spend_cny
  # seed_max raised 2026-10-10: the 402 storm (2026-09-30, see probe_api) burned
  # every seed up to the old caps (60/75/45/45) as instant failed freezes.
  "pdbal  results/p4_grid/pdbal            pd_comment_out_balance       pdbal       smoke_H4_Omega5  results/p4_grid       p4  18 130 35"
  "deswap results/p4_grid/deswap           de_swap_demand_supply_source deswap      smoke_H4_Omega5  results/p4_grid       p4  23 150 45"
  "famH4  results/instance_family/famH4O10_mefz me_force_zero_sea        famH4O10_mefz fam_H4_Omega10 results/instance_family p5 14 120 30"
  "famH6  results/instance_family/famH6O5_mefz  me_force_zero_sea        famH6O5_mefz  fam_H6_Omega5  results/instance_family p5 12 120 30"
)

usable() { python3 -c "import json;print(len(json.load(open('$1/state.json'))['usable_seeds']))"; }
spend()  { python3 -c "import json;print(json.load(open('$1/state.json'))['est_spend_cny'])"; }
now_hhmm() { date +%H%M; }

probe_api() {  # abort the night before burning seeds if the provider rejects calls
  # (2026-09-30 lesson: a 402 Insufficient-Balance storm consumed every
  # remaining seed as instant 0-token "failed freezes" on four campaigns)
  local key base code
  key=$(grep -m1 '^DEEPSEEK_API_KEY=' .env | cut -d= -f2-)
  base=$(grep -m1 '^DEEPSEEK_BASE_URL=' .env | cut -d= -f2-)
  base="${base:-https://api.deepseek.com}"; base="${base%/}"
  code=$(curl -s -m 20 -o /dev/null -w '%{http_code}' "$base/chat/completions" \
    -H "Authorization: Bearer $key" -H 'Content-Type: application/json' \
    -d '{"model":"deepseek-flash","messages":[{"role":"user","content":"ping"}],"max_tokens":1}')
  echo "[densify] api probe http=$code" >> "$NIGHT_LOG"
  case "$code" in
    200|400|404|422) return 0 ;;
    *) echo "[densify] ABORT: provider probe http=$code (top up balance / check key/network); no seeds consumed tonight" >> "$NIGHT_LOG"; return 1 ;;
  esac
}

STATUS_ONLY=0
[ "${1:-}" = "--status" ] && STATUS_ONLY=1

{
  echo "==== $(date '+%F %T') night batch ${STATUS_ONLY:+(status-only)} ===="
  all_done=1
  for line in "${CAMPAIGNS[@]}"; do
    read -r name dir _ <<<"$line"
    echo "[densify] $name usable=$(usable "$dir")/30 est=CNY$(spend "$dir")"
    [ "$(usable "$dir")" -lt 30 ] && all_done=0
  done
} >> "$NIGHT_LOG"

if [ "${all_done:-0}" = 1 ]; then
  echo "[densify] ALL FOUR CAMPAIGNS AT 30 USABLE SEEDS -- complete; removing crontab entry." >> "$NIGHT_LOG"
  crontab -l 2>/dev/null | grep -v 'densify_night\.sh' | crontab - 2>/dev/null
  cat "$NIGHT_LOG" | tail -8
  exit 0
fi
if [ "$STATUS_ONLY" = 1 ]; then
  echo "[densify] status-only mode; no campaigns started."
  tail -8 "$NIGHT_LOG"
  exit 0
fi

# Abort the whole night before any campaign burns seeds on a dead provider.
if ! probe_api; then
  tail -3 "$NIGHT_LOG"
  exit 1
fi

run_campaign() {  # $1..$9: name dir plant short prob state_root prefix seed_start seed_max max_spend
  local name=$1 dir=$2 plant=$3 short=$4 prob=$5 root=$6 prefix=$7 s0=$8 smax=$9 spend_cap=${10}
  if [ "$(usable "$dir")" -ge 30 ]; then
    echo "[densify] $name already >=30 usable; skip" >> "$NIGHT_LOG"; return 0
  fi
  # DeepSeek pricing (user-confirmed 2026-10): peak = Beijing Mon-Fri 09:00-12:00 &
  # 14:00-18:00, i.e. UTC 01:00-04:00 & 06:00-10:00 on weekdays (makeup workdays
  # like adjusted Saturdays cannot be detected; the per-campaign spend cap backstops).
  # Never START a campaign inside a peak window; running campaigns are not interrupted.
  local hhmm dow
  hhmm=$(now_hhmm); dow=$(date +%u)
  if [ "$dow" -le 5 ] && { [ "$hhmm" -ge 0100 ] && [ "$hhmm" -lt 0400 ] || [ "$hhmm" -ge 0600 ] && [ "$hhmm" -lt 1000 ]; }; then
    echo "[densify] peak window (utc $hhmm dow=$dow), not starting $name (resume in off-peak)" >> "$NIGHT_LOG"; return 0
  fi
  echo "[densify] starting $name at $(date '+%T')" >> "$NIGHT_LOG"
  uv run --no-sync python scripts/run_p4_grid.py \
    --plant "$plant" --short "$short" --prob_name "$prob" \
    --state_root "$root" --prefix "$prefix" \
    --target_usable 30 --seed_start "$s0" --seed_max "$smax" \
    --max_spend_cny "$spend_cap" --workers 3 >> "$NIGHT_LOG" 2>&1
  local rc=$?
  echo "[densify] $name finished at $(date '+%T') rc=$rc usable=$(usable "$dir")/30 est=CNY$(spend "$dir")" >> "$NIGHT_LOG"
  local att
  att=$(python3 -c "import json;print(len(json.load(open('$dir/state.json'))['cells']))")
  if [ "$(usable "$dir")" -lt 30 ] && [ "$att" -ge "$smax" ]; then
    echo "[densify] WARNING: $name seed pool exhausted (attempts=$att >= seed_max=$smax) below target — check failed_freezes for 402 storms or raise seed_max" >> "$NIGHT_LOG"
  fi
}

for line in "${CAMPAIGNS[@]}"; do
  read -r name dir plant short prob root prefix s0 smax cap <<<"$line"
  run_campaign "$name" "$dir" "$plant" "$short" "$prob" "$root" "$prefix" "$s0" "$smax" "$cap"
done

{
  echo "==== $(date '+%F %T') night batch end ===="
  for line in "${CAMPAIGNS[@]}"; do
    read -r name dir _ <<<"$line"
    echo "[densify] final $name usable=$(usable "$dir")/30 est=CNY$(spend "$dir")"
  done
  # Anomaly report for daytime review: cells that failed at the shell level.
  for line in "${CAMPAIGNS[@]}"; do
    read -r name dir _ <<<"$line"
    python3 - "$dir" "$name" <<'PYEOF' >> "$NIGHT_LOG" 2>&1
import json, sys
d, name = sys.argv[1], sys.argv[2]
st = json.load(open(f"{d}/state.json"))
bad = {k: v for k, v in st["cells"].items()
       if any(isinstance(vv, str) and vv.startswith("fail") for vv in v.values())}
print(f"[densify] {name}: fail-marked cells: {bad if bad else 'none'}")
PYEOF
  done
} >> "$NIGHT_LOG"

tail -12 "$NIGHT_LOG"
