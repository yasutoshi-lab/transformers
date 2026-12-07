#!/usr/bin/env bash
# Primula の学習 launcher。停止枠（primula_schedule.py）の中か、枠の開始まで margin 秒未満なら、枠が明けるまで待ってから
# torchrun を起動する。学習が停止枠の手前で PAUSED を置いて抜けたら、PAUSED の resume_after（枠明け）まで待って
# checkpoint から再開する。DONE で終了する。
# 異常終了（終了コード ≠ 0）と、停止枠の判定の失敗では再起動せずに止まる（原因を確かめてから手で再開する）。
# trainer の引数に --blackout 0 があれば停止枠を無視し、--blackout-margin S があれば launcher も同じ margin を使う。
# 環境変数 PRIMULA_MAX_RESTARTS（既定 0）を 1 以上にすると、異常終了のあと 5 分待って、その回数まで checkpoint から
# 再開する（夜間の一時的な失敗向け。同じ原因で落ち続ける場合に備えて回数を限る）。回数は「checkpoint が進まないまま
# 続けて落ちた回数」で、前の起動から新しい checkpoint が保存されていれば 0 に戻す（長い学習で通算の失敗が上限に
# 達して止まらないように）。
#
# Usage: run_primula.sh <out-dir> <nproc> -- <train_primula.py の引数（--out を除く）>
set -u
OUT=$1; NPROC=$2; shift 3
HERE=$(cd "$(dirname "$0")" && pwd)
PY=${PY:-$HERE/../../../../.venv/bin/python}
BLACKOUT=1; MARGIN=600
ARGS=("$@")
for ((i = 0; i < ${#ARGS[@]}; i++)); do
  case "${ARGS[$i]}" in
    --blackout) BLACKOUT=${ARGS[$((i + 1))]} ;;
    --blackout=*) BLACKOUT=${ARGS[$i]#*=} ;;
    --blackout-margin) MARGIN=${ARGS[$((i + 1))]} ;;
    --blackout-margin=*) MARGIN=${ARGS[$i]#*=} ;;
  esac
done
mkdir -p "$OUT"
MAX_RESTARTS=${PRIMULA_MAX_RESTARTS:-0}
RESTART_DELAY=${PRIMULA_RESTART_DELAY:-300}
RESTARTS=0
latest_step() {  # newest checkpoint step under OUT (rolling or milestone), 0 when there is none
  local d n best=0
  for d in "$OUT"/ckpt-* "$OUT"/milestones/ckpt-*; do
    [ -f "$d/state.pt" ] || continue
    n=${d##*ckpt-}
    case "$n" in ''|*[!0-9]*) continue ;; esac
    n=$((10#$n))
    [ "$n" -gt "$best" ] && best=$n
  done
  echo "$best"
}
while true; do
  if [ -f "$OUT/DONE" ]; then echo "[launcher] DONE"; exit 0; fi
  if [ "$BLACKOUT" != "0" ]; then
    if ! W=$("$PY" "$HERE/primula_schedule.py" wait --margin "$MARGIN" --paused "$OUT/PAUSED"); then
      echo "[launcher] $(date '+%F %T') schedule check failed, stopping"; exit 1
    fi
    case "$W" in ''|*[!0-9]*) echo "[launcher] bad wait value '$W', stopping"; exit 1 ;; esac
    if [ "$W" -gt 0 ]; then
      echo "[launcher] $(date '+%F %T') blackout: sleeping ${W}s"
      sleep "$W"
      continue
    fi
  fi
  rm -f "$OUT/PAUSED"
  START_STEP=$(latest_step)
  echo "[launcher] $(date '+%F %T') start (latest checkpoint step $START_STEP)"
  "$PY" -m torch.distributed.run --standalone --nproc_per_node "$NPROC" "$HERE/train_primula.py" --out "$OUT" "$@"
  RC=$?
  if [ $RC -ne 0 ]; then
    NOW_STEP=$(latest_step)
    if [ "$NOW_STEP" -gt "$START_STEP" ] && [ "$RESTARTS" -gt 0 ]; then
      echo "[launcher] $(date '+%F %T') checkpoint advanced $START_STEP -> $NOW_STEP since the last start: restart count reset"
      RESTARTS=0
    fi
    if [ "$RESTARTS" -lt "$MAX_RESTARTS" ]; then
      RESTARTS=$((RESTARTS + 1))
      echo "[launcher] $(date '+%F %T') trainer exited with $RC, restart $RESTARTS/$MAX_RESTARTS in ${RESTART_DELAY}s"
      sleep "$RESTART_DELAY"
      continue
    fi
    echo "[launcher] $(date '+%F %T') trainer exited with $RC, stopping"; exit $RC
  fi
  if [ -f "$OUT/DONE" ]; then echo "[launcher] DONE"; exit 0; fi
  if [ ! -f "$OUT/PAUSED" ]; then echo "[launcher] trainer stopped without PAUSED/DONE (max-steps?), stopping"; exit 0; fi
done
