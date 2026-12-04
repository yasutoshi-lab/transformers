#!/usr/bin/env bash
# Primula の学習 launcher。停止枠（primula_schedule.py）の中なら明けるまで待ってから torchrun を起動し、
# 学習が停止枠の手前で PAUSED を置いて抜けたら、次の枠明けに checkpoint から再開する。DONE で終了する。
# 異常終了（終了コード ≠ 0）では再起動せずに止まる（原因を確かめてから手で再開する）。
#
# Usage: run_primula.sh <out-dir> <nproc> -- <train_primula.py の引数（--out を除く）>
set -u
OUT=$1; NPROC=$2; shift 3
HERE=$(cd "$(dirname "$0")" && pwd)
PY=${PY:-$HERE/../../../../.venv/bin/python}
mkdir -p "$OUT"
while true; do
  if [ -f "$OUT/DONE" ]; then echo "[launcher] DONE"; exit 0; fi
  W=$("$PY" "$HERE/primula_schedule.py" wait)
  if [ "$W" -gt 0 ]; then
    echo "[launcher] $(date '+%F %T') blackout: sleeping ${W}s"
    sleep "$W"
    continue
  fi
  rm -f "$OUT/PAUSED"
  echo "[launcher] $(date '+%F %T') start"
  "$PY" -m torch.distributed.run --standalone --nproc_per_node "$NPROC" "$HERE/train_primula.py" --out "$OUT" "$@"
  RC=$?
  if [ $RC -ne 0 ]; then echo "[launcher] $(date '+%F %T') trainer exited with $RC, stopping"; exit $RC; fi
  if [ -f "$OUT/DONE" ]; then echo "[launcher] DONE"; exit 0; fi
  if [ ! -f "$OUT/PAUSED" ]; then echo "[launcher] trainer stopped without PAUSED/DONE (max-steps?), stopping"; exit 0; fi
done
