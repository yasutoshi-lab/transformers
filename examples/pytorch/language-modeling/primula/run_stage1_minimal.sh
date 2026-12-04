#!/usr/bin/env bash
# Primula 段階1（最低限版・2026-12-04 Curator 決定）: RoPE の θ の比較のあと、独自要素の効果を測る 5 アームを回す。
#
# 1. θ の比較: アーム B を θ=1e7 / 1e6 で 0.5B トークンずつ（GPU 0 / 1 で並列）
#    ja・en の検証 NLL（R=2〜4 の平均）が低いほうを採る。差が 0.005 nats 未満なら既定の 1e7
# 2. 5 アーム（各 2B トークン・単一シード）: GPU 0 は C → F → H、GPU 1 は D → G
#    独自要素は採用が前提で、効果の有無を測る（Q1: C→D、Q2: D→F、Q3: H→G）
#
# どのジョブも run_primula.sh 経由なので、ws3 の停止枠（平日 8:30〜17:30、2027-01-15 まで）で止まり、枠明けに再開する。
#
# Usage: run_stage1_minimal.sh <work-dir>   （例: ~/primula-work/stage1）
set -u
WORK=$1
HERE=$(cd "$(dirname "$0")" && pwd)
PY=${PY:-$HERE/../../../../.venv/bin/python}
DATA=${DATA:-$HOME/primula-work/pack}
mkdir -p "$WORK/configs"

COMMON=(--data "$DATA" --global-batch 64 --warmup-steps 500 --full-backprop-steps 500 --save-every 500 --monitor-every 100)

mkcfg() {  # mkcfg <arm> <theta> <out>
  "$PY" - "$HERE/configs/proxy-300m-$1.json" "$2" "$3" <<'EOF'
import json, sys
c = json.load(open(sys.argv[1]))
c["rope_theta"] = float(sys.argv[2])
json.dump(c, open(sys.argv[3], "w"), indent=1)
EOF
}

run() {  # run <gpu> <name> <config> <args...>
  local gpu=$1 name=$2 cfg=$3
  shift 3
  echo "[stage1] $(date '+%F %T') start $name on GPU $gpu"
  CUDA_VISIBLE_DEVICES=$gpu PY=$PY "$HERE/run_primula.sh" "$WORK/runs/$name" 1 -- --model-config "$cfg" "${COMMON[@]}" "$@" \
    > "$WORK/logs/$name.log" 2>&1
  local rc=$?
  echo "[stage1] $(date '+%F %T') end $name rc=$rc"
  return $rc
}

mkdir -p "$WORK/logs" "$WORK/runs"

# ---- 1. theta ----
THETA_ARGS=(--total-steps 1907 --decay-steps 238 --eval-every 500)
if [ ! -f "$WORK/theta.json" ]; then
  mkcfg B 1e7 "$WORK/configs/B-theta1e7.json"
  mkcfg B 1e6 "$WORK/configs/B-theta1e6.json"
  run 0 B-theta1e7 "$WORK/configs/B-theta1e7.json" "${THETA_ARGS[@]}" &
  P0=$!
  run 1 B-theta1e6 "$WORK/configs/B-theta1e6.json" "${THETA_ARGS[@]}" &
  P1=$!
  wait $P0 || { echo "[stage1] theta 1e7 failed"; exit 1; }
  wait $P1 || { echo "[stage1] theta 1e6 failed"; exit 1; }
  "$PY" - "$WORK" <<'EOF'
import json, sys
work = sys.argv[1]
def final(name):
    ev = [json.loads(l)["eval"] for l in open(f"{work}/runs/{name}/train.jsonl") if '"eval"' in l]
    e = ev[-1]
    return sum(v for k, v in e.items() if k.split("/")[0] in ("ja", "en")) / sum(1 for k in e if k.split("/")[0] in ("ja", "en")), e
a, ea = final("B-theta1e7")
b, eb = final("B-theta1e6")
theta = 1e6 if (a - b) >= 0.005 else 1e7
out = {"theta": theta, "nll_1e7": a, "nll_1e6": b, "eval_1e7": ea, "eval_1e6": eb,
       "rule": "lower mean ja/en val NLL over R=2..4; keep 1e7 unless 1e6 is better by >= 0.005 nats"}
json.dump(out, open(f"{work}/theta.json", "w"), indent=1)
print(json.dumps({k: out[k] for k in ("theta", "nll_1e7", "nll_1e6")}))
EOF
fi
THETA=$("$PY" -c "import json;print(json.load(open('$WORK/theta.json'))['theta'])")
echo "[stage1] theta=$THETA"

# ---- 2. arms ----
ARM_ARGS=(--total-steps 7629 --decay-steps 954 --eval-every 1000)
for a in C D F G H; do mkcfg $a "$THETA" "$WORK/configs/$a.json"; done
( for a in C F H; do run 0 "$a" "$WORK/configs/$a.json" "${ARM_ARGS[@]}" || exit 1; done ) &
Q0=$!
( for a in D G; do run 1 "$a" "$WORK/configs/$a.json" "${ARM_ARGS[@]}" || exit 1; done ) &
Q1=$!
wait $Q0; R0=$?
wait $Q1; R1=$?
echo "[stage1] $(date '+%F %T') ALL_DONE rc0=$R0 rc1=$R1"
