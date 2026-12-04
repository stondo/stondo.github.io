#!/usr/bin/env bash
# run-suite.sh DIST CONFIG MODEL LABEL [quick]
# Starts one Basalt server on :8091 from DIST with ~/data/basalt/configs/CONFIG.json, runs the lane
# tests against it, stops it. Results: /tmp/qwen4-trial/results/LABEL.txt (+ /tmp/opencode/*-LABEL.json).
# "quick" runs only the speed tests (drafter A/B).
set -uo pipefail
DIST=$1 CFG=$2 MODEL=$3 LABEL=$4 MODE=${5:-full}
PORT=8091 T=$HOME/PARA/Projects/local-ai/tools/flashnext-lane-tests
OUT=/tmp/qwen4-trial/results; mkdir -p $OUT /tmp/opencode
LOG=$OUT/$LABEL.server.log R=$OUT/$LABEL.txt
export LANE_HOST=127.0.0.1 LANE_MODEL=$MODEL
: > "$R"
say() { echo "$@" | tee -a "$R"; }
vram() { nvidia-smi --query-gpu=memory.used --format=csv,noheader; }

t0=$SECONDS
LD_LIBRARY_PATH=$HOME/.local/share/basalt/cuda-lib setsid nohup "$DIST/bin/basalt" serve \
  --config "$HOME/data/basalt/configs/$CFG.json" </dev/null >"$LOG" 2>&1 &
for _ in $(seq 1 200); do
  [[ "$(curl -s --max-time 3 http://127.0.0.1:$PORT/health | jq -r '.loaded // empty' 2>/dev/null)" == true ]] && break
  sleep 3
done
say "== $LABEL ($CFG, $DIST) ready after $((SECONDS - t0)) s, VRAM $(vram)"
curl -s http://127.0.0.1:$PORT/health | tee -a "$R"; echo | tee -a "$R"
grep -E '^\[server\] (loaded|kv|slots|model)' "$LOG" | head -5 | tee -a "$R"

run() { say "---- $*"; timeout 3600 "$@" 2>&1 | tee -a "$R"; }
run python3 -I $T/fixturebench.py $PORT $LABEL
run python3 -I $T/decodebench.py $PORT $LABEL 100000 5
if [[ $MODE == full ]]; then
  run python3 -I $T/quiz.py $PORT $LABEL
  run python3 -I $T/hardquiz.py $PORT $LABEL
  run python3 -I $T/tests.py toolcall $PORT
  run python3 -I $T/agentloop.py $PORT
  run python3 -I $T/vision.py $PORT
  run python3 -I $T/needle.py $PORT 250000 0.5
  run python3 -I $T/gsm8k.py $PORT $LABEL 200 1
fi
say "VRAM at end $(vram)"
grep -c -E 'error|Error|panic' "$LOG" | xargs -I{} echo "server log error lines: {}" | tee -a "$R"

pkill -TERM -f "$DIST/bin/basalt serve --config $HOME/data/basalt/configs/$CFG.json"
for _ in $(seq 1 40); do pgrep -f "basalt serve --config $HOME/data/basalt/configs/$CFG.json" >/dev/null || break; sleep 2; done
pkill -TERM -f "serve.server --engine-bin $DIST" 2>/dev/null
sleep 3; say "stopped, VRAM $(vram)"
