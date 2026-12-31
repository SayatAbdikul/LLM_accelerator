#!/bin/bash
# Section 4 side diagnostic: run one block through the unmodified driver and keep both logits sets
# (section4/driver/logits_capture.py).  Uses a work folder of its own; the main results are not touched.
# usage: 04m_logits_capture.sh <tiny|gpt2> <batch> <variant> <block> <positions, comma separated> <name>
set -euo pipefail
source "$(dirname "$0")/04_env.sh"
model=$1; batch=$2; v=$3; blk=$4; positions=$5; name=$6
if [ "$model" = gpt2 ]; then
    MAIN="$S4/gpt2"; extra=(); streams=("$PKG/section4/streams.json")
    case "$v" in array) r="$RUN1G_OFF" ;; vector) r="$RUN1G_ON" ;; *) r="$RUN1G_PILOT" ;; esac
else
    MAIN="$S4/tiny"; extra=(--no-relocate --max-cycles 6000000 --min-free-gib 2); streams=()
    case "$v" in array) r="$RUN16_OFF" ;; vector) r="$RUN16_ON" ;; *) r="$RUN16_PILOT" ;; esac
fi
W="$S4/capture_$name"; test ! -e "$W"; mkdir -p "$W"
for d in plan model ref_b1 ref_b16; do if [ -e "$MAIN/$d" ]; then ln -s "$MAIN/$d" "$W/$d"; fi; done
if [ "$model" = gpt2 ]; then ln -s "$MAIN/tmp" "$W/tmp"; fi      # run files where the queue runner measures them
OUT="$PKG/section4/logits_capture/$name"; mkdir -p "$(dirname "$OUT")"; test ! -e "$OUT"
if [ "$(tree_of "$v")" = pilot ]; then root="$PILOT_SRC"; else root="$STOCK_SRC"; fi
( cd "$STOCK_SRC" && PYTHONPATH="$root/software:$STOCK_SRC/experiments/attention" \
    "$PYTHON" -B "$PKG/section4/driver/logits_capture.py" capture "$OUT" -- run --work "$W" --model "$model" \
    --batch "$batch" --variant "$v" --block "$blk" --runner "$r" "${extra[@]}" --stock-src "$STOCK_SRC" \
    --pilot-src "$PILOT_SRC" --fixtures "$FIX" --streams "$PKG/section4/streams.json" )
"$PYTHON" -B "$PKG/section4/driver/logits_capture.py" analyse "$OUT" "$positions" "$batch" "${streams[@]}"
