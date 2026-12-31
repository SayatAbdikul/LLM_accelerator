#!/bin/bash
# Section 4: record which calibration-scale names each planned compile looks up and which fall back to a default.
# usage: 04e2_scale_lookups.sh "<batch> <variant>" ...
set -euo pipefail
source "$(dirname "$0")/04_env.sh"
W="$S4/gpt2"
for spec in "$@"; do
    set -- $spec
    echo "=== scale lookups b$1 $2 ==="
    s4 "$(tree_of "$2")" scale-lookups --work "$W" --model gpt2 --batch "$1" --variant "$2"
done
