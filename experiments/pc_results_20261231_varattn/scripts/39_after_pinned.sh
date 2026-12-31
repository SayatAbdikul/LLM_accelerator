#!/bin/bash
# Starts the experiment chain once the pinned software chain (process id in $1) has ended.
cd "$(dirname "$0")/.."
while kill -0 "$1" 2>/dev/null; do sleep 10; done
exec bash scripts/40_chain.sh
