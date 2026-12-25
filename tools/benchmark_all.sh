#!/bin/sh
# Run bsnn-sampbench over every package of this repository (run ON the board,
# from the repository root after deploy). Loop count is the second argument.
set -e
CHIP="${1:-a2000l}"
LOOPS="${2:-100}"
SB="${SB:-/userdata/bsnn/app/bsnn-sampbench}"
for d in model/$CHIP/*/; do
    v=$(basename "$d")
    echo "== $v =="
    "$SB" -m "$d/metadata.bin" -l "$LOOPS" -p 4 2>&1 | grep -E "^IPS|^FPS"
done
