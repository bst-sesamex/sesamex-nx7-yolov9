#!/bin/sh
# Run the C++ demo for every package of this repository, one output folder each:
#   output/<variant>/<variant>_inferresult.jpg
#
# Usage (on the board, after build.sh):
#   sh run_all_demo.sh                        # default image: ../../test_data/bus.jpg
#   sh run_all_demo.sh ../../test_data/zidane.jpg
#   sh run_all_demo.sh ../../test_data/zidane.jpg a2000l
set -e

HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE"

IMAGE="${1:-../../test_data/bus.jpg}"
CHIP="${2:-a2000l}"

APP=""
for f in ./build/*_demo; do
    if [ -x "$f" ]; then
        APP="$f"
        break
    fi
done
if [ -z "$APP" ]; then
    echo "[Error] no ./build/*_demo found, run build.sh first" >&2
    exit 1
fi
if [ ! -f "$IMAGE" ]; then
    echo "[Error] input image not found: $IMAGE" >&2
    exit 1
fi
if [ ! -d "../../model/$CHIP" ]; then
    echo "[Error] model root not found: ../../model/$CHIP" >&2
    exit 1
fi

echo "[Info] demo=$APP chip=$CHIP image=$IMAGE"
rc=0
for d in ../../model/$CHIP/*/; do
    v=$(basename "$d")
    outdir="./output/$v"
    mkdir -p "$outdir"
    echo "============== $v =============="
    "$APP" -i "$IMAGE" -m "$d" -o "$outdir/${v}_inferresult.jpg" || rc=1
done

echo
echo "[Info] results: $HERE/output/<variant>/<variant>_inferresult.jpg"
exit $rc
