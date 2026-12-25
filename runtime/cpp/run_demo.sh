#!/bin/sh
# Run the C++ demo on the repository test image with the n-variant package.
# Executed from runtime/cpp on the board after build.sh. The chip defaults to
# a2000l (the only chip in this repository); other packages in model/a2000l/
# are selected with: run_demo.sh <chip> <variant> [image].
set -e
CHIP="${1:-a2000l}"
APP="./build/yolov9_demo"
MODEL_ROOT="../../model/$CHIP"
VARIANT="${2:-yolov9t}"
IMAGE="${3:-../../test_data/bus.jpg}"
echo "[Info] Chip: $CHIP  model root: $MODEL_ROOT"
mkdir -p ./output
echo "============== Running $VARIANT =============="
"$APP" -i "$IMAGE" -m "$MODEL_ROOT/$VARIANT" -o "./output/${VARIANT}_inferresult.jpg"
echo "[Info] output in ./output/"
