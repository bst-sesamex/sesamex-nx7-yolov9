#!/bin/bash
# 100-image validation for every package of this repository, one folder per
# variant so nothing is mixed:
#   eval_out/<variant>/raw_<variant>_pybsnn.npz   board outputs (pybsnn backend)
#   eval_out/<variant>/raw_<variant>_onnx.npz     ONNX reference (PC only)
#   eval_out/<variant>/board.log / onnx.log / compare.log
#
# On the board only the pybsnn backend runs; the ONNX reference + compare steps
# run automatically when onnxruntime is importable and the matching .onnx exists
# (i.e. on the PC). Otherwise copy the .npz files to the PC and run:
#   python3 eval_yolov9_validate.py --compare raw_<v>_onnx.npz raw_<v>_pybsnn.npz
#
# Usage:  bash eval_all_100.sh [chip] [limit]
#         eval_all_100.sh                 # a2000l, 100 images
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/.." && pwd)"
CHIP="${1:-a2000l}"
LIMIT="${2:-100}"
IMAGES="${IMAGES:-$REPO/test_data/eval100}"
OUT="${OUT:-$HERE/eval_out}"
ONNX_DIR="${ONNX_DIR:-$REPO/conversion/assets/onnx}"
PY="${PY:-python3}"

EVAL=""
for f in eval_*_validate.py; do
    if [ -f "$f" ]; then
        EVAL="$f"
        break
    fi
done
if [ -z "$EVAL" ]; then
    echo "[Error] eval_*_validate.py not found in $HERE" >&2
    exit 1
fi
if [ ! -d "$IMAGES" ]; then
    echo "[Error] image dir not found: $IMAGES" >&2
    exit 1
fi

cd "$HERE"

have_ort=0
if "$PY" -c "import onnxruntime" >/dev/null 2>&1; then
    have_ort=1
fi
echo "[Info] eval=$EVAL chip=$CHIP limit=$LIMIT"
echo "[Info] images=$IMAGES"
echo "[Info] out=$OUT  onnxruntime=$have_ort"

fails=0
for d in "$REPO/model/$CHIP"/*/; do
    v="$(basename "$d")"
    od="$OUT/$v"
    mkdir -p "$od"
    echo
    echo "============== $v =============="

    "$PY" "$EVAL" --backend pybsnn --model "$d" \
        --images "$IMAGES" --limit "$LIMIT" \
        --save-out "$od/raw_${v}_pybsnn.npz" 2>&1 | tee "$od/board.log" || fails=$((fails + 1))

    if [ "$have_ort" = "1" ] && [ -f "$ONNX_DIR/${v}.onnx" ]; then
        "$PY" "$EVAL" --backend onnx \
            --model "$ONNX_DIR/${v}.onnx" \
            --images "$IMAGES" --limit "$LIMIT" \
            --save-out "$od/raw_${v}_onnx.npz" 2>&1 | tee "$od/onnx.log" || fails=$((fails + 1))

        if ! "$PY" "$EVAL" --compare "$od/raw_${v}_onnx.npz" \
                "$od/raw_${v}_pybsnn.npz" 2>&1 | tee "$od/compare.log"; then
            echo "[Warn] $v: cosine < 0.99 on at least one tensor, see $od/compare.log" >&2
            fails=$((fails + 1))
        fi
    fi
done

echo
if [ "$have_ort" = "0" ]; then
    echo "[Info] raw board outputs: $OUT/<variant>/raw_<variant>_pybsnn.npz"
    echo "       score on the PC with:"
    echo "       python3 $EVAL --compare raw_<v>_onnx.npz raw_<v>_pybsnn.npz"
elif [ "$fails" = "0" ]; then
    echo "[Info] all variants PASS (cosine >= 0.99); logs in $OUT/<variant>/"
else
    echo "[Warn] $fails step(s) failed / below threshold; see $OUT/<variant>/"
    exit 1
fi
exit 0
