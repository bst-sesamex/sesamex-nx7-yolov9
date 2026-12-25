#!/usr/bin/env bash
# Compile YOLOv9 ONNX models to BSNN FP16 packages for NX-7100-D032-L with the
# BST AI toolchain docker image (bst_ai_tools:2.2.0-a2000l).
#
# Usage:
#   bash compile.sh                      # all variants in ONNX_DIR
#   bash compile.sh yolov9t  # one variant
#   bash compile.sh "" /path/to/onnxdir  # all variants from another onnx dir
#   SKIP_SIM=1 bash compile.sh           # package only (-sr -ss, no bit-match)
#
# ONNX inputs come from ./assets/onnx (in-repo) or any directory passed as
# ONNX_DIR. Packages land in ./output/a2000l/<variant>/;
# verify them against ../manifest.yaml (python3 ../tools/verify_models.py).
set -euo pipefail

ONLY=${1:-}
ONNX_DIR=${2:-$PWD/assets/onnx}
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE=${WORKSPACE:-/tmp/y9_compile}
IMAGE=bst_ai_tools:2.2.0-a2000l
CHIP=A2000L
EXTRA=""
if [ "${SKIP_SIM:-0}" = "1" ]; then EXTRA="-sr -ss"; fi

MODELS=""
for f in "$ONNX_DIR"/*.onnx; do
    [ -e "$f" ] && MODELS="$MODELS $(basename "$f" .onnx)"
done
MODELS=$(printf '%s\n' $MODELS | sort -u)
[ -n "$ONLY" ] && MODELS="$ONLY"
[ -n "$MODELS" ] || { echo "[Error] no *onnx under $ONNX_DIR" >&2; exit 1; }

mkdir -p "$WORKSPACE"
cp "$ONNX_DIR"/*.onnx "$WORKSPACE"/ 2>/dev/null || true

mkdir -p "$WORKSPACE/result_${CHIP}"
fail=0
for m in $MODELS; do
    log="$WORKSPACE/log_${CHIP}_${m}.txt"
    echo "[compile] $CHIP $m"
    if sudo docker run --rm --network host \
            -v "$WORKSPACE:/workspace" \
            -v "$WORKSPACE/result_${CHIP}:/workspace/ai_toolchain_result" \
            "$IMAGE" bash -c "cd /workspace && bst_run -m=${m}.onnx -it=f16 -t=${CHIP} --no-color $EXTRA" \
            > "$log" 2>&1; then
        echo "  -> PASS ($log)"
    else
        echo "  -> FAIL (see $log)"
        grep -E "FAILED|Failed stage|ERROR" "$log" | head -5 || true
        fail=$((fail+1))
    fi
done
echo "[done] failures: $fail"

dst="$HERE/output/$CHIP"
mkdir -p "$dst"
for m in $MODELS; do
    [ -d "$WORKSPACE/result_${CHIP}/$m" ] && rm -rf "$dst/$m" && cp -r "$WORKSPACE/result_${CHIP}/$m" "$dst/$m"
done
echo "[done] packages in $dst/"
