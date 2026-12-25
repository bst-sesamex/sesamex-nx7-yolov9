#!/usr/bin/env bash
# The YOLOV9 conversion assets (upstream .pt checkpoints and exported .onnx)
# ARE stored in this repository under conversion/assets/pt and
# conversion/assets/onnx — no download is needed. This script only verifies
# them against conversion/assets/MANIFEST.txt (size + SHA256).
#
# To re-verify:  bash tools/download_assets.sh
#                python3 tools/verify_assets.py     (same check, python)
#
# To regenerate the ONNX from the .pt instead:
#   pip3 install "ultralytics>=8.3" onnx onnxsim onnxruntime
#   python3 conversion/export_onnx_yolo.py --pt-dir conversion/assets/pt \
#       --out-dir conversion/assets/onnx
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ASSETS="$HERE/../conversion/assets"
missing=0
n=0
while read -r name size sha; do
    case "$name" in pt/*|onnx/*) ;; *) continue ;; esac
    f="$ASSETS/$name"
    n=$((n + 1))
    if [ ! -f "$f" ]; then
        echo "[missing] $name  ($((size / 1048576)) MB)"
        missing=$((missing + 1))
    elif [ "$(sha256sum "$f" | cut -d' ' -f1)" != "$sha" ]; then
        echo "[BAD SHA] $name"
        missing=$((missing + 1))
    fi
done < <(grep -E '^(pt|onnx)/' "$ASSETS/MANIFEST.txt")
echo "checked $n assets, $missing problem(s)"
exit $missing
