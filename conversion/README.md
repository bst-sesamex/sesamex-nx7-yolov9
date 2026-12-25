# conversion/ — pt -> onnx -> BSTNNX FP16 (NX-7100-D032-L)

## Pipeline

```
.pt --export_onnx_yolo.py--> .onnx --compile.sh (docker bst_run)--> model/a2000l/<variant>/
```

| file | purpose |
|---|---|
| `export_onnx_yolo.py` | ultralytics export, opset 12, 640x640, raw heads (decode included, no NMS) |
| `assets/pt/`, `assets/onnx/` | upstream checkpoints and exported ONNX (committed, self-contained) |
| `assets/MANIFEST.txt` | size + SHA256 of every asset (verify: `tools/verify_assets.py`) |
| `compile.sh [variant] [onnx_dir]` | batch compile via `docker run bst_ai_tools:2.2.0-a2000l ... bst_run` |

## Usage

```bash
# 1. verify the in-repo assets (pt/onnx are committed under assets/)
bash ../tools/download_assets.sh

# 2. compile (host, needs docker + the bst_ai_tools:2.2.0-a2000l image)
bash compile.sh                      # all variants of all tasks
bash compile.sh yolov9t  # one variant

# 3. verify output packages against ../manifest.yaml
python3 ../tools/verify_models.py --repo ..   # (copy output into ../model/a2000l first)
```

## Notes

- Default compile runs the full pipeline (`reference + simulation + compare`); add
  `SKIP_SIM=1` to pass `-sr -ss` (compile/package only).
- All variants compile at 640x640, consistent with the rest of the series.
- Raw heads: output layouts per task are in the root README.
- No calibration is needed for `f16` compilation.
