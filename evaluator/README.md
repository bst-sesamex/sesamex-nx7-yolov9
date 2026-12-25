# evaluator/ — validation (MAE & cosine similarity)

Validation standard: **100 images picked at random from the test split of the
dataset the task corresponds to**. The compiled BSTNNX package (board,
`pybsnn` backend) is compared tensor-by-tensor against the upstream ONNX
(`onnx` backend, onnxruntime FP32) — per tensor:

| metric | formula | pass rule |
|---|---|---|
| MAE | `sum(\|x - y\|) / N` | recorded |
| cosine similarity | `dot(x, y) / (norm2(x) * norm2(y))` | `>= 0.99` = PASS |

The per-model result is the worst tensor; zero vectors have no defined
cosine and are not counted as PASS.

## Usage

```bash
# 1) board side: run the package over the 100 random test images, save outputs
python3 eval_yolov9_validate.py --backend pybsnn \
    --model ../model/a2000l/yolov9t --images ../test_data/eval100 \
    --limit 100 --save-out raw_board.npz

# 2) PC side: same images through the upstream ONNX reference
python3 eval_yolov9_validate.py --backend onnx \
    --model ../conversion/assets/yolov9t.onnx --images ../test_data/eval100 \
    --limit 100 --save-out raw_onnx.npz

# 3) score (MAE / cosine / max|diff| per tensor, PASS at cosine >= 0.99)
python3 eval_yolov9_validate.py --compare raw_onnx.npz raw_board.npz
```

The image pick is deterministic for a given directory + `--seed` (default 0);
run both backends with the same `--images` and `--seed` so the sets match.
