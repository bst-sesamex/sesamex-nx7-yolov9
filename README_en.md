[简体中文](./README_cn.md) | English

# sesamex-nx7-yolov9

YOLOv9 object detection, instance segmentation on BST **NX-7100-D032-L**: 7 BSTNNX FP16 packages.

- **Tasks**: object detection (det), instance segmentation (seg)
- **Upstream**: Ultralytics YOLOv9 (AGPL-3.0)
- **Toolchain**: `bst_ai_tools:2.2.0-a2000l` (bst_run 2.2.0, target `A2000L`)
- **Board runtime**: libbsnnrt v1.5.7 (BSNN 0.13 API), OpenCV 4.6, Ubuntu 24.04 aarch64

## 1. Models and parameters

All models take 640x640 RGB (letterbox) input, FP16, batch 1.

| task | output | post-process | classes |
|---|---|---|---|
| object detection | `[1,84,8400]` — 4 box(cx,cy,w,h) + 80 class scores (raw head, NMS on CPU) | CPU: conf filter + per-class NMS + letterbox inverse | 80 (COCO) |
| instance segmentation | `output0 [1,116,8400]` (4 box + 80 class scores + 32 mask coefs) + `output1 [1,32,160,160]` (proto) | CPU: conf filter + NMS + mask coefs x proto + letterbox inverse | 80 (COCO) |

## 2. Supported models and board FPS

`bsnn-sampbench` pure inference on the NX-7100-D032-L board, batch 1.

| model | task | FPS |
|---|---|---:|
| `yolov9t` | object detection | 773.40 |
| `yolov9s` | object detection | 589.62 |
| `yolov9m` | object detection | 326.80 |
| `yolov9c` | object detection | 271.30 |
| `yolov9e` | object detection | 90.43 |
| `yolov9c-seg` | instance segmentation | 195.12 |
| `yolov9e-seg` | instance segmentation | 79.18 |

## 3. Layout

```text
├── README.md / README_cn.md / README_en.md
├── manifest.yaml                model index and per-file SHA256
├── conversion/                  pt->onnx export, compile script, upstream assets
├── model/a2000l/<variant>/      compiled packages (5 files each)
├── runtime/cpp/                 C++ board demo (all tasks)
├── runtime/python/              Python board demo (all tasks)
├── evaluator/                   accuracy validation
├── test_data/                   test images and board outputs
├── benchmarks/a2000l/           sampbench records
└── tools/                       verify / deploy / benchmark scripts
```

## 4. Model conversion (pt → onnx, x86 host)

```bash
cd conversion
pip3 install ultralytics==8.3.241 onnx onnxsim
python3 export_onnx_yolo.py --task det seg --pt-dir assets/pt --out-dir assets/onnx
```

## 5. Compilation (onnx → BSTNNX FP16, x86 host docker)

```bash
cd conversion
bash compile.sh                      # every model in assets/onnx
bash compile.sh yolov9t              # one model
# copy output/a2000l/<variant> into model/a2000l/, then verify
python3 ../tools/verify_models.py
```

## 6. Board test

```bash
# push from the host
bash tools/deploy_to_board.sh <board-ip> <root-password> a2000l
# build the C++ demo on the board
cd runtime/cpp && bash build.sh
# pick a model and image per task (the task is detected from the output shapes)
./build/yolov9_demo -i ../../test_data/bus.jpg -m ../../model/a2000l/yolov9t -o ./output/det.jpg
./build/yolov9_demo -i ../../test_data/bus.jpg -m ../../model/a2000l/yolov9c-seg -o ./output/seg.jpg
# run_demo.sh arguments: chip, model, image
bash run_demo.sh a2000l yolov9c-seg ../../test_data/bus.jpg
```

Python:

```bash
cd runtime/python
python3 pybsnn_demo.py -i ../../test_data/bus.jpg -m ../../model/a2000l/yolov9t
python3 pybsnn_demo.py -i ../../test_data/bus.jpg -m ../../model/a2000l/yolov9c-seg
```

Pure-inference FPS:

```bash
bash tools/benchmark_all.sh a2000l 100
```

## 7. Visual examples

| model | board output |
|---|---|
| `yolov9t` | [yolov9t_cpp_a2000l.jpg](./test_data/yolov9t_cpp_a2000l.jpg) / [yolov9t_py_a2000l.jpg](./test_data/yolov9t_py_a2000l.jpg) |
| `yolov9c-seg` | [yolov9c-seg_cpp_a2000l.jpg](./test_data/yolov9c-seg_cpp_a2000l.jpg) / [yolov9c-seg_py_a2000l.jpg](./test_data/yolov9c-seg_py_a2000l.jpg) |

## 8. Validation

Each compiled package (pybsnn backend) is compared tensor by tensor with the upstream ONNX (onnxruntime FP32). PASS at cosine >= 0.99. Commands: [evaluator/README.md](./evaluator/README.md).

### object detection

Measured results (NX-7100-D032-L board, 100 images from `test_data/eval100`, 2026-12-19, tensor by tensor):

| model | tensors passed | min cosine | max MAE | result |
|---|---|---|---|---|
| `yolov9t` | 1/1 | 0.999997 | 0.011347 | PASS |
| `yolov9s` | 1/1 | 0.999996 | 0.011414 | PASS |
| `yolov9m` | 1/1 | 0.999995 | 0.016019 | PASS |
| `yolov9c` | 1/1 | 0.999995 | 0.014191 | PASS |
| `yolov9e` | 1/1 | 0.999935 | 0.062524 | PASS |

### instance segmentation

Measured results (NX-7100-D032-L board, 100 images from `test_data/eval100`, 2026-12-19, tensor by tensor):

| model | tensors passed | min cosine | max MAE | result |
|---|---|---|---|---|
| `yolov9c-seg` | 2/2 | 0.999941 | 0.003418 | PASS |
| `yolov9e-seg` | 2/2 | 0.990389 | 0.038855 | PASS |

## 9. License

- Code / configs / docs: Apache-2.0, see [LICENSE](./LICENSE).
- Model weights (model/ packages and upstream .pt/.onnx): Ultralytics YOLOv9 is AGPL-3.0;
  the compiled packages inherit it. Commercial use requires an Ultralytics license.
