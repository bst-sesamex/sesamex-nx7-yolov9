[English](./README_en.md) | 简体中文

# sesamex-nx7-yolov9

YOLOv9 目标检测、实例分割在 BST **NX-7100-D032-L** 上的部署包，共 7 个 BSTNNX FP16 编译包。

- **任务**：目标检测（det） / 实例分割（seg）
- **上游**：Ultralytics YOLOv9（AGPL-3.0）
- **工具链**：`bst_ai_tools:2.2.0-a2000l`（bst_run 2.2.0，目标 `A2000L`）
- **板端 runtime**：libbsnnrt v1.5.7（BSNN 0.13 API），OpenCV 4.6，Ubuntu 24.04 aarch64

## 1. 模型与参数

输入均为 640×640 RGB（letterbox），精度 FP16，batch 1。

| 任务 | 输出 | 后处理 | 类别数 |
|---|---|---|---|
| 目标检测 | `[1,84,8400]` —— 4 box(cx,cy,w,h) + 80 类分数（raw head，NMS 在 CPU） | CPU：置信度筛选 + 逐类 NMS + letterbox 反变换 | 80（COCO） |
| 实例分割 | `output0 [1,116,8400]`（4 box + 80 类分数 + 32 mask 系数）+ `output1 [1,32,160,160]`（proto） | CPU：置信度筛选 + NMS + mask 系数×proto 生成实例 mask + letterbox 反变换 | 80（COCO） |

## 2. 支持的模型与板端 FPS

NX-7100-D032-L 板端 `bsnn-sampbench` 纯推理，batch 1。

| 模型 | 任务 | FPS |
|---|---|---:|
| `yolov9t` | 目标检测 | 773.40 |
| `yolov9s` | 目标检测 | 589.62 |
| `yolov9m` | 目标检测 | 326.80 |
| `yolov9c` | 目标检测 | 271.30 |
| `yolov9e` | 目标检测 | 90.43 |
| `yolov9c-seg` | 实例分割 | 195.12 |
| `yolov9e-seg` | 实例分割 | 79.18 |

## 3. 目录结构

```text
├── README.md / README_cn.md / README_en.md
├── manifest.yaml                模型索引与逐文件 SHA256
├── conversion/                  pt→onnx 导出、编译脚本、上游资产
├── model/a2000l/<variant>/      编译产物包（每包 5 文件）
├── runtime/cpp/                 C++ 板端 demo（全任务）
├── runtime/python/              Python 板端 demo（全任务）
├── evaluator/                   精度验证脚本
├── test_data/                   测试图与板端参考输出
├── benchmarks/a2000l/           sampbench 测速记录
└── tools/                       校验 / 上板 / benchmark 脚本
```

## 4. 模型转换（pt → onnx，x86 主机）

```bash
cd conversion
pip3 install ultralytics==8.3.241 onnx onnxsim
python3 export_onnx_yolo.py --task det seg --pt-dir assets/pt --out-dir assets/onnx
```

## 5. 模型编译（onnx → BSTNNX FP16，x86 主机 docker）

```bash
cd conversion
bash compile.sh                      # assets/onnx 下全部模型
bash compile.sh yolov9t              # 单个模型
# 把 output/a2000l/<variant> 拷入 model/a2000l/ 后校验
python3 ../tools/verify_models.py
```

## 6. 板端测试

```bash
# 主机侧推包
bash tools/deploy_to_board.sh <board-ip> <root-password> a2000l
# 板上编译 C++ demo
cd runtime/cpp && bash build.sh
# 按任务选模型与测试图（任务由输出 shape 自动识别）
./build/yolov9_demo -i ../../test_data/bus.jpg -m ../../model/a2000l/yolov9t -o ./output/det.jpg
./build/yolov9_demo -i ../../test_data/bus.jpg -m ../../model/a2000l/yolov9c-seg -o ./output/seg.jpg
# run_demo.sh 参数：芯片、模型名、图片
bash run_demo.sh a2000l yolov9c-seg ../../test_data/bus.jpg
```

Python:

```bash
cd runtime/python
python3 pybsnn_demo.py -i ../../test_data/bus.jpg -m ../../model/a2000l/yolov9t
python3 pybsnn_demo.py -i ../../test_data/bus.jpg -m ../../model/a2000l/yolov9c-seg
```

纯推理 FPS：

```bash
bash tools/benchmark_all.sh a2000l 100
```

## 7. 可视化示例

| 模型 | 板端输出 |
|---|---|
| `yolov9t` | [yolov9t_cpp_a2000l.jpg](./test_data/yolov9t_cpp_a2000l.jpg) / [yolov9t_py_a2000l.jpg](./test_data/yolov9t_py_a2000l.jpg) |
| `yolov9c-seg` | [yolov9c-seg_cpp_a2000l.jpg](./test_data/yolov9c-seg_cpp_a2000l.jpg) / [yolov9c-seg_py_a2000l.jpg](./test_data/yolov9c-seg_py_a2000l.jpg) |

## 8. 验证标准

板端编译包（pybsnn 后端）与上游 ONNX（onnxruntime FP32）逐张量对比，余弦相似度 ≥ 0.99 判 PASS。复现命令见 [evaluator/README.md](./evaluator/README.md)。

### 目标检测

实测结果（NX-7100-D032-L 实板，`test_data/eval100` 100 张，2026-12-19，逐张量对比）：

| 模型 | 通过张量 | 最低余弦相似度 | 最大 MAE | 结果 |
|---|---|---|---|---|
| `yolov9t` | 1/1 | 0.999997 | 0.011347 | PASS |
| `yolov9s` | 1/1 | 0.999996 | 0.011414 | PASS |
| `yolov9m` | 1/1 | 0.999995 | 0.016019 | PASS |
| `yolov9c` | 1/1 | 0.999995 | 0.014191 | PASS |
| `yolov9e` | 1/1 | 0.999935 | 0.062524 | PASS |

### 实例分割

实测结果（NX-7100-D032-L 实板，`test_data/eval100` 100 张，2026-12-19，逐张量对比）：

| 模型 | 通过张量 | 最低余弦相似度 | 最大 MAE | 结果 |
|---|---|---|---|---|
| `yolov9c-seg` | 2/2 | 0.999941 | 0.003418 | PASS |
| `yolov9e-seg` | 2/2 | 0.990389 | 0.038855 | PASS |

## 9. 许可

- **代码/配置/文档**（runtime、conversion、evaluator、tools）：Apache-2.0，见 [LICENSE](./LICENSE)。
- **模型权重**（model/ 编译包及上游 .pt/.onnx）：Ultralytics YOLOv9 以 **AGPL-3.0** 发布，
  编译产物沿用该许可；商用需 Ultralytics 商业授权。
