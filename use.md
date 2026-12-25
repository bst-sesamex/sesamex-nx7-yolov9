简体中文 | [English](./use_en.md)

# use — 目录说明

1. model/<br />
   * NX-7100-D032-L BSTNNX FP16 编译产物，目标检测、实例分割共 7 个包<br />

2. runtime/<br />
   * 板端部署工程：`cpp/`（CMake C++ demo，全任务）、`python/`（ctypes 直调 libbsnnrt 的 Python demo，全任务）<br />

3. conversion/<br />
   * 模型编译部分：pt→onnx 导出脚本、批量编译脚本、上游资产与 SHA256 清单<br />

4. evaluator/<br />
   * 精度评测脚本（pybsnn / onnx 双后端，MAE + 余弦相似度）<br />

5. test_data/<br />
   * 板端测试图：功能图（bus.jpg）+ letterbox 边界图 + `eval100/` 100 张 COCO 场景<br />

6. benchmarks/<br />
   * NX-7100-D032-L sampbench 测速记录<br />

7. tools/<br />
   * 校验 / 资产校验 / 上板部署 / benchmark 辅助脚本<br />
