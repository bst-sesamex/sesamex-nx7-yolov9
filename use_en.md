简体中文 | [English](./use.md)

# use — Directory guide

1. `model/`
   - NX-7100-D032-L BSTNNX FP16 compiled packages

2. `runtime/`
   - On-board deployment: `cpp/` (CMake C++ demo, all tasks), `python/` (Python demo calling libbsnnrt via ctypes, all tasks)

3. `conversion/`
   - Model compilation: pt-to-onnx export script, batch compile script, upstream assets and SHA256 manifest

4. `evaluator/`
   - Accuracy validation (pybsnn / onnx dual backend, MAE + cosine similarity)

5. `test_data/`
   - Board test images: functional images + letterbox edge cases + `eval100/` (100 COCO scenes)

6. `benchmarks/`
   - NX-7100-D032-L sampbench measurement record

7. `tools/`
   - Package / asset integrity check, board deploy, benchmark helper scripts
