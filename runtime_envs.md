简体中文 | [English](./runtime_envs_en.md)

# runtime_envs — 实测环境记录

## 板端 runtime

```
libbsnnrt: v1.5.7 (2026-12-1)   — BSNN runtime 0.13 API
chip: BST NX-7100-D032-L EVB S 32G, aarch64
OS:   Ubuntu 24.04.5 LTS
compiler: g++ 13.3.0, cmake 3.28.3
OpenCV: 4.6.0
benchmark tool: /userdata/bsnn/app/bsnn-sampbench
```

## 主机编译工具链（模型编译）

```
docker image: bst_ai_tools:2.2.0-a2000l   (bst_run 2.2.0, compile-only -sr -ss)
precision:    f16
```

## 导出环境（pt→onnx）

```
ultralytics 8.4.244, onnx, onnxsim（x86 主机）
```
