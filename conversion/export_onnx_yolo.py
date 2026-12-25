"""export_onnx_yolo.py — 将 YOLOv9 官方 .pt 权重导出为 ONNX（det/seg）

按 ultralytics 默认导出语义（含 decode，不做 NMS，NMS 在部署端 CPU 完成）；各任务输出布局见根目录 README。

用法:
    python3 export_onnx_yolo.py                    # 全部任务、全部规模
    python3 export_onnx_yolo.py --task seg --sizes c
    python3 export_onnx_yolo.py --pt-dir assets/pt --out-dir assets/onnx

环境: pip install ultralytics==8.3.241 onnx onnxsim
"""
import argparse
import os
import shutil
import sys

PREFIX = "yolov9"
SIZES = ['t', 's', 'm', 'c', 'e']

# task -> (weight name suffix, sizes)
TASKS = {
    "det": ("", ['t', 's', 'm', 'c', 'e']),
    "seg": ("-seg", ['c', 'e']),
}


def export_one(pt_path, out_path):
    from ultralytics import YOLO
    try:
        model = YOLO(pt_path)
        if model.task in ("detect", "segment", "pose"):
            # 官方导出语义（含 decode，不做 NMS），保证 ONNX 与 .pt 输出一致
            model.model.model[-1].with_postprocess = True
        exported = model.export(format="onnx", imgsz=640, opset=12, device="cpu")
        if os.path.abspath(exported) != os.path.abspath(out_path):
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            try:
                os.replace(exported, out_path)
            except OSError:  # cross-device
                shutil.copy2(exported, out_path)
                os.remove(exported)
        return True, out_path
    except Exception as e:  # noqa: BLE001
        return False, "%s: %s" % (type(e).__name__, e)


def main():
    ap = argparse.ArgumentParser(description="YOLOv9 pt -> onnx exporter")
    ap.add_argument("--pt-dir", default="assets/pt",
                    help="目录，内含各任务的 .pt（仓库自带 conversion/assets/pt）")
    ap.add_argument("--out-dir", default="assets/onnx", help="onnx 输出目录")
    ap.add_argument("--task", nargs="+", default=list(TASKS), choices=list(TASKS))
    ap.add_argument("--sizes", nargs="+", default=SIZES, choices=SIZES)
    args = ap.parse_args()

    pt_dir = os.path.abspath(args.pt_dir)
    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)

    ok_list, fail_list = [], []
    names = [PREFIX + size + TASKS[t][0] for t in args.task for size in TASKS[t][1] if size in args.sizes]
    for name in names:
        pt_path = os.path.join(pt_dir, name + ".pt")
        out_path = os.path.join(out_dir, name + ".onnx")
        if not os.path.exists(pt_path):
            print("[SKIP] %s: pt not found (%s)" % (name, pt_path))
            continue
        if os.path.exists(out_path):
            print("[SKIP] %s: onnx already exists (%s)" % (name, out_path))
            ok_list.append(name)
            continue
        print("[EXPORT] %s ..." % name, flush=True)
        ok, msg = export_one(pt_path, out_path)
        print("  -> %s: %s" % ("OK" if ok else "FAIL", msg), flush=True)
        (ok_list if ok else fail_list).append(name)

    print("\n========== summary ==========")
    print("ok  : %d" % len(ok_list))
    print("fail: %d %s" % (len(fail_list), fail_list))
    sys.exit(1 if fail_list else 0)


if __name__ == "__main__":
    main()
