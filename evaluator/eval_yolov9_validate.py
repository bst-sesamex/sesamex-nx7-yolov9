#!/usr/bin/env python3
# Copyright (c) 2026 Black Sesame Technologies. All rights reserved.
# Licensed under the Apache License, Version 2.0.
"""Validation for YOLOV9 BSTNNX packages: MAE and cosine similarity.

Validation standard (Model Zoo A2000): 100 images picked at random from the
test split of the dataset the task corresponds to. The compiled package
(board / libbsnnrt backend) is compared tensor-by-tensor against the upstream
ONNX (onnxruntime FP32 reference); per tensor we report

    MAE    = sum(|x - y|) / N           (N = element count)
    cosine = dot(x, y) / (norm2(x) * norm2(y))

A tensor PASSES when cosine >= 0.99. The reported per-model result is the
worst tensor of that model. Zero vectors have no defined cosine and are not
counted as PASS.

Backends:
  pybsnn   — compiled package on board (or host with libbsnnrt), default
  onnx     — float ONNX reference on PC (onnxruntime), used as `--ref`

Usage:
    # board: run the package over 100 test images and save raw outputs
    python3 eval_yolov9_validate.py --backend pybsnn \
        --model ../model/a2000l/yolov9t --images ../test_data/eval100 \
        --limit 100 --save-out raw_yolov9t.npz

    # PC: score against the ONNX reference
    python3 eval_yolov9_validate.py --backend onnx \
        --model conversion/assets/yolov9t.onnx --images ../test_data/eval100 \
        --limit 100 --save-out raw_yolov9t_onnx.npz

    python3 eval_yolov9_validate.py --compare raw_yolov9t.npz raw_yolov9t_onnx.npz
"""
import argparse
import os
import random
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "runtime", "python"))

EXTS = (".jpg", ".jpeg", ".png", ".bmp")
INPUT_SIZE = 640
COSINE_PASS = 0.99


def preprocess(img_bgr):
    """Letterbox to 640x640 RGB /255, FP16 NCHW bytes (as the demos do)."""
    ih, iw = img_bgr.shape[:2]
    r = min(INPUT_SIZE / ih, INPUT_SIZE / iw)
    nh, nw = int(round(ih * r)), int(round(iw * r))
    resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((INPUT_SIZE, INPUT_SIZE, 3), 114, dtype=np.uint8)
    top, left = (INPUT_SIZE - nh) // 2, (INPUT_SIZE - nw) // 2
    canvas[top:top + nh, left:left + nw] = resized
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    nchw = rgb.transpose(2, 0, 1)[None].astype(np.float16)
    return nchw


def pick_images(image_dir, limit=100, seed=0):
    """Random 100 (or `limit`) images from the dataset test split."""
    files = sorted(p for p in image_dir.rglob("*") if p.suffix.lower() in EXTS)
    if not files:
        raise FileNotFoundError(f"no images under {image_dir}")
    rng = random.Random(seed)
    if len(files) > limit:
        files = rng.sample(files, limit)
        files.sort()
    return files


def collect_pybsnn(model_path, images):
    from bsnn_runtime import BSNNModel, BSNN_TENSOR_FP16
    model = BSNNModel(model_path)
    try:
        dt = {a.dtype for a in model.out_attrs}
        outs_all, meta = [], []
        for i, p in enumerate(images):
            img = cv2.imread(str(p))
            if img is None:
                continue
            outs = model.inference([preprocess(img).tobytes()])
            arrs = []
            for j, o in enumerate(outs):
                a = model.out_attrs[j]
                ndt = np.float16 if a.dtype == BSNN_TENSOR_FP16 else np.float32
                arrs.append(np.frombuffer(o, dtype=ndt).astype(np.float32))
            outs_all.append(arrs)
            meta.append([list(a.dims) for a in model.out_attrs])
            if (i + 1) % 20 == 0:
                print(f"  [{i + 1}/{len(images)}]")
        return outs_all, meta
    finally:
        model.close()


def collect_onnx(onnx_path, images):
    import onnxruntime as ort
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    outs_all, meta = [], []
    for i, p in enumerate(images):
        img = cv2.imread(str(p))
        if img is None:
            continue
        outs = sess.run(None, {sess.get_inputs()[0].name: preprocess(img).astype(np.float32)})
        outs_all.append([np.asarray(o, dtype=np.float32).reshape(-1) for o in outs])
        meta.append([list(o.shape) for o in outs])
        if (i + 1) % 20 == 0:
            print(f"  [{i + 1}/{len(images)}]")
    return outs_all, meta


def mae_cos(x, y):
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    n = min(x.size, y.size)
    x, y = x[:n], y[:n]
    mae = float(np.abs(x - y).sum() / max(n, 1))
    nx, ny = float(np.linalg.norm(x)), float(np.linalg.norm(y))
    cos = float(np.dot(x, y) / (nx * ny)) if nx > 0 and ny > 0 else None
    amax = float(np.abs(x - y).max()) if n else 0.0
    return mae, cos, amax


def compare(refpack, boardpack, cos_thr=COSINE_PASS):
    """ref: list-per-image of tensors; returns worst-tensor summary."""
    refs, ref_meta = refpack
    boards, board_meta = boardpack
    n_img = min(len(refs), len(boards))
    per_tensor = {}   # tensor idx -> list of (mae, cos, amax)
    for k in range(n_img):
        for t, (x, y) in enumerate(zip(refs[k], boards[k])):
            per_tensor.setdefault(t, []).append(mae_cos(x, y))
    print(f"\nimages compared: {n_img}")
    print(f"{'tensor':>6} {'N':>6} {'min cosine':>12} {'max MAE':>10} "
          f"{'max |diff|':>12} {'result':>8}")
    worst = dict(cos=1.0, mae=0.0, amax=0.0, idx=-1, ok=True)
    all_ok = True
    for t in sorted(per_tensor):
        rows = per_tensor[t]
        coss = [c for _, c, _ in rows if c is not None]
        maes = [m for m, _, _ in rows]
        amaxs = [a for _, _, a in rows]
        mn_cos = min(coss) if coss else None
        mx_mae = max(maes)
        mx_amax = max(amaxs)
        ok = (mn_cos is not None and mn_cos >= cos_thr)
        all_ok &= ok
        if mn_cos is not None and mn_cos < worst["cos"]:
            worst.update(cos=mn_cos, mae=mx_mae, amax=mx_amax, idx=t, ok=ok)
        if mx_mae > worst["mae"]:
            worst["mae"] = mx_mae
        print(f"{t:>6} {len(rows):>6} "
              f"{('%.9f' % mn_cos) if mn_cos is not None else 'n/a':>12} "
              f"{mx_mae:>10.6f} {mx_amax:>12.6f} {'PASS' if ok else 'FAIL':>8}")
    print(f"\nmodel result: {'PASS' if all_ok else 'FAIL'}  "
          f"(worst tensor #{worst['idx']}: cosine {worst['cos']:.9f}, "
          f"MAE {worst['mae']:.6f}, max|diff| {worst['amax']:.6f})")
    return all_ok


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=("pybsnn", "onnx"), default="pybsnn")
    ap.add_argument("--model",
                    help="compiled package dir (pybsnn) or .onnx file (onnx)")
    ap.add_argument("--images", help="dataset test-split image directory")
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0, help="random-pick seed")
    ap.add_argument("--save-out", help="save raw outputs to .npz for --compare")
    ap.add_argument("--compare", nargs=2, metavar=("REF.npz", "BOARD.npz"),
                    help="score two saved output sets against each other")
    args = ap.parse_args()

    if args.compare:
        def load(p):
            z = np.load(p, allow_pickle=True)
            return list(z["outs"]), list(z["meta"])
        ok = compare(load(args.compare[0]), load(args.compare[1]))
        sys.exit(0 if ok else 1)

    if not args.model:
        ap.error("--model is required (package dir for pybsnn, .onnx for onnx)")
    if not args.images:
        ap.error("--images is required (or use --compare)")
    from pathlib import Path
    images = pick_images(Path(args.images), args.limit, args.seed)
    print(f"{len(images)} random images from {args.images} (seed={args.seed})")

    if args.backend == "pybsnn":
        pack = collect_pybsnn(args.model, images)
    else:
        pack = collect_onnx(args.model, images)

    if args.save_out:
        np.savez(args.save_out, outs=np.array(pack[0], dtype=object),
                 meta=np.array(pack[1], dtype=object))
        print(f"raw outputs saved: {args.save_out}")
        print("score with: eval_yolov9_validate.py --compare <onnx.npz> <this.npz>")


if __name__ == "__main__":
    main()
