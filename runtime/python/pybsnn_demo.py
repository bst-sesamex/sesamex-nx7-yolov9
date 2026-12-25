#!/usr/bin/env python3
"""YOLOV9 all-tasks demo on BST A2000 (BSNN runtime via ctypes).

Auto-detects the task (det / seg / pose / obb / cls) from the compiled model's
output shapes, exactly like the C++ demo. All models are the raw-head export
(ultralytics default, NMS on CPU):

  det  : output0 [1, 84, 8400]      4 box(cx,cy,w,h) + 80 cls, transposed rows
  seg  : output0 [1, 116, 8400]     4 box + 80 cls + 32 mask coefs
         output1 [1, 32, 160, 160]  proto masks
  pose : output0 [1, 56, 8400]      4 box + 1 conf + 17x3 kpt(x,y,conf)
  obb  : output0 [1, 20, 8400]      4 box + 1 angle(rad) + 15 DOTA cls
  cls  : output0 [1, 1000]          ImageNet logits

Usage (on the board):
    python3 pybsnn_demo.py -i bus.jpg -m /path/to/yolov9t
    python3 pybsnn_demo.py -i bus.jpg -m /path/to/yolov9t --loop 10
"""
import argparse
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bsnn_runtime import (BSNNModel, BSNN_TENSOR_FP16, BSNN_TENSOR_FP32,
                          BSNN_TENSOR_NCHW, BSNN_TENSOR_NHWC)

IMG_W = IMG_H = 640
NUM_CLASSES = 80
NUM_KPTS = 17
SEG_COEFS = 32
YOLOV9_ANCHORS = 8400
NUM_DOTA = 15
# DOTA-v1.0 first 15 classes (ultralytics YOLO-obb heads)
DOTA_NAMES = [
    "plane", "ship", "storage tank", "baseball diamond", "tennis court",
    "basketball court", "ground track field", "harbor", "bridge",
    "large vehicle", "small vehicle", "helicopter", "roundabout",
    "soccer ball field", "swimming pool",
]
CONF_THRESHOLD = 0.25
NMS_THRESHOLD = 0.45
MASK_THRESHOLD = 0.5

# ----------------------------- label tables --------------------------------
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "coco_names.txt")) as f:
    COCO_NAMES = [line.strip() for line in f if line.strip()]

SKELETON = [(15, 13), (13, 11), (16, 14), (14, 12), (11, 12), (5, 11),
            (6, 12), (5, 6), (5, 7), (6, 8), (7, 9), (8, 10), (1, 2),
            (0, 1), (0, 2), (1, 3), (2, 4), (3, 5), (4, 6)]


def class_color(cid):
    rng = np.random.RandomState(cid * 37 + 7)
    return tuple(int(c) for c in rng.randint(60, 255, 3))


def imagenet_name(cid):
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "imagenet_names.txt")
    try:
        with open(path) as f:
            names = [line.strip() for line in f if line.strip()]
        if 0 <= cid < len(names):
            return names[cid]
    except OSError:
        pass
    return f"class_{cid}"


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def nms(boxes, scores, iou_thr):
    """boxes: [N, 4] x1y1x2y2. returns kept indices."""
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)
        order = order[1:][iou <= iou_thr]
    return keep


# ------------------------------- runtime -----------------------------------
class YoloV9Demo(object):
    def __init__(self, model_path, conf=CONF_THRESHOLD, iou=NMS_THRESHOLD):
        self.model = BSNNModel(model_path)
        self.conf = conf
        self.iou = iou
        self.task = self._detect_task()
        for a in self.model.in_attrs:
            print(f"[yolov9] input  {a}")
        for a in self.model.out_attrs:
            print(f"[yolov9] output {a}")
        print(f"[yolov9] detected task: {self.task}")

    def close(self):
        if self.model is not None:
            self.model.close()
            self.model = None

    def _detect_task(self):
        # raw-head export: in-memory [1, C, 8400] (C=84 det / 116+proto seg /
        # 56 pose / 20 obb), [1, 1000] cls, or 2 outputs = seg.
        # Runtimes report dims in different orders (v1.5.x: [1,1,C,8400],
        # v1.2.x: [8400,C,1,1]) — locate the 8400 anchor dim and read the
        # channel dim beside it.
        if len(self.model.out_attrs) >= 2:
            return "seg"
        shape = tuple(self.model.out_attrs[0].dims)
        if 1000 in shape:
            return "cls"
        if YOLOV9_ANCHORS in shape:
            i = shape.index(YOLOV9_ANCHORS)
            if i > 0:
                chans = shape[i - 1]
            else:
                # reversed report [8400, C, 1, 1]: channel dim follows
                chans = shape[1] if len(shape) > 1 and shape[1] != 1 else 84
            if chans == 84:
                return "det"
            if chans == 56:
                return "pose"
            if chans == 20:
                return "obb"
        return "unknown"

    # input construction from the runtime attr (FP16 NCHW for FP16 compile)
    def preprocess(self, img_bgr):
        ih, iw = img_bgr.shape[:2]
        r = min(IMG_H / ih, IMG_W / iw)
        nh, nw = int(round(ih * r)), int(round(iw * r))
        resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((IMG_H, IMG_W, 3), 114, dtype=np.uint8)
        top, left = (IMG_H - nh) // 2, (IMG_W - nw) // 2
        canvas[top:top + nh, left:left + nw] = resized
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        nchw = rgb.transpose(2, 0, 1)[None]  # [1,3,640,640]
        return (nchw.astype(np.float16).tobytes(), r, left, top)

    def outputs_as_float(self, outs):
        """Convert FP16/FP32 raw bytes into float arrays.

        Reshapes use the element count plus the known graph layout, not the
        reported dims order (runtims differ on dim permutation; the memory
        layout is channels-first [1, C, 8400] everywhere).
        """
        arrs = []
        for i, o in enumerate(outs):
            attr = self.model.out_attrs[i]
            dt = np.float16 if attr.dtype == BSNN_TENSOR_FP16 else np.float32
            arr = np.frombuffer(o, dtype=dt).astype(np.float32)
            dims = list(attr.dims)
            if YOLOV9_ANCHORS in dims:
                j = dims.index(YOLOV9_ANCHORS)
                if j > 0:
                    chans = dims[j - 1]
                else:
                    # reversed report [8400, C, 1, 1]: channel dim follows
                    chans = dims[1] if len(dims) > 1 and dims[1] != 1 else 84
                arrs.append(arr.reshape(1, chans, YOLOV9_ANCHORS))
            elif len(arr) == 1000:
                arrs.append(arr.reshape(1, 1000))
            else:
                arrs.append(arr.reshape(dims))
        return arrs

    def run(self, image_path, loop=1):
        img = cv2.imread(image_path)
        if img is None:
            raise FileNotFoundError(image_path)
        data, gain, pad_x, pad_y = self.preprocess(img)

        t0 = time.perf_counter()
        outs = self.model.inference([data])
        infer_ms = (time.perf_counter() - t0) * 1000.0
        print(f"-> bsnn model inference time : {infer_ms:.3f} ms "
              f"({1000.0 / infer_ms:.2f} FPS)")

        arrs = self.outputs_as_float(outs)
        ih, iw = img.shape[:2]

        if self.task == "det":
            objs = self._det(arrs[0], gain, pad_x, pad_y, iw, ih)
            self._draw_det(img, objs)
        elif self.task == "seg":
            objs, masks = self._seg(arrs, gain, pad_x, pad_y, iw, ih)
            self._draw_det(img, objs)
            self._draw_masks(img, objs, masks)
        elif self.task == "pose":
            objs, kpts = self._pose(arrs[0], gain, pad_x, pad_y, iw, ih)
            self._draw_det(img, objs)
            self._draw_kpts(img, kpts)
        elif self.task == "obb":
            objs, angles = self._obb(arrs[0], gain, pad_x, pad_y, iw, ih)
            self._draw_obb(img, objs, angles)
        elif self.task == "cls":
            self._cls(arrs[0], img)
            return img
        else:
            raise RuntimeError(f"unknown task: {self.task}")

        for o in objs:
            names = DOTA_NAMES if self.task == "obb" else COCO_NAMES
            print(f"  - {names[o['class_id']]} {o['score']:.3f} "
                  f"box={[int(v) for v in o['box']]}")
        return img

    # ------------------------------ det ------------------------------------
    def _det(self, out, gain, pad_x, pad_y, iw, ih):
        # raw attr dims [1, 84, 8400] (channels-first): transpose -> [8400, 84]
        # anchor rows = 4 box(cx,cy,w,h) + 80 class scores.
        pred = out.reshape(84, -1).T
        scores = pred[:, 4:]
        cls_ids = scores.argmax(1)
        confs = scores.max(1)
        m = confs >= self.conf
        pred, cls_ids, confs = pred[m], cls_ids[m], confs[m]

        boxes = np.empty((len(pred), 4), dtype=np.float32)
        if len(pred):
            cx, cy, w, h = pred[:, 0], pred[:, 1], pred[:, 2], pred[:, 3]
            boxes[:, 0] = (cx - w / 2 - pad_x) / gain
            boxes[:, 1] = (cy - h / 2 - pad_y) / gain
            boxes[:, 2] = (cx + w / 2 - pad_x) / gain
            boxes[:, 3] = (cy + h / 2 - pad_y) / gain
        keep = nms(boxes, confs, self.iou)
        return [{"class_id": int(cls_ids[i]), "score": float(confs[i]),
                 "box": boxes[i]} for i in keep]

    # --------------------- raw rows (seg/pose) ------------------------------
    def _raw_rows(self, out, chans, gain, pad_x, pad_y, iw, ih,
                  score_cols=None, score_col4_only=False):
        """Common raw [1, C, 8400] decode: transpose to [8400, C] rows,
        threshold + letterbox undo + NMS. Cols 0..3 = cx,cy,w,h (model space).
        score_cols: (lo, hi) class-score column range (default 4..C).
        score_col4_only: threshold on col 4 alone (pose: 1 obj-conf, no cls).
        Returns list of {"row", "class_id", "score", "box"} sorted by score."""
        pred = out.reshape(chans, -1).T
        if score_col4_only:
            confs = pred[:, 4].copy()
            cls_ids = np.zeros(len(pred), dtype=np.int64)
        else:
            lo, hi = score_cols if score_cols else (4, chans)
            scores = pred[:, lo:hi]
            cls_ids = scores.argmax(1)
            confs = scores.max(1)
        m = confs >= self.conf
        pred, cls_ids, confs = pred[m], cls_ids[m], confs[m]

        boxes = np.empty((len(pred), 4), dtype=np.float32)
        if len(pred):
            cx, cy, w, h = pred[:, 0], pred[:, 1], pred[:, 2], pred[:, 3]
            boxes[:, 0] = (cx - w / 2 - pad_x) / gain
            boxes[:, 1] = (cy - h / 2 - pad_y) / gain
            boxes[:, 2] = (cx + w / 2 - pad_x) / gain
            boxes[:, 3] = (cy + h / 2 - pad_y) / gain
        boxes[:, 0::2] = np.clip(boxes[:, 0::2], 0, iw - 1)
        boxes[:, 1::2] = np.clip(boxes[:, 1::2], 0, ih - 1)
        keep = nms(boxes, confs, self.iou)
        objs = [{"row": pred[i], "class_id": int(cls_ids[i]),
                 "score": float(confs[i]), "box": boxes[i]} for i in keep]
        objs.sort(key=lambda o: -o["score"])
        return objs

    # ------------------------------ seg ------------------------------------
    def _seg(self, arrs, gain, pad_x, pad_y, iw, ih):
        # raw [1, 116, 8400] = 4 box + 80 cls (cols 4..83) + 32 coefs (84..115)
        objs = self._raw_rows(arrs[0], 4 + NUM_CLASSES + SEG_COEFS,
                              gain, pad_x, pad_y, iw, ih,
                              score_cols=(4, 4 + NUM_CLASSES))
        proto = arrs[1].reshape(SEG_COEFS, -1)  # [32, 160*160]
        # proto H,W: reported dims may be [1,32,160,160] or reversed [160,160,32,1]
        pdims = arrs[1].shape
        # [1,32,160,160] (NCHW) or reversed [160,160,32,1]: H,W sit on the
        # opposite side of the 32-channel dim
        if len(pdims) >= 4 and pdims[1] == SEG_COEFS:
            ph, pw = pdims[2], pdims[3]
        else:
            ph, pw = pdims[0], pdims[1]
        masks = []
        for o in objs:
            coefs = o["row"][4 + NUM_CLASSES:4 + NUM_CLASSES + SEG_COEFS]
            m = sigmoid(coefs @ proto).reshape(ph, pw)
            # crop to box in model space, resize to box in image space
            mx1 = int(max(0, np.floor((o["box"][0] * gain + pad_x) * pw / IMG_W)))
            my1 = int(max(0, np.floor((o["box"][1] * gain + pad_y) * ph / IMG_H)))
            mx2 = int(min(pw, np.ceil((o["box"][2] * gain + pad_x) * pw / IMG_W)))
            my2 = int(min(ph, np.ceil((o["box"][3] * gain + pad_y) * ph / IMG_H)))
            if mx2 - mx1 < 1 or my2 - my1 < 1:
                masks.append(np.zeros((1, 1), dtype=np.float32))
                continue
            crop = m[my1:my2, mx1:mx2]
            bw = max(1, int(round(o["box"][2] - o["box"][0])))
            bh = max(1, int(round(o["box"][3] - o["box"][1])))
            masks.append(cv2.resize(crop, (bw, bh),
                                    interpolation=cv2.INTER_LINEAR))
        return objs, masks

    # ------------------------------ pose -----------------------------------
    def _pose(self, out, gain, pad_x, pad_y, iw, ih):
        # raw [1, 56, 8400] = 4 box + 1 obj-conf (col 4) + 17x3 kpt (cols 5..55)
        objs = self._raw_rows(out, 4 + 1 + NUM_KPTS * 3,
                              gain, pad_x, pad_y, iw, ih,
                              score_col4_only=True)
        kpts = []
        for o in objs:
            r = o["row"]
            k = r[5:5 + NUM_KPTS * 3].reshape(NUM_KPTS, 3).copy()
            k[:, 0] = np.clip((k[:, 0] - pad_x) / gain, 0, iw - 1)
            k[:, 1] = np.clip((k[:, 1] - pad_y) / gain, 0, ih - 1)
            kpts.append(k[:, :2])
        return objs, kpts

    # ------------------------------ obb ------------------------------------
    def _obb(self, out, gain, pad_x, pad_y, iw, ih):
        # raw [1, 20, 8400] = 4 box (cx,cy,w,h) + 15 DOTA cls (cols 4..18)
        # + 1 angle in rad (col 19) — cls block before the angle.
        pred = out.reshape(4 + 15 + 1, -1).T
        angles = pred[:, 4 + 15]
        scores = pred[:, 4:4 + 15]
        cls_ids = scores.argmax(1)
        confs = scores.max(1)
        m = confs >= self.conf
        pred, angles, cls_ids, confs = pred[m], angles[m], cls_ids[m], confs[m]

        objs = []
        if len(pred):
            cx, cy, w, h = pred[:, 0], pred[:, 1], pred[:, 2], pred[:, 3]
            boxes = np.stack([(cx - w / 2 - pad_x) / gain,
                              (cy - h / 2 - pad_y) / gain,
                              (cx + w / 2 - pad_x) / gain,
                              (cy + h / 2 - pad_y) / gain], 1)
            boxes[:, 0::2] = np.clip(boxes[:, 0::2], 0, iw - 1)
            boxes[:, 1::2] = np.clip(boxes[:, 1::2], 0, ih - 1)
            # axis-aligned NMS on the enclosing boxes (class-aware)
            keep = nms(boxes, confs, self.iou)
            for i in keep:
                objs.append({"class_id": int(cls_ids[i]),
                             "score": float(confs[i]),
                             "angle": float(angles[i]),
                             "box": boxes[i]})
        objs.sort(key=lambda o: -o["score"])
        return objs, [o["angle"] for o in objs]

    def _cls(self, out, img=None):
        logits = out.reshape(-1).astype(np.float32)
        # The exported cls ONNX already ends with a Softmax (ultralytics
        # default), so the tensor is usually a probability vector; apply the
        # softmax only when the model emits raw logits.
        if (logits.min() >= -1e-4 and logits.max() <= 1.0 + 1e-4
                and abs(float(logits.sum()) - 1.0) <= 0.05):
            probs = np.clip(logits, 0.0, None)
        else:
            e = np.exp(logits - logits.max())
            probs = e / e.sum()
        order = probs.argsort()[::-1][:5]
        top5 = [(int(i), float(probs[i])) for i in order]
        print("-> Classification top5:")
        for i, p in top5:
            print(f"  {imagenet_name(i):30s} id={i:3d}  p={p:.4f}")
        if img is not None:
            self._draw_cls_top5(img, top5)

    @staticmethod
    def _draw_cls_top5(img, top5):
        """Print the top-5 in the top-right corner of the output image."""
        fs, th, pad, gap = 0.45, 1, 4, 2
        lines = [f"{imagenet_name(int(i))} {p:.4f}" for i, p in top5]

        max_w, line_h, base = 0, 0, 0
        for s in lines:
            (tw, thh), b = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, fs, th)
            max_w = max(max_w, tw)
            line_h = max(line_h, thh)
            base = max(base, b)
        if not lines:
            return

        panel_w = max_w + 2 * pad
        panel_h = len(lines) * line_h + (len(lines) - 1) * gap + 2 * pad
        x1 = max(0, img.shape[1] - panel_w - pad)
        y1 = pad
        cv2.rectangle(img, (x1, y1), (x1 + panel_w, y1 + panel_h),
                      (0, 0, 0), -1)
        y = y1 + pad
        for s in lines:
            cv2.putText(img, s, (x1 + pad, y + line_h - 2),
                        cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), th,
                        cv2.LINE_AA)
            y += line_h + gap

    # ------------------------------ drawing --------------------------------
    @staticmethod
    def _draw_det(img, objs):
        for o in objs:
            c = class_color(o["class_id"])
            x1, y1, x2, y2 = [int(v) for v in o["box"]]
            cv2.rectangle(img, (x1, y1), (x2, y2), c, 2)
            cv2.putText(img, f"{COCO_NAMES[o['class_id']]} {o['score']:.2f}",
                        (x1, max(0, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 1)

    @staticmethod
    def _draw_masks(img, objs, masks):
        for o, m in zip(objs, masks):
            c = class_color(o["class_id"])
            x1, y1 = int(o["box"][0]), int(o["box"][1])
            mh, mw = m.shape
            x2 = min(img.shape[1], x1 + mw)
            y2 = min(img.shape[0], y1 + mh)
            if x2 <= x1 or y2 <= y1:
                continue
            m = cv2.resize(m, (x2 - x1, y2 - y1))
            roi = img[y1:y2, x1:x2]
            blend = (0.5 * roi + 0.5 * np.array(c, dtype=np.float32)).astype(np.uint8)
            roi[m > MASK_THRESHOLD * 255 if m.max() > 1 else m > MASK_THRESHOLD] = \
                blend[m > MASK_THRESHOLD * 255 if m.max() > 1 else m > MASK_THRESHOLD]

    @staticmethod
    def _draw_kpts(img, kpts_list):
        for kpts in kpts_list:
            c = class_color(0)
            for x, y in kpts:
                cv2.circle(img, (int(x), int(y)), 3, c, -1)
            for a, b in SKELETON:
                cv2.line(img, tuple(kpts[a].astype(int)),
                         tuple(kpts[b].astype(int)), c, 1, cv2.LINE_AA)

    @staticmethod
    def _draw_obb(img, objs, angles):
        for o, ang in zip(objs, angles):
            c = class_color(o["class_id"])
            cx = (o["box"][0] + o["box"][2]) / 2
            cy = (o["box"][1] + o["box"][3]) / 2
            w = o["box"][2] - o["box"][0]
            h = o["box"][3] - o["box"][1]
            pts = cv2.boxPoints(((cx, cy), (w, h), np.degrees(ang)))
            cv2.polylines(img, [pts.astype(int)], True, c, 2)
            name = DOTA_NAMES[o["class_id"]] if o["class_id"] < len(DOTA_NAMES) \
                else str(o["class_id"])
            cv2.putText(img, f"{name} {o['score']:.2f}",
                        (int(cx) - 20, int(cy)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 1)


SUFFIX = ""


def resolve_default_model():
    """Pick the chip (default a2000l) from the device tree when --model is not
    given, then default to the n variant of this task."""
    chip = "a2000l"
    for f in ("/proc/device-tree/compatible", "/proc/device-tree/model"):
        try:
            if "a2000l" in open(f, errors="ignore").read().lower():
                chip = "a2000l"
                break
        except OSError:
            continue
    cand = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                         f"../../model/{chip}/yolov9t{SUFFIX}"))
    return cand if os.path.isdir(cand) else f"./yolov9t{SUFFIX}"



def main():
    ap = argparse.ArgumentParser(description="YOLOV9 A2000 python demo")
    ap.add_argument("-i", "--image", default=None, help="default: ../../test_data/bus.jpg")
    ap.add_argument("-m", "--model", default=None, help="default: the chip's yolov9t package")
    ap.add_argument("-o", "--output", default="./pybsnn_result.jpg")
    ap.add_argument("--conf", type=float, default=CONF_THRESHOLD)
    ap.add_argument("--iou", type=float, default=NMS_THRESHOLD)
    ap.add_argument("--loop", type=int, default=1,
                    help="inference repetitions for timing")
    args = ap.parse_args()

    if args.image is None:
        cand = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                             "../../test_data/bus.jpg"))
        args.image = cand if os.path.isfile(cand) else "./bus.jpg"
    if args.model is None:
        args.model = resolve_default_model()
    print(f"[Info] model: {args.model}")

    demo = YoloV9Demo(args.model, args.conf, args.iou)
    try:
        for _ in range(max(1, args.loop)):
            img = demo.run(args.image)
        if args.output and img is not None:
            os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
            cv2.imwrite(args.output, img)
            print(f"-> Saved result to {args.output}")
        print("SUCCESS")
    finally:
        demo.close()


if __name__ == "__main__":
    main()
