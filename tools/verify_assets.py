#!/usr/bin/env python3
# Copyright (c) 2026 Black Sesame Technologies. All rights reserved.
# Licensed under the Apache License, Version 2.0.
"""Verify conversion/assets against conversion/assets/MANIFEST.txt.

Checks every pt/onnx entry (name, size, SHA256). Run from anywhere:

    python3 tools/verify_assets.py            # check this repository
    python3 tools/verify_assets.py --update   # rewrite MANIFEST.txt from disk
"""
import argparse
import hashlib
import io
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, ".."))
ASSETS = os.path.join(REPO, "conversion", "assets")
MANIFEST = os.path.join(ASSETS, "MANIFEST.txt")
ROW = re.compile(r"^(pt|onnx)/(\S+)\s+(\d+)\s+([0-9a-f]{64})\s*$")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def scan():
    rows = []
    for sub in ("pt", "onnx"):
        d = os.path.join(ASSETS, sub)
        if not os.path.isdir(d):
            continue
        for name in sorted(os.listdir(d)):
            p = os.path.join(d, name)
            if os.path.isfile(p):
                rows.append((f"{sub}/{name}", os.path.getsize(p), sha256(p)))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--update", action="store_true", help="rewrite MANIFEST.txt from disk")
    args = ap.parse_args()

    if args.update:
        rows = scan()
        head = ("# YOLOV9 conversion assets — upstream checkpoints and exported ONNX\n"
                "#\n"
                "# The .pt checkpoints and .onnx files below ARE stored in Git so the repo is\n"
                "# self-contained: conversion -> compile -> board test can be reproduced from\n"
                "# this repository alone. Sizes and SHA256 are listed for verification\n"
                "# (checked by tools/verify_assets.py). The ONNX can also be regenerated\n"
                "# from the .pt with ../export_onnx_yolo.py.\n"
                "#\n"
                "# file                                  size        sha256\n"
                "# ------------------------------------  ----------  ----------------------------------------------------------------\n")
        body = "".join(f"{k:<38}  {s:<10}  {h}\n" for k, s, h in rows)
        io.open(MANIFEST, "w", encoding="utf-8").write(head + body)
        print(f"MANIFEST.txt updated: {len(rows)} files")
        return 0

    expect = {}
    for ln in io.open(MANIFEST, encoding="utf-8"):
        m = ROW.match(ln.rstrip("\n"))
        if m:
            expect[m.group(1) + "/" + m.group(2)] = (int(m.group(3)), m.group(4))
    if not expect:
        print(f"no entries parsed from {MANIFEST}")
        return 1

    bad, ok = [], 0
    for key, (size, sha) in sorted(expect.items()):
        p = os.path.join(ASSETS, key)
        if not os.path.isfile(p):
            bad.append(f"{key}: missing")
            continue
        if os.path.getsize(p) != size:
            bad.append(f"{key}: size {os.path.getsize(p)} != {size}")
            continue
        if sha256(p) != sha:
            bad.append(f"{key}: sha256 mismatch")
            continue
        ok += 1
    extra = []
    for sub in ("pt", "onnx"):
        d = os.path.join(ASSETS, sub)
        if not os.path.isdir(d):
            continue
        for name in os.listdir(d):
            k = f"{sub}/{name}"
            if os.path.isfile(os.path.join(d, name)) and k not in expect:
                extra.append(k)

    print(f"{ok}/{len(expect)} assets verified OK")
    for b in bad:
        print("BAD:", b)
    for e in extra:
        print("EXTRA (not in MANIFEST):", e)
    return 1 if (bad or extra) else 0


if __name__ == "__main__":
    sys.exit(main())
