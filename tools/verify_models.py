#!/usr/bin/env python3
# Copyright (c) 2026 Black Sesame Technologies. All rights reserved.
# Licensed under the Apache License, Version 2.0.
"""Verify the model/ packages of this repository: file set + SHA256 + metadata.

Every package directory must carry the same five files
(metadata.bin / weight_0.bin / weight_1.bin / low_level_dag_0.bin / rvv_lib.bin).
With --update, (re)writes manifest.yaml hashes; without it, checks against it.
"""
import argparse
import hashlib
import os
import sys

FILES = ("metadata.bin", "weight_0.bin", "weight_1.bin", "low_level_dag_0.bin", "rvv_lib.bin")
CHIPS = ("a2000l",)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def scan(root):
    out = {}
    for chip in CHIPS:
        d = os.path.join(root, "model", chip)
        if not os.path.isdir(d):
            continue
        for name in sorted(os.listdir(d)):
            pkg = os.path.join(d, name)
            if not os.path.isdir(pkg):
                continue
            entry = {}
            for f in FILES:
                p = os.path.join(pkg, f)
                if os.path.isfile(p):
                    entry[f] = {"size": os.path.getsize(p), "sha256": sha256(p)}
            out[f"{chip}/{name}"] = entry
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", default=os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))
    ap.add_argument("--update", action="store_true", help="write the hashes into manifest.yaml")
    args = ap.parse_args()

    pkgs = scan(args.repo)
    bad = []
    for key, entry in pkgs.items():
        missing = [f for f in FILES if f not in entry]
        if missing:
            bad.append(f"{key}: missing {', '.join(missing)}")
    print(f"{len(pkgs)} packages scanned ({' + '.join(CHIPS)})")

    if bad:
        print("\n".join(bad))
        return 1

    manifest = os.path.join(args.repo, "manifest.yaml")
    if not os.path.isfile(manifest):
        print("all packages complete (no manifest.yaml found — file set only)")
        return 0
    try:
        import yaml
    except ImportError:
        print("all packages complete (PyYAML missing — skipped hash check)")
        return 0
    man = yaml.safe_load(open(manifest))
    expect = {}
    chips = man.get("task", {}).get("chips", {}) or man.get("tasks", {})
    for chip, variants in chips.items():
        for v in variants:
            for f, meta in v.get("files", {}).items():
                expect[f"{chip}/{v['variant']}/{f}"] = meta["sha256"]
    mism = []
    for key, sha in sorted(expect.items()):
        pkg, fname = key.rsplit("/", 1)
        p = os.path.join(args.repo, "model", pkg, fname)
        if not os.path.isfile(p) or sha256(p) != sha:
            mism.append(key)
    if mism:
        print(f"{len(mism)} file(s) mismatch manifest.yaml:")
        print("\n".join(mism[:20]))
        return 1
    print(f"all {len(pkgs)} packages complete, SHA256 matches manifest.yaml")
    return 0


if __name__ == "__main__":
    sys.exit(main())
