#!/usr/bin/env python3
# -*- coding:utf-8 -*-
# Copyright (c) Megvii, Inc. and its affiliates.
"""Thin wrapper around tools/export_onnx.py with ANPR-friendly defaults."""

import argparse
import os
import subprocess
import sys


def make_parser():
    parser = argparse.ArgumentParser("YOLOX ANPR onnx export")
    parser.add_argument(
        "-f",
        "--exp_file",
        default=os.path.join("exps", "example", "q_anpr", "yolox_nano_plate.py"),
        type=str,
        help="experiment description file",
    )
    parser.add_argument(
        "-c",
        "--ckpt",
        default=None,
        type=str,
        help="checkpoint path",
    )
    parser.add_argument(
        "--output-name",
        default=os.path.join("models", "yolox_nano_plate.onnx"),
        type=str,
        help="output name of models",
    )
    parser.add_argument(
        "--opset",
        default=11,
        type=int,
        help="onnx opset version",
    )
    parser.add_argument(
        "--no-onnxsim",
        action="store_true",
        help="do not run onnx simplifier",
    )
    parser.add_argument(
        "--dynamic",
        action="store_true",
        help="use dynamic batch axes",
    )
    return parser


def main():
    args = make_parser().parse_args()

    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = os.environ.copy()
    env["PYTHONPATH"] = repo_root + os.pathsep + env.get("PYTHONPATH", "")

    cmd = [
        sys.executable,
        os.path.join("tools", "export_onnx.py"),
        "-f", args.exp_file,
        "--output-name", args.output_name,
        "--opset", str(args.opset),
        "--batch-size", "1",
    ]
    if args.ckpt is not None:
        cmd.extend(["-c", args.ckpt])
    if args.no_onnxsim:
        cmd.append("--no-onnxsim")
    if args.dynamic:
        cmd.append("--dynamic")

    print("Running:", " ".join(cmd))
    result = subprocess.run(cmd, cwd=repo_root, env=env)
    sys.exit(result.returncode)


if __name__ == "__main__":
    main()
