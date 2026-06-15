#!/usr/bin/env python3
# -*- coding:utf-8 -*-
# Copyright (c) Megvii Inc. All rights reserved.

# import torch first to make jit op work without `ImportError of libc10.so`
import sys  # noqa
import torch  # noqa

from .jit_ops import FastCOCOEvalOp, JitOp

# Skip JIT-compiled fast COCO eval on Windows: it requires a C++ compiler and
# the pure-Python pycocotools fallback is sufficient for this project.
if sys.platform != "win32":
    try:
        from .fast_coco_eval_api import COCOeval_opt
    except ImportError:  # exception will be raised when users build yolox from source
        pass
