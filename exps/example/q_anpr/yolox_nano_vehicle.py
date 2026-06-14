#!/usr/bin/env python3
# -*- coding:utf-8 -*-
import os
import sys

# Allow importing from repo root regardless of cwd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

from exps.default.yolox_nano import Exp as NanoExp


class Exp(NanoExp):
    def __init__(self):
        super(Exp, self).__init__()
        self.num_classes = 80
        self.input_size = (640, 640)
        self.test_size = (640, 640)
        self.random_size = (15, 30)
        self.exp_name = os.path.split(os.path.realpath(__file__))[1].split(".")[0]
        self.data_dir = os.path.join(
            os.path.dirname(__file__), "..", "..", "..", "datasets", "qdataset_vehicle"
        )
        self.train_ann = "instances_train.json"
        self.val_ann = "instances_val.json"
        self.test_ann = "instances_test.json"
