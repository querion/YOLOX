#!/usr/bin/env python3
# -*- coding:utf-8 -*-
# Copyright (c) Megvii, Inc. and its affiliates.

import os
from pathlib import Path

from exps.default.yolox_nano import Exp as NanoExp


class Exp(NanoExp):
    def __init__(self):
        super(Exp, self).__init__()
        self.num_classes = 1
        self.input_size = (640, 640)
        self.test_size = (640, 640)
        self.random_size = (15, 25)
        self.exp_name = os.path.split(os.path.realpath(__file__))[1].split(".")[0]
        self.data_dir = str(
            Path(__file__).resolve().parents[4]
            / "PP-YOLOE-Detection"
            / "dataset"
            / "Qdataset_plate"
        )
        self.train_ann = "instances_train.json"
        self.val_ann = "instances_val.json"
        self.test_ann = "instances_test.json"
        # We handle history checkpoints manually every 5 epochs
        self.save_history_ckpt = False

    def get_trainer(self, args):
        from yolox.core import Trainer

        class PlateTrainer(Trainer):
            def after_epoch(self):
                super().after_epoch()
                if (self.epoch + 1) % 5 == 0 and self.rank == 0:
                    self.save_ckpt(f"epoch_{self.epoch + 1}", ap=self.best_ap)

        return PlateTrainer(self, args)
