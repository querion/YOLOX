#!/usr/bin/env python3
# -*- coding:utf-8 -*-
# Copyright (c) Megvii, Inc. and its affiliates.

from exps.default.yolox_nano import Exp as NanoExp
from pathlib import Path


class Exp(NanoExp):
    def __init__(self):
        super(Exp, self).__init__()
        self.num_classes = 4
        self.input_size = (640, 640)
        self.test_size = (640, 640)
        self.random_size = (15, 25)
        self.eval_interval = 5
        self.data_num_workers = 4
        self.persistent_workers = False
        self.exp_name = Path(__file__).stem
        self.data_dir = str(
            Path(__file__).resolve().parents[4]
            / "Q-ANPR"
            / "datasets"
            / "Qdataset_vehicles"
        )
        self.train_ann = "train/instances_train.json"
        self.val_ann = "val/instances_val.json"
        self.test_ann = "test/instances_test.json"
        self.save_history_ckpt = False

    def get_dataset(self, cache: bool = False, cache_type: str = "ram"):
        from yolox.data import COCODataset, TrainTransform

        return COCODataset(
            data_dir=self.data_dir,
            json_file=self.train_ann,
            name="train/images",
            img_size=self.input_size,
            preproc=TrainTransform(
                max_labels=50,
                flip_prob=self.flip_prob,
                hsv_prob=self.hsv_prob,
            ),
            cache=cache,
            cache_type=cache_type,
        )

    def get_eval_dataset(self, **kwargs):
        from yolox.data import COCODataset, ValTransform

        testdev = kwargs.get("testdev", False)
        legacy = kwargs.get("legacy", False)
        return COCODataset(
            data_dir=self.data_dir,
            json_file=self.val_ann if not testdev else self.test_ann,
            name="val/images" if not testdev else "test/images",
            img_size=self.test_size,
            preproc=ValTransform(legacy=legacy),
        )

    def get_data_loader(self, batch_size, is_distributed, no_aug=False, cache_img: str = None):
        import torch.distributed as dist

        from yolox.data import (
            DataLoader,
            InfiniteSampler,
            MosaicDetection,
            TrainTransform,
            YoloBatchSampler,
            worker_init_reset_seed
        )
        from yolox.utils import wait_for_the_master

        if self.dataset is None:
            with wait_for_the_master():
                assert cache_img is None, \
                    "cache_img must be None if you didn't create self.dataset before launch"
                self.dataset = self.get_dataset(cache=False, cache_type=cache_img)

        self.dataset = MosaicDetection(
            dataset=self.dataset,
            mosaic=not no_aug,
            img_size=self.input_size,
            preproc=TrainTransform(
                max_labels=120,
                flip_prob=self.flip_prob,
                hsv_prob=self.hsv_prob),
            degrees=self.degrees,
            translate=self.translate,
            mosaic_scale=self.mosaic_scale,
            mixup_scale=self.mixup_scale,
            shear=self.shear,
            enable_mixup=self.enable_mixup,
            mosaic_prob=self.mosaic_prob,
            mixup_prob=self.mixup_prob,
        )

        if is_distributed:
            batch_size = batch_size // dist.get_world_size()

        sampler = InfiniteSampler(len(self.dataset), seed=self.seed if self.seed else 0)

        batch_sampler = YoloBatchSampler(
            sampler=sampler,
            batch_size=batch_size,
            drop_last=False,
            mosaic=not no_aug,
        )

        dataloader_kwargs = {
            "num_workers": self.data_num_workers,
            "pin_memory": True,
            "persistent_workers": self.persistent_workers and self.data_num_workers > 0,
        }
        dataloader_kwargs["batch_sampler"] = batch_sampler
        dataloader_kwargs["worker_init_fn"] = worker_init_reset_seed

        train_loader = DataLoader(self.dataset, **dataloader_kwargs)
        return train_loader

    def get_eval_loader(self, batch_size, is_distributed, **kwargs):
        import torch
        import torch.distributed as dist

        from yolox.utils import wait_for_the_master

        valdataset = self.get_eval_dataset(**kwargs)

        if is_distributed:
            batch_size = batch_size // dist.get_world_size()
            sampler = torch.utils.data.distributed.DistributedSampler(
                valdataset, shuffle=False
            )
        else:
            sampler = torch.utils.data.SequentialSampler(valdataset)

        dataloader_kwargs = {
            "num_workers": self.data_num_workers,
            "pin_memory": True,
            "sampler": sampler,
        }
        dataloader_kwargs["batch_size"] = batch_size
        val_loader = torch.utils.data.DataLoader(valdataset, **dataloader_kwargs)
        return val_loader

    def get_trainer(self, args):
        from yolox.core import Trainer

        class VehicleTrainer(Trainer):
            def __init__(self, exp, args):
                super().__init__(exp, args)
                self._last_ap = 0.0

            def evaluate_and_save_model(self):
                from yolox.utils import is_parallel

                if self.use_model_ema:
                    evalmodel = self.ema_model.ema
                else:
                    evalmodel = self.model
                    if is_parallel(evalmodel):
                        evalmodel = evalmodel.module

                from yolox.utils import adjust_status
                with adjust_status(evalmodel, training=False):
                    (ap50_95, ap50, summary), predictions = self.exp.eval(
                        evalmodel, self.evaluator, self.is_distributed, return_outputs=True
                    )

                self._last_ap = ap50_95
                update_best_ckpt = ap50_95 > self.best_ap
                self.best_ap = max(self.best_ap, ap50_95)

                if self.rank == 0:
                    from loguru import logger
                    logger.info("\n" + summary)
                from yolox.utils import synchronize
                synchronize()

                self.save_ckpt("last_epoch", update_best_ckpt, ap=ap50_95)

            def after_epoch(self):
                super().after_epoch()
                if (self.epoch + 1) % 5 == 0 and self.rank == 0:
                    self.save_ckpt(f"epoch_{self.epoch + 1}", ap=self._last_ap)

        return VehicleTrainer(self, args)
