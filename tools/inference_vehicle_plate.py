#!/usr/bin/env python3
# -*- coding:utf-8 -*-
"""Cascaded vehicle -> plate inference using YOLOX-Nano ONNX models."""

import argparse
import os

import cv2
import numpy as np
import onnxruntime as ort

from q_anpr_onnx_utils import COCO_VEHICLE_CLASSES, postprocess, preprocess


def make_parser():
    parser = argparse.ArgumentParser("Cascaded vehicle -> plate inference")
    parser.add_argument("--vehicle", default=os.path.join("models", "yolox_nano_vehicle.onnx"))
    parser.add_argument("--plate", default=os.path.join("models", "yolox_nano_plate.onnx"))
    parser.add_argument("--image", required=True, help="Path to input image")
    parser.add_argument("--output", default="vehicle_plate_output.jpg")
    parser.add_argument("--vehicle-conf", type=float, default=0.25)
    parser.add_argument("--plate-conf", type=float, default=0.25)
    parser.add_argument("--nms", type=float, default=0.45)
    parser.add_argument(
        "--vehicle-margin",
        type=float,
        default=0.15,
        help="Expand vehicle ROI by this fraction on each side before plate search",
    )
    parser.add_argument(
        "--vehicle-classes",
        type=int,
        nargs="+",
        default=None,
        help="COCO vehicle class ids to keep (default: car=2, motorcycle=3, bus=5, truck=7)",
    )
    return parser


def expand_box(x1, y1, x2, y2, margin, img_w, img_h):
    w = x2 - x1
    h = y2 - y1
    nx1 = max(0, int(x1 - margin * w))
    ny1 = max(0, int(y1 - margin * h))
    nx2 = min(img_w, int(x2 + margin * w))
    ny2 = min(img_h, int(y2 + margin * h))
    return nx1, ny1, nx2, ny2


def run_session(session, img, num_classes, conf, nms_thr):
    input_blob, scale = preprocess(img)
    outputs = session.run(None, {session.get_inputs()[0].name: input_blob})[0]
    dets = postprocess(outputs, num_classes=num_classes, conf_thre=conf, nms_thre=nms_thr, scale=scale)
    return dets


def main():
    args = make_parser().parse_args()
    img = cv2.imread(args.image)
    assert img is not None, f"could not read {args.image}"
    img_h, img_w = img.shape[:2]

    vehicle_session = ort.InferenceSession(
        args.vehicle, providers=["CPUExecutionProvider"]
    )
    plate_session = ort.InferenceSession(
        args.plate, providers=["CPUExecutionProvider"]
    )

    vehicle_classes = set(args.vehicle_classes) if args.vehicle_classes else COCO_VEHICLE_CLASSES
    vehicle_dets = run_session(
        vehicle_session, img, num_classes=80, conf=args.vehicle_conf, nms_thr=args.nms
    )
    vehicle_dets = [d for d in vehicle_dets if int(d[5]) in vehicle_classes]

    results = []
    for vx1, vy1, vx2, vy2, vscore, vcls in vehicle_dets:
        ex1, ey1, ex2, ey2 = expand_box(vx1, vy1, vx2, vy2, args.vehicle_margin, img_w, img_h)
        crop = img[ey1:ey2, ex1:ex2]
        if crop.size == 0:
            continue
        plate_dets = run_session(
            plate_session, crop, num_classes=1, conf=args.plate_conf, nms_thr=args.nms
        )
        plates = []
        for px1, py1, px2, py2, pscore, _ in plate_dets:
            plates.append(
                {
                    "box": [int(px1 + ex1), int(py1 + ey1), int(px2 + ex1), int(py2 + ey1)],
                    "score": float(pscore),
                }
            )
        results.append(
            {
                "vehicle_box": [int(vx1), int(vy1), int(vx2), int(vy2)],
                "vehicle_score": float(vscore),
                "vehicle_class": int(vcls),
                "plates": plates,
            }
        )

    # Draw
    for r in results:
        x1, y1, x2, y2 = r["vehicle_box"]
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            img,
            f"v:{r['vehicle_class']}:{r['vehicle_score']:.2f}",
            (x1, y1 - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
        )
        for p in r["plates"]:
            px1, py1, px2, py2 = p["box"]
            cv2.rectangle(img, (px1, py1), (px2, py2), (0, 0, 255), 2)
            cv2.putText(
                img,
                f"p:{p['score']:.2f}",
                (px1, py1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 255),
                2,
            )

    cv2.imwrite(args.output, img)
    print(f"found {len(results)} vehicles")
    for r in results:
        print(r)
    print(f"saved output to {args.output}")


if __name__ == "__main__":
    main()
