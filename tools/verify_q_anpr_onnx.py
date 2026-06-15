#!/usr/bin/env python3
# -*- coding:utf-8 -*-
"""Verify YOLOX-Nano ANPR ONNX models on a sample image."""

import argparse
import os

import cv2
import numpy as np
import onnxruntime as ort

from q_anpr_onnx_utils import postprocess


def make_parser():
    parser = argparse.ArgumentParser("Verify YOLOX-Nano ANPR ONNX models")
    parser.add_argument("--vehicle", default=os.path.join("models", "yolox_nano_vehicle.onnx"))
    parser.add_argument("--plate", default=os.path.join("models", "yolox_nano_plate.onnx"))
    parser.add_argument("--image", required=True, help="Path to test image")
    parser.add_argument("--output", default="verify_output.jpg")
    parser.add_argument("--vehicle-conf", type=float, default=0.25)
    parser.add_argument("--plate-conf", type=float, default=0.25)
    parser.add_argument("--nms", type=float, default=0.45)
    return parser


def run_model(session, img, num_classes, conf, nms_thr):
    from q_anpr_onnx_utils import preprocess

    input_blob, scale = preprocess(img)
    outputs = session.run(None, {session.get_inputs()[0].name: input_blob})[0]
    dets = postprocess(outputs, num_classes=num_classes, conf_thre=conf, nms_thre=nms_thr, scale=scale)
    return dets


def main():
    args = make_parser().parse_args()
    img = cv2.imread(args.image)
    assert img is not None, f"could not read {args.image}"

    vehicle_session = ort.InferenceSession(
        args.vehicle, providers=["CPUExecutionProvider"]
    )
    plate_session = ort.InferenceSession(
        args.plate, providers=["CPUExecutionProvider"]
    )

    v_out = vehicle_session.run(
        None, {vehicle_session.get_inputs()[0].name: np.zeros((1, 3, 640, 640), dtype=np.float32)}
    )[0]
    p_out = plate_session.run(
        None, {plate_session.get_inputs()[0].name: np.zeros((1, 3, 640, 640), dtype=np.float32)}
    )[0]
    print(f"vehicle output shape: {v_out.shape}")
    print(f"plate output shape: {p_out.shape}")

    vehicle_dets = run_model(vehicle_session, img, num_classes=80, conf=args.vehicle_conf, nms_thr=args.nms)
    plate_dets = run_model(plate_session, img, num_classes=1, conf=args.plate_conf, nms_thr=args.nms)

    print(f"vehicles detected: {len(vehicle_dets)}")
    print(f"plates detected: {len(plate_dets)}")

    for x1, y1, x2, y2, score, cls_id in vehicle_dets[:10]:
        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
        cv2.putText(
            img,
            f"v:{cls_id}:{score:.2f}",
            (int(x1), int(y1) - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            1,
        )

    for x1, y1, x2, y2, score, cls_id in plate_dets[:10]:
        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 2)
        cv2.putText(
            img,
            f"p:{score:.2f}",
            (int(x1), int(y1) - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 255),
            1,
        )

    cv2.imwrite(args.output, img)
    print(f"saved visualization to {args.output}")


if __name__ == "__main__":
    main()
