import json
import cv2
import numpy as np
from ultralytics import YOLO
import os

model = YOLO("yolo11m-pose.pt")

results = model.track(
    source="hp_3p30.mp4",
    persist=True,
    conf=0.3,
    iou=0.45,
    stream=True,
    device="cuda:0",
)
for result in results:
    point_detect = []
    boxes = result.boxes
    keypoints = result.keypoints.xy 
    ids = boxes.id
    frame_copy = result.orig_img.copy()

    for i, box in enumerate(boxes):
        obj_id = int(ids[i]) if ids is not None else -1
        xyxy = box.xyxy[0].cpu().numpy()  
        kpts = keypoints[i].cpu().numpy() 
        temp_kpt = {
            "id": obj_id,
            "boxes": xyxy,
            "body": {
                "wrist_left": kpts[9],
                "wrist_right": kpts[10],
                "leg_left": kpts[15],
                "leg_right": kpts[16],
            },
        }

        point_detect.append(temp_kpt)

    print(point_detect)
    detection = {
        "origin_frame": frame_copy,
        "detections": point_detect,
    }
    # test 
    from illage import Illegal
    with open("illegal_zone.json", "r") as f:
        illegal_zone = json.load(f)
    illegal_detector = Illegal(illegal_zone)


    violation_data = illegal_detector.detect(detection)
    print(violation_data)


    for v in violation_data["violations"]:
        box = v["boxes"].astype(int)
        cv2.rectangle(violation_data["origin_frame"], (box[0], box[1]), (box[2], box[3]), (0, 0, 255), 2)
        # vẽ chỉ các keypoint vi phạm
        for keypoint in v["violated_parts"].values():
            cv2.circle(violation_data["origin_frame"], tuple(np.array(keypoint).astype(int)), 5, (0, 255, 0), -1) 

    cv2.imshow("YOLOv11 Pose Tracking", violation_data["origin_frame"])
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cv2.destroyAllWindows()
