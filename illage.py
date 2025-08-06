from typing import Dict, Any
import cv2
from shapely.geometry import Point, Polygon


class Illegal:
    def __init__(self, illegal_zone: list[tuple[int, int]]):
        self.illegal_zone = illegal_zone
        self.violation_ids = []  
        self.polygon = Polygon(illegal_zone)  
    def detect(self, detection: Dict[str, Any]) -> Dict[str, Any]:
        
        """
        input detection: {
            "origin_frame": frame,
            "detections": [
                {
                    "id": int,
                    "boxes": np.ndarray,
                    "body": {
                        "wrist_left": np.ndarray,
                        "wrist_right": np.ndarray,
                        "leg_left": np.ndarray,
                        "leg_right": np.ndarray,
                    }
                }
            ]
        }
        output: {
            "origin_frame": frame,
            "violations": [
                {
                    "id": int,
                    "boxes": np.ndarray,
                    "violated_parts": {
                        "wrist_left": np.ndarray,
                        "wrist_right": np.ndarray,
                        "leg_left": np.ndarray,
                        "leg_right": np.ndarray,
                    }
                }
            ]
        }

        """
        cv2.rectangle(
            detection["origin_frame"],
            (
                int(self.illegal_zone[0][0]),
                int(self.illegal_zone[0][1]),
            ),
            (
                int(self.illegal_zone[2][0]),
                int(self.illegal_zone[2][1]),
            ),
            (255, 0, 0),
            2,
        )

        violation_data = {
            "origin_frame": detection["origin_frame"],
            "violations": [],
        }
        for obj in detection["detections"]:
            track_id = obj["id"]
            boxes = obj["boxes"]
            limb_keypoints = obj["body"]
            violated_parts = {}
            for part_name, keypoint in limb_keypoints.items():
                point = Point(keypoint)
                if self.polygon.contains(point):
                    violated_parts[part_name] = keypoint.tolist() if hasattr(keypoint, 'tolist') else keypoint
            if violated_parts:
                if track_id not in self.violation_ids:
                    self.violation_ids.append(track_id)
                violation_data["violations"].append({
                    "id": track_id,
                    "boxes": boxes,
                    "violated_parts": violated_parts
                })
        return violation_data