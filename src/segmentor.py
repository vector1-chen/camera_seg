#!/usr/bin/env python3
"""
Segmentor Module

Contains YOLOv8 detector and MobileSAM segmenter classes
for 2D instance detection and segmentation.
"""

import argparse
import colorsys
import threading
from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np
import rospy
from ultralytics import YOLO


@dataclass
class Detection:
    """Represents a single detection result."""
    bbox: np.ndarray  # [x1, y1, x2, y2]
    class_id: int
    confidence: float


class YOLOv8Detector:
    """YOLOv8 object detector wrapper."""

    def __init__(self, model_path: str, conf_threshold: float = 0.3,
                 nms_threshold: float = 0.45, device: str = "cuda"):
        self.conf_threshold = conf_threshold
        self.nms_threshold = nms_threshold
        self.device = device
        self._lock = threading.Lock()

        rospy.loginfo(f"Loading YOLOv8 model from {model_path}")
        self.model = YOLO(model_path)
        self.model.to(device)
        rospy.loginfo("YOLOv8 model loaded successfully")

    def detect(self, image: np.ndarray) -> List[Detection]:
        """
        Run detection on an image.

        Args:
            image: BGR image (H, W, 3)

        Returns:
            List of Detection objects
        """
        with self._lock:
            results = self.model(
                image,
                conf=self.conf_threshold,
                iou=self.nms_threshold,
                verbose=False
            )

            detections = []
            for result in results:
                if result.boxes is None:
                    continue

                boxes = result.boxes.xyxy.cpu().numpy()
                confidences = result.boxes.conf.cpu().numpy()
                class_ids = result.boxes.cls.cpu().numpy().astype(int)

                for bbox, conf, cls_id in zip(boxes, confidences, class_ids):
                    detections.append(Detection(
                        bbox=bbox,
                        class_id=cls_id,
                        confidence=float(conf)
                    ))

            return detections


class SAMSegmenter:
    """Universal SAM segmentation wrapper supporting MobileSAM, SAM-HQ, and SAM."""

    def __init__(self, model_path: str, model_type: str = "vit_b", 
                 model_name: str = "sam_hq", device: str = "cuda"):
        """
        Args:
            model_path: Path to model weight file
            model_type: 'vit_t' (MobileSAM), 'vit_b', 'vit_l', or 'vit_h' (SAM-HQ/SAM)
            model_name: 'mobile_sam', 'sam_hq', or 'sam' to select the model variant
            device: 'cuda' or 'cpu'
        """
        self.device = device
        self.model_name = model_name
        self._lock = threading.Lock()

        # Dynamically import the appropriate SAM library
        rospy.loginfo(f"Loading {model_name} model from {model_path}")
        
        if model_name == "mobile_sam":
            try:
                from mobile_sam import SamPredictor, sam_model_registry
                rospy.loginfo("Using MobileSAM")
            except ImportError:
                rospy.logwarn("mobile_sam not found, falling back to segment_anything")
                from segment_anything import SamPredictor, sam_model_registry
        elif model_name == "sam_hq":
            try:
                from segment_anything_hq import SamPredictor, sam_model_registry
                rospy.loginfo("Using SAM-HQ")
            except ImportError:
                rospy.logwarn("segment_anything_hq not found, falling back to segment_anything")
                from segment_anything import SamPredictor, sam_model_registry
        else:  # sam or default
            from segment_anything import SamPredictor, sam_model_registry
            rospy.loginfo("Using original SAM")
        
        sam = sam_model_registry[model_type](checkpoint=model_path)
        sam.to(device)
        self.predictor = SamPredictor(sam)
        rospy.loginfo(f"{model_name} model loaded successfully")
    def segment(self, image: np.ndarray, detections: List[Detection]) -> List[np.ndarray]:
        """
        Generate instance masks from bounding box prompts.

        Args:
            image: RGB image (H, W, 3)
            detections: List of Detection objects with bounding boxes

        Returns:
            List of binary masks (H, W) for each detection
        """
        with self._lock:
            if not detections:
                return []

            # Set image for SAM predictor
            self.predictor.set_image(image)

            masks = []
            for det in detections:
                # Use bounding box as prompt
                bbox = det.bbox  # [x1, y1, x2, y2]

                mask, _, _ = self.predictor.predict(
                    point_coords=None,
                    point_labels=None,
                    box=bbox,
                    multimask_output=False
                )

                # mask shape is (1, H, W), squeeze to (H, W)
                masks.append(mask[0].astype(np.uint8))

            return masks
