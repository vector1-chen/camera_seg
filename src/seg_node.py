#!/usr/bin/env python3
"""
ROS 1 Noetic 3D Instance Segmentation Node

Uses YOLOv8 for detection and SAM-HQ for segmentation,
with vectorized depth-to-pointcloud conversion.
"""

import os
import sys

# Add current directory to Python path for module imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import colorsys
import threading
from typing import List, Optional, Tuple

import cv2
import numpy as np
import rospy
from cv_bridge import CvBridge
from message_filters import ApproximateTimeSynchronizer, Subscriber
from sensor_msgs.msg import CameraInfo, Image, PointCloud2, PointField
from std_msgs.msg import Header

from segmentor import Detection, YOLOv8Detector, SAMSegmenter


def generate_color_palette(num_colors: int = 80) -> List[Tuple[int, int, int]]:
    """
    Generate a color palette with distinct colors for visualization.
    
    Args:
        num_colors: Number of distinct colors to generate
        
    Returns:
        List of (R, G, B) tuples
    """
    colors = []
    for i in range(num_colors):
        hue = i / num_colors
        saturation = 0.9
        value = 0.9
        rgb = colorsys.hsv_to_rgb(hue, saturation, value)
        colors.append((int(rgb[0] * 255), int(rgb[1] * 255), int(rgb[2] * 255)))
    return colors


# Global color palette for class visualization
COLOR_PALETTE = generate_color_palette(80)

# COCO class names
CLASS_NAMES = [
    'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat',
    'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat',
    'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack',
    'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball',
    'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket',
    'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple',
    'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair',
    'couch', 'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse',
    'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink', 'refrigerator',
    'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush'
]

class DepthToPointCloud:
    """Vectorized depth to point cloud converter using NumPy."""

    def __init__(self, depth_scale: float = 0.001, min_depth: float = 0.1, max_depth: float = 10.0):
        self.depth_scale = depth_scale
        self.min_depth = min_depth
        self.max_depth = max_depth
        self.fx: Optional[float] = None
        self.fy: Optional[float] = None
        self.cx: Optional[float] = None
        self.cy: Optional[float] = None
        self.u_grid: Optional[np.ndarray] = None
        self.v_grid: Optional[np.ndarray] = None
        self._lock = threading.Lock()

    def set_camera_info(self, camera_info: CameraInfo) -> None:
        """Extract camera intrinsics from CameraInfo message."""
        with self._lock:
            K = np.array(camera_info.K).reshape(3, 3)
            self.fx = K[0, 0]
            self.fy = K[1, 1]
            self.cx = K[0, 2]
            self.cy = K[1, 2]

            # Pre-compute pixel coordinate grids
            height = camera_info.height
            width = camera_info.width
            u = np.arange(width, dtype=np.float32)
            v = np.arange(height, dtype=np.float32)
            self.u_grid, self.v_grid = np.meshgrid(u, v)

    def is_initialized(self) -> bool:
        """Check if camera intrinsics are set."""
        return self.fx is not None

    def backproject(self, depth_image: np.ndarray, mask: np.ndarray,
                    rgb_image: np.ndarray) -> np.ndarray:
        """
        Back-project masked depth pixels to 3D points.

        Args:
            depth_image: Depth image (H, W) in raw sensor units
            mask: Binary mask (H, W) indicating pixels to back-project
            rgb_image: RGB image (H, W, 3)

        Returns:
            Nx6 array of points (x, y, z, r, g, b)
        """
        with self._lock:
            if not self.is_initialized():
                return np.empty((0, 6), dtype=np.float32)

            # Convert depth to meters
            depth_m = depth_image.astype(np.float32) * self.depth_scale

            # Create valid mask: within depth range and mask is set
            valid = (mask > 0) & (depth_m > self.min_depth) & (depth_m < self.max_depth)

            if not np.any(valid):
                return np.empty((0, 6), dtype=np.float32)

            # Extract valid pixels
            z = depth_m[valid]
            u = self.u_grid[valid]
            v = self.v_grid[valid]

            # Vectorized back-projection
            x = (u - self.cx) * z / self.fx
            y = (v - self.cy) * z / self.fy

            # Extract RGB values
            r = rgb_image[valid, 0].astype(np.float32)
            g = rgb_image[valid, 1].astype(np.float32)
            b = rgb_image[valid, 2].astype(np.float32)

            # Stack into Nx6 array
            points = np.column_stack([x, y, z, r, g, b])
            return points.astype(np.float32)

class InstanceSegmentationNode:
    """Main ROS node for 3D instance segmentation."""

    def __init__(self):
        rospy.init_node("instance_segmentation_node")

        # Load parameters
        self.yolo_model_path = rospy.get_param("~yolo_model_path")
        self.sam_model_path = rospy.get_param("~sam_model_path")
        self.sam_model_name = rospy.get_param("~sam_model_name", "mobile_sam")
        self.sam_model_type = rospy.get_param("~sam_model_type", "vit_t")
        self.conf_threshold = rospy.get_param("~confidence_threshold", 0.3)
        self.nms_threshold = rospy.get_param("~nms_threshold", 0.45)
        self.depth_scale = rospy.get_param("~depth_scale", 0.001)
        self.min_depth = rospy.get_param("~min_depth", 0.1)
        self.max_depth = rospy.get_param("~max_depth", 10.0)
        self.device = rospy.get_param("~device", "cuda")
        self.queue_size = rospy.get_param("~queue_size", 1)
        
        # Visualization parameters
        self.enable_visualization = rospy.get_param("~enable_visualization", True)
        self.mask_alpha = rospy.get_param("~mask_alpha", 0.5)  # Transparency for mask overlay

        # Topic names
        self.color_topic = rospy.get_param("~color_topic", "/camera/color/image_raw")
        self.depth_topic = rospy.get_param("~depth_topic", "/camera/aligned_depth_to_color/image_raw")
        self.camera_info_topic = rospy.get_param("~camera_info_topic", "/camera/color/camera_info")
        self.output_topic = rospy.get_param("~output_topic", "/segmented_pointcloud")
        self.viz_image_topic = rospy.get_param("~viz_image_topic", "/segmentation_viz/image")
        self.viz_pc_topic = rospy.get_param("~viz_pc_topic", "/segmentation_viz/pointcloud")

        # Initialize components
        self.bridge = CvBridge()
        self.depth_to_pc = DepthToPointCloud(
            depth_scale=self.depth_scale,
            min_depth=self.min_depth,
            max_depth=self.max_depth
        )
        self.detector = YOLOv8Detector(
            model_path=self.yolo_model_path,
            conf_threshold=self.conf_threshold,
            nms_threshold=self.nms_threshold,
            device=self.device
        )
        self.segmenter = SAMSegmenter(
            model_path=self.sam_model_path,
            model_type=self.sam_model_type,
            model_name=self.sam_model_name,
            device=self.device
        )

        # Publishers
        self.pc_pub = rospy.Publisher(
            self.output_topic,
            PointCloud2,
            queue_size=self.queue_size
        )
        
        # Visualization publishers
        self.viz_image_pub = rospy.Publisher(
            self.viz_image_topic,
            Image,
            queue_size=self.queue_size
        )
        self.viz_pc_pub = rospy.Publisher(
            self.viz_pc_topic,
            PointCloud2,
            queue_size=self.queue_size
        )

        # Synchronized subscribers
        self.color_sub = Subscriber(self.color_topic, Image)
        self.depth_sub = Subscriber(self.depth_topic, Image)
        self.camera_info_sub = Subscriber(self.camera_info_topic, CameraInfo)

        self.sync = ApproximateTimeSynchronizer(
            [self.color_sub, self.depth_sub, self.camera_info_sub],
            queue_size=self.queue_size,
            slop=0.1
        )
        self.sync.registerCallback(self.synchronized_callback)

        rospy.loginfo("Instance segmentation node initialized")
        rospy.loginfo(f"Subscribing to: {self.color_topic}, {self.depth_topic}, {self.camera_info_topic}")
        rospy.loginfo(f"Publishing to: {self.output_topic}")
        if self.enable_visualization:
            rospy.loginfo(f"Visualization enabled - Image: {self.viz_image_topic}, PointCloud: {self.viz_pc_topic}")

    def synchronized_callback(self, color_msg: Image, depth_msg: Image,
                               camera_info_msg: CameraInfo) -> None:
        """Process synchronized RGB-D and camera info messages."""
        try:
            # Update camera intrinsics
            self.depth_to_pc.set_camera_info(camera_info_msg)

            # Convert ROS images to OpenCV
            color_image = self.bridge.imgmsg_to_cv2(color_msg, "rgb8")
            depth_image = self.bridge.imgmsg_to_cv2(depth_msg, desired_encoding="passthrough")

            # Ensure depth is 16-bit or convert
            if depth_image.dtype != np.uint16:
                if depth_image.dtype == np.float32:
                    depth_image = (depth_image * 1000).astype(np.uint16)

            # Run detection
            bgr_image = cv2.cvtColor(color_image, cv2.COLOR_RGB2BGR)
            detections = self.detector.detect(bgr_image)

            if not detections:
                # Publish empty point cloud
                self.publish_pointcloud(np.empty((0, 8), dtype=np.float32), color_msg.header)
                return

            # Run segmentation
            masks = self.segmenter.segment(color_image, detections)

            # Back-project each instance to 3D
            all_points = []
            for det, mask in zip(detections, masks):
                points = self.depth_to_pc.backproject(depth_image, mask, color_image)
                if points.shape[0] > 0:
                    # Add class_id and confidence columns
                    n_points = points.shape[0]
                    class_ids = np.full((n_points, 1), det.class_id, dtype=np.float32)
                    confidences = np.full((n_points, 1), det.confidence, dtype=np.float32)
                    points_with_meta = np.hstack([points, class_ids, confidences])
                    all_points.append(points_with_meta)

            if all_points:
                combined_points = np.vstack(all_points)
            else:
                combined_points = np.empty((0, 8), dtype=np.float32)

            # Publish point cloud
            self.publish_pointcloud(combined_points, color_msg.header)
            
            # Publish visualizations
            if self.enable_visualization:
                # Visualize segmentation overlay on image
                viz_image = self.create_segmentation_overlay(color_image, masks, detections)
                self.publish_viz_image(viz_image, color_msg.header)
                
                # Visualize point cloud colored by class_id
                self.publish_viz_pointcloud(combined_points, color_msg.header)

        except Exception as e:
            rospy.logerr(f"Error in synchronized callback: {e}")

    def publish_pointcloud(self, points: np.ndarray, header: Header) -> None:
        """
        Publish points as PointCloud2 message.

        Args:
            points: Nx8 array (x, y, z, r, g, b, class_id, confidence)
            header: ROS message header
        """
        # Define point fields
        fields = [
            PointField('x', 0, PointField.FLOAT32, 1),
            PointField('y', 4, PointField.FLOAT32, 1),
            PointField('z', 8, PointField.FLOAT32, 1),
            PointField('rgb', 12, PointField.UINT32, 1),
            PointField('class_id', 16, PointField.FLOAT32, 1),
            PointField('confidence', 20, PointField.FLOAT32, 1),
        ]
        point_step = 24

        if points.shape[0] == 0:
            # Empty point cloud
            pc_msg = PointCloud2()
            pc_msg.header = header
            pc_msg.height = 1
            pc_msg.width = 0
            pc_msg.fields = fields
            pc_msg.is_bigendian = False
            pc_msg.point_step = point_step
            pc_msg.row_step = 0
            pc_msg.data = b''
            pc_msg.is_dense = True
            self.pc_pub.publish(pc_msg)
            return

        # Pack RGB into uint32
        r = points[:, 3].astype(np.uint32)
        g = points[:, 4].astype(np.uint32)
        b = points[:, 5].astype(np.uint32)
        rgb_packed = (r << 16) | (g << 8) | b

        # Create structured array for point cloud data
        n_points = points.shape[0]
        cloud_data = np.zeros(n_points, dtype=[
            ('x', np.float32),
            ('y', np.float32),
            ('z', np.float32),
            ('rgb', np.uint32),
            ('class_id', np.float32),
            ('confidence', np.float32),
        ])

        cloud_data['x'] = points[:, 0]
        cloud_data['y'] = points[:, 1]
        cloud_data['z'] = points[:, 2]
        cloud_data['rgb'] = rgb_packed
        cloud_data['class_id'] = points[:, 6]
        cloud_data['confidence'] = points[:, 7]

        # Create PointCloud2 message
        pc_msg = PointCloud2()
        pc_msg.header = header
        pc_msg.height = 1
        pc_msg.width = n_points
        pc_msg.fields = fields
        pc_msg.is_bigendian = False
        pc_msg.point_step = point_step
        pc_msg.row_step = point_step * n_points
        pc_msg.data = cloud_data.tobytes()
        pc_msg.is_dense = True

        self.pc_pub.publish(pc_msg)

    def create_segmentation_overlay(self, image: np.ndarray, masks: List[np.ndarray],
                                     detections: List[Detection]) -> np.ndarray:
        """
        Create visualization image with transparent mask overlays.
        
        Args:
            image: RGB image (H, W, 3)
            masks: List of binary masks (H, W)
            detections: List of Detection objects
            
        Returns:
            Visualization image with overlays (H, W, 3)
        """
        viz_image = image.copy()
        overlay = image.copy()
        
        for mask, det in zip(masks, detections):
            # Get color for this class
            color = COLOR_PALETTE[det.class_id % len(COLOR_PALETTE)]
            
            # Create colored mask overlay
            colored_mask = np.zeros_like(image)
            colored_mask[mask > 0] = color
            
            # Blend with overlay
            overlay[mask > 0] = colored_mask[mask > 0]
            
            # Draw bounding box
            x1, y1, x2, y2 = det.bbox.astype(int)
            cv2.rectangle(viz_image, (x1, y1), (x2, y2), color, 2)
            
            # Draw label with class name and confidence
            class_name = CLASS_NAMES[det.class_id] if det.class_id < len(CLASS_NAMES) else f"Class_{det.class_id}"
            label = f"{class_name}: {det.confidence:.2f}"
            label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(viz_image, (x1, y1 - label_size[1] - 5), 
                         (x1 + label_size[0], y1), color, -1)
            cv2.putText(viz_image, label, (x1, y1 - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        
        # Blend original with overlay using alpha
        viz_image = cv2.addWeighted(viz_image, 1 - self.mask_alpha, overlay, self.mask_alpha, 0)
        
        return viz_image

    def publish_viz_image(self, image: np.ndarray, header: Header) -> None:
        """
        Publish visualization image.
        
        Args:
            image: RGB visualization image (H, W, 3)
            header: ROS message header
        """
        try:
            img_msg = self.bridge.cv2_to_imgmsg(image, encoding="rgb8")
            img_msg.header = header
            self.viz_image_pub.publish(img_msg)
        except Exception as e:
            rospy.logerr(f"Error publishing visualization image: {e}")

    def publish_viz_pointcloud(self, points: np.ndarray, header: Header) -> None:
        """
        Publish visualization point cloud colored by class_id.
        
        Args:
            points: Nx8 array (x, y, z, r, g, b, class_id, confidence)
            header: ROS message header
        """
        # Define point fields (xyz + rgb only for visualization)
        fields = [
            PointField('x', 0, PointField.FLOAT32, 1),
            PointField('y', 4, PointField.FLOAT32, 1),
            PointField('z', 8, PointField.FLOAT32, 1),
            PointField('rgb', 12, PointField.UINT32, 1),
        ]
        point_step = 16

        if points.shape[0] == 0:
            # Empty point cloud
            pc_msg = PointCloud2()
            pc_msg.header = header
            pc_msg.height = 1
            pc_msg.width = 0
            pc_msg.fields = fields
            pc_msg.is_bigendian = False
            pc_msg.point_step = point_step
            pc_msg.row_step = 0
            pc_msg.data = b''
            pc_msg.is_dense = True
            self.viz_pc_pub.publish(pc_msg)
            return

        # Color points by class_id using the color palette (vectorized)
        class_ids = points[:, 6].astype(int) % len(COLOR_PALETTE)
        n_points = points.shape[0]
        
        # Convert palette to numpy array for vectorized indexing
        palette_array = np.array(COLOR_PALETTE, dtype=np.uint32)
        
        r = palette_array[class_ids, 0]
        g = palette_array[class_ids, 1]
        b = palette_array[class_ids, 2]
        
        rgb_packed = (r << 16) | (g << 8) | b

        # Create structured array for point cloud data
        cloud_data = np.zeros(n_points, dtype=[
            ('x', np.float32),
            ('y', np.float32),
            ('z', np.float32),
            ('rgb', np.uint32),
        ])

        cloud_data['x'] = points[:, 0]
        cloud_data['y'] = points[:, 1]
        cloud_data['z'] = points[:, 2]
        cloud_data['rgb'] = rgb_packed

        # Create PointCloud2 message
        pc_msg = PointCloud2()
        pc_msg.header = header
        pc_msg.height = 1
        pc_msg.width = n_points
        pc_msg.fields = fields
        pc_msg.is_bigendian = False
        pc_msg.point_step = point_step
        pc_msg.row_step = point_step * n_points
        pc_msg.data = cloud_data.tobytes()
        pc_msg.is_dense = True

        self.viz_pc_pub.publish(pc_msg)

    def run(self) -> None:
        """Run the node."""
        rospy.spin()


def main():
    try:
        node = InstanceSegmentationNode()
        node.run()
    except rospy.ROSInterruptException:
        pass


if __name__ == "__main__":
    main()
