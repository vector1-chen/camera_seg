# Camera Segmentation (camera_seg)

Real-time 3D instance segmentation ROS node using YOLOv8 and SAM. This node performs 2D object detection, instance segmentation, and back-projects results to 3D point clouds.

## Dependencies

### Python Dependencies
```bash
numpy>=1.24.0
torch>=2.0.0
torchvision>=0.15.0
timm>=0.9.0
ultralytics>=8.0.0
opencv-python>=4.8.0
pillow>=10.0.0
```

### ROS Dependencies
- rospy
- std_msgs
- sensor_msgs
- cv_bridge
- message_filters
- image_transport

## Installation

### 1. Clone the Repository
```bash
cd ~/catkin_ws/src
git clone <repository-url> camera_seg
```

### 2. Install Python Dependencies
```bash
cd camera_seg
pip install -r requirement.txt
```

### 3. Download Model Files

#### YOLOv8 Model
Download YOLOv8 model:
```bash
mkdir -p model
cd model
# Download YOLOv8n (nano) model
wget https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8n.pt -O model/yolov8n.pt
# Download other YOLOv8 models
wget https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8s.pt
wget https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8m.pt
```

#### SAM-HQ Model
Download the SAM-HQ model:
- vit_b:
```bash
cd model
wget https://huggingface.co/lkeab/hq-sam/resolve/main/sam_hq_vit_b.pth
```
- vit_l:
```bash
cd model
wget https://huggingface.co/lkeab/hq-sam/resolve/main/sam_hq_vit_l.pth
```
- vit_h:
```bash
cd model
wget https://huggingface.co/lkeab/hq-sam/resolve/main/sam_hq_vit_h.pth
```

#### MobileSAM Model
Download the MobileSAM model:
```bash
cd model
wget https://huggingface.co/dhkim2810/MobileSAM/blob/main/mobile_sam.pt
```

### 4. Build the Workspace
```bash
cd ~/catkin_ws
catkin build
source devel/setup.bash
```

## Usage

### Launch the Node

#### Method 1: Using Launch Script
```bash
cd src/camera_seg
bash camera_seg_bringup.sh
```

#### Method 2: Using roslaunch
```bash
roslaunch camera_seg instance_segmentation.launch
```

## Supported Categories

This node supports 80 COCO dataset categories. For a detailed class ID reference table, see [class_id_table.md](class_id_table.md).

Common categories include:
- **People & Transportation**: person, bicycle, car, motorcycle, bus, truck
- **Animals**: bird, cat, dog, horse, sheep, cow
- **Furniture**: chair, couch, bed, dining table, toilet
- **Electronics**: tv, laptop, mouse, keyboard, cell phone
- **Daily Items**: bottle, cup, fork, knife, spoon, bowl

## Project Structure

```
camera_seg/
├── CMakeLists.txt              # CMake build configuration
├── package.xml                 # ROS package configuration
├── requirement.txt             # Python dependencies list
├── README.md                   # Project documentation
├── class_id_table.md          # YOLO class ID reference table
├── camera_seg_bringup.sh      # Quick launch script
├── launch/                     # ROS launch files
│   └── instance_segmentation.launch
├── model/                      # Model files directory
│   ├── yolov8n.pt             # YOLOv8 model (requires download)
|   └── yolov8s.pt
|   └── yolov8m.pt
│   └── sam_hq_vit_b.pth       # SAM-HQ model (requires download)
|   └── sam_hq_vit_l.pth
|   └── sam_hq_vit_h.pth
|   └── mobile_sam.pt          # MobileSAM model (requires download)
├── rviz/                       # RViz configuration files
│   └── segmentation.rviz
└── src/                        # Source code
    ├── seg_node.py            # ROS node main program
    └── segmentor.py           # Segmentor implementation
```

## Performance Optimization

### Model Selection
- **YOLOv8n**: Fastest, lower accuracy
- **YOLOv8s**: Balanced speed and accuracy
- **YOLOv8m**: Most accurate, slower speed

### SAM Model Selection
- **MobileSAM** (vit_t): Fastest speed, suitable for real-time applications
- **SAM-HQ** (vit_b): Balanced performance and quality
- **SAM-HQ** (vit_l/vit_h): Highest quality, slower speed

> Select models in launch file

## Troubleshooting

### 1. libffi.so.7 Not Found
If you encounter a `libffi.so.7` error, the launch script already includes the fix:
```bash
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libffi.so.7
```

## Maintainer

- **Name**: yuefengchen
- **Email**: haojiechen1234@gmail.com

## References

- [YOLOv8 Documentation](https://docs.ultralytics.com/)
- [Segment Anything Model (SAM)](https://github.com/facebookresearch/segment-anything)
- [MobileSAM](https://github.com/ChaoningZhang/MobileSAM)
- [SAM-HQ](https://github.com/SysCV/sam-hq)
