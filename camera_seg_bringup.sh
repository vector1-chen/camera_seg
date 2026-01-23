export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libffi.so.7

source /home/raigor/test/camera_seg/seg_ws/devel/setup.bash

roslaunch camera_seg instance_segmentation.launch
