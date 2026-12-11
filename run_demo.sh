#!/usr/bin/env bash
set -e

# عزل Conda تماماً عشان Gazebo و ROS 2 ميعلقوش
export PATH=$(echo "$PATH" | tr ':' '\n' | grep -v -E 'conda|miniconda|anaconda' | paste -sd: -)
unset CONDA_PREFIX CONDA_DEFAULT_ENV CONDA_SHLVL VIRTUAL_ENV

# قفل أي نسخة قديمة
pkill -9 -f "ign gazebo" 2>/dev/null || true
pkill -9 -f "ruby.*ign" 2>/dev/null || true
pkill -9 -f "camera_view.py" 2>/dev/null || true

source /opt/ros/humble/setup.bash
source /data/ros2/factory_cell_ws/install/setup.bash

cleanup() {
    echo -e "\n[STOP] Closing Gazebo, Camera & ROS 2 nodes..."
    kill 0 2>/dev/null || true
    pkill -9 -f "ign gazebo" 2>/dev/null || true
    pkill -9 -f "ruby.*ign" 2>/dev/null || true
}
trap cleanup INT TERM EXIT

echo "[1/3] Launching Gazebo + OV2640 Sim + YOLOv8n..."
ros2 launch fc_bringup factory.launch.py \
    world:=tabletop_factory.sdf \
    box_z_plane:=0.033 \
    roi_x_min:=-10.0 >/tmp/fc_launch.log 2>&1 &

sleep 5
echo "[2/3] Opening Live Camera Window (YOLOv8n)..."
/usr/bin/python3 /data/ros2/factory_cell_ws/testing/camera_view.py >/dev/null 2>&1 &

echo "[3/3] Waiting for Arm & Gripper controllers (arrange your windows now)..."
sleep 11

echo ">>> Starting Autonomous Sorting! <<<"
/usr/bin/python3 /data/ros2/factory_cell_ws/testing/tabletop_demo.py

while true; do
    echo ""
    read -r -p "اضغط Enter لإعادة الفرز بأماكن عشوائية جديدة (أو Ctrl+C للإغلاق): "
    /usr/bin/python3 /data/ros2/factory_cell_ws/testing/tabletop_demo.py --shuffle
done
