# Sim-to-Real 5-DOF Vision-Guided Pick & Place (ROS 2 Humble)

A modular ROS 2 Humble manipulation stack for a low-cost **5-DOF robotic arm (MG996R + PCA9685)** using a **single monocular eye-in-hand camera (ESP32-CAM / OV2640)** — designed so the simulation serves as a strict contract with real hardware (`sim:=true/false`).

---

## Key Engineering Highlights

* **Hardware-Faithful Physics:** URDF joint limits, velocities, and torques match real MG996R servo constraints using `ros2_control` position interfaces (open-loop parity with PCA9685).
* **Realistic Sensor Simulation (`ov2640_sim`):** Injects ESP32-CAM characteristics into Ignition Gazebo frames — `12 fps`, `150 ms` Wi-Fi latency queue, JPEG compression (`Q=55`), Gaussian sensor noise, and AWB/exposure drift.
* **Monocular 3D Localization (No Depth Camera):** `YOLOv8n` (FP16 on RTX 3050, `<10 ms` inference) combined with ray–plane intersection and **capture-timestamped TF** (`Time.from_msg(header.stamp)`) to eliminate latency-induced drift.
* **Fast Analytical Control:** Closed-form analytical IK (`<1 ms`) for coarse approach + **Look-then-Move Visual Servoing** (P-controller) at hover height to absorb camera latency without oscillation.
* **Drop-In Architecture:** Swap `detector:=yolo` <-> `detector:=hsv` with zero changes to motion code; full mission wrapped in a ROS 2 Action Server (`/fc/sort_object`).

---

## Repository Structure

| Package / Folder | Responsibility |
| :--- | :--- |
| `src/fc_description` | 5-DOF arm URDF/Xacro (`sim` flag switching Gazebo vs. ESP32 hardware interface) |
| `src/fc_gazebo` | `ros2_control` config (`fc_controllers.yaml`) & worlds (`factory.sdf`, `tabletop_factory.sdf`, `conveyor_factory.sdf`) |
| `src/fc_perception` | `ov2640_sim`, `yolo_detector`, `box_detector` (HSV), and `dataset_generator` |
| `src/fc_msgs` | Custom `SortObject.action` interface (goal, stage feedback, failure taxonomy, timing JSON) |
| `src/fc_mission` | Analytical IK, visual servoing, `vision_pick_place`, and `sort_action_server` |
| `src/fc_bringup` | Unified launch files (`factory.launch.py`, `sim.launch.py`) |
| `testing/` | Randomized 30-trial benchmark, tabletop & conveyor demos, live camera viewer |

---

## Benchmark Results (30 Randomized Trials)

Evaluated end-to-end via `/fc/sort_object` Action Server under full `v2` stack (`MG996R` limits + `OV2640` latency/noise + `YOLOv8n` FP16):

| Metric | Result |
| :--- | :--- |
| **Total Trials** | 30 randomized poses & yaw angles |
| **Overall Success Rate** | **28 / 30 (93.3%)** |
| **Post-Detection Success** | **28 / 28 (100%)** — zero failures in IK, servoing, grasp, or place |
| **Failure Taxonomy** | `{'detect': 2}` (edge of fixed scan pose FOV) |
| **Cycle Time (Conservative Profile)** | `avg 17.15 s` (`min 15.94 s`, `max 22.72 s`) |

**Per-Stage Timing Breakdown (Succeeded Picks):**
`scan: 2.16s` | `detect: 1.21s` | `coarse: 1.86s` | `servo: 1.55s` | `grasp: 3.08s` | `lift: 1.65s` | `place: 5.64s`

---

## Quick Start (Ubuntu 22.04 + ROS 2 Humble + Ignition Gazebo)

### 1. Build
```bash
source /opt/ros/humble/setup.bash
colcon build
source install/setup.bash
```

### 2. Run Tabletop Sorting Demo (Single Command)
```bash
./run_demo.sh
```

### 3. Launch Manually (Modular Options)
```bash
# Default world with YOLOv8n
ros2 launch fc_bringup factory.launch.py sim:=true detector:=yolo

# Send an Action goal directly
ros2 action send_goal /fc/sort_object fc_msgs/action/SortObject "{object_class: 'red_box'}" --feedback

# Run randomized benchmark (10 rounds = 30 picks)
python3 testing/benchmark_action.py 10
```

> **Note:** Trained YOLOv8n weights (`best.pt`) are loaded from `/data/models/fc/v1/weights/best.pt` by default (override via `-p model_path:=...`).

---

## Roadmap (Phase 2 — Hardware Deployment)
- [ ] Add scan sweep (`shoulder_pan` +/-0.25 rad) to eliminate fixed-FOV detection misses
- [ ] Single-source-of-truth YAML for URDF & IK kinematics + FK/IK round-trip unit test
- [ ] Hand-eye calibration & external `fc_calibration.yaml`
- [ ] Real-world image validation for YOLOv8n + encoderless grasp verification (visual / INA219 current sensing)
- [ ] ESP32-WROOM-32 + PCA9685 UDP hardware bridge (`sim:=false`) with watchdog & E-stop
