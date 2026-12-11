import math
import os
import random
import re
import shutil
import subprocess
import time

import cv2
import numpy as np
import rclpy
from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory
from rclpy.action import ActionClient
from rclpy.node import Node
from sensor_msgs.msg import Image
from trajectory_msgs.msg import JointTrajectoryPoint

CLASSES = ['red_box', 'green_box', 'blue_box']
COLOR_RANGES = {
    'red_box':   [((0, 50, 40), (12, 255, 255)), ((165, 50, 40), (180, 255, 255))],
    'green_box': [((35, 50, 40), (85, 255, 255))],
    'blue_box':  [((95, 50, 40), (135, 255, 255))],
}
COLORS_BGR = [(0, 0, 255), (0, 220, 0), (255, 120, 0)]

ARM_JOINTS = [
    'shoulder_pan_joint',
    'shoulder_lift_joint',
    'elbow_joint',
    'wrist_pitch_joint',
    'wrist_roll_joint',
]


class DatasetGenerator(Node):
    def __init__(self):
        super().__init__('fc_dataset_generator')
        self.declare_parameter('out_dir', '/data/datasets/fc_v1')
        self.declare_parameter('samples', 600)
        self.declare_parameter('val_ratio', 0.15)
        self.declare_parameter('min_area', 60.0)

        self.out_dir = str(self.get_parameter('out_dir').value)
        self.samples = int(self.get_parameter('samples').value)
        self.val_ratio = float(self.get_parameter('val_ratio').value)
        self.min_area = float(self.get_parameter('min_area').value)

        self.latest_bgr = None
        self.frame_count = 0
        self.rng = np.random.default_rng()

        self.arm_ac = ActionClient(self, FollowJointTrajectory, '/arm_controller/follow_joint_trajectory')
        self.create_subscription(Image, '/fc_cam/image', self.image_cb, 10)

        for sub in ['images/train', 'images/val', 'labels/train', 'labels/val', 'debug_previews']:
            os.makedirs(os.path.join(self.out_dir, sub), exist_ok=True)

        # اكتشاف اسم العالم وأداة Gazebo تلقائياً
        self.gz_cli = 'ign' if shutil.which('ign') else 'gz'
        srv_list = subprocess.check_output([self.gz_cli, 'service', '-l'], text=True)
        m_vec = re.search(r'(/world/[^/\s]+/set_pose_vector)', srv_list)
        m_one = re.search(r'(/world/[^/\s]+/set_pose)\b', srv_list)
        self.pose_vec_srv = m_vec.group(1) if m_vec else None
        self.pose_one_srv = m_one.group(1) if m_one else None

        self.get_logger().info(
            f'DatasetGenerator (Pixel-Exact) | out={self.out_dir} | samples={self.samples} '
            f'| service={self.pose_vec_srv or self.pose_one_srv}'
        )

    def image_cb(self, msg: Image):
        arr = np.frombuffer(msg.data, dtype=np.uint8).reshape((msg.height, msg.width, 3))
        self.latest_bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR) if msg.encoding == 'rgb8' else arr.copy()
        self.frame_count += 1

    def wait_new_frames(self, n_frames: int = 3, timeout: float = 4.0):
        target = self.frame_count + n_frames
        t0 = time.monotonic()
        while self.frame_count < target and (time.monotonic() - t0) < timeout:
            rclpy.spin_once(self, timeout_sec=0.02)

    def move_arm(self, positions, sec: float = 0.8):
        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = ARM_JOINTS
        pt = JointTrajectoryPoint()
        pt.positions = [float(p) for p in positions]
        pt.time_from_start = Duration(sec=int(sec), nanosec=int((sec % 1.0) * 1e9))
        goal.trajectory.points = [pt]

        fut = self.arm_ac.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, fut, timeout_sec=5.0)
        handle = fut.result()
        if handle and handle.accepted:
            res = handle.get_result_async()
            rclpy.spin_until_future_complete(self, res, timeout_sec=sec + 3.0)

    def set_boxes_poses(self, poses: dict):
        if self.pose_vec_srv:
            parts = []
            for name, (x, y, z, yaw) in poses.items():
                qz, qw = math.sin(yaw / 2.0), math.cos(yaw / 2.0)
                parts.append(
                    f'pose {{ name: "{name}" position {{ x: {x:.4f} y: {y:.4f} z: {z:.4f} }} '
                    f'orientation {{ z: {qz:.5f} w: {qw:.5f} }} }}'
                )
            subprocess.run(
                [
                    self.gz_cli, 'service', '-s', self.pose_vec_srv,
                    '--reqtype', 'ignition.msgs.Pose_V', '--reptype', 'ignition.msgs.Boolean',
                    '--timeout', '1500', '--req', ' '.join(parts),
                ],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False,
            )
        elif self.pose_one_srv:
            for name, (x, y, z, yaw) in poses.items():
                qz, qw = math.sin(yaw / 2.0), math.cos(yaw / 2.0)
                req = (
                    f'name: "{name}", position: {{x: {x:.4f}, y: {y:.4f}, z: {z:.4f}}}, '
                    f'orientation: {{z: {qz:.5f}, w: {qw:.5f}}}'
                )
                subprocess.run(
                    [
                        self.gz_cli, 'service', '-s', self.pose_one_srv,
                        '--reqtype', 'ignition.msgs.Pose', '--reptype', 'ignition.msgs.Boolean',
                        '--timeout', '1500', '--req', req,
                    ],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False,
                )

    def random_non_overlapping_poses(self) -> dict:
        poses = {}
        placed = []
        for name in CLASSES:
            for _ in range(50):
                x = random.uniform(0.16, 0.36)
                y = random.uniform(-0.17, 0.17)
                if all(math.hypot(x - px, y - py) >= 0.085 for px, py in placed):
                    poses[name] = (x, y, 0.025, random.uniform(-math.pi, math.pi))
                    placed.append((x, y))
                    break
        return poses

    def extract_pixel_labels(self, clean_bgr: np.ndarray):
        """استخراج المربعات مباشرة من البيكسلات النظيفة بدقة 100%"""
        h_img, w_img = clean_bgr.shape[:2]
        hsv = cv2.cvtColor(clean_bgr, cv2.COLOR_BGR2HSV)
        kernel = np.ones((3, 3), np.uint8)
        boxes = []

        for cls_id, name in enumerate(CLASSES):
            mask = np.zeros((h_img, w_img), dtype=np.uint8)
            for lo, hi in COLOR_RANGES[name]:
                mask = cv2.bitwise_or(mask, cv2.inRange(hsv, np.array(lo), np.array(hi)))
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                continue
            c = max(contours, key=cv2.contourArea)
            if cv2.contourArea(c) < self.min_area:
                continue
            x, y, w, h = cv2.boundingRect(c)
            if w < 10 or h < 10:
                continue
            boxes.append((cls_id, x, y, x + w, y + h))
        return boxes

    def augment_ov2640(self, bgr: np.ndarray) -> np.ndarray:
        """محاكاة ظروف إضاءة ونويز وضغط OV2640 عشوائية للتدريب"""
        img = bgr.astype(np.float32)

        # تغيير إضاءة وتباين وتوازن أبيض عشوائي
        alpha = random.uniform(0.65, 1.35)
        beta = random.uniform(-25.0, 25.0)
        wb = np.array([
            random.uniform(0.85, 1.15),
            random.uniform(0.90, 1.10),
            random.uniform(0.85, 1.15),
        ], dtype=np.float32)
        img = np.clip(img * alpha * wb + beta, 0, 255)

        # نويز حساس
        std = random.uniform(2.0, 12.0)
        img = np.clip(img + self.rng.normal(0.0, std, img.shape), 0, 255).astype(np.uint8)

        # تغويش خفيف في 30% من الصور
        if random.random() < 0.30:
            img = cv2.GaussianBlur(img, (3, 3), 0)

        # ضغط JPEG
        q = random.randint(40, 85)
        ok, enc = cv2.imencode('.jpg', img, [int(cv2.IMWRITE_JPEG_QUALITY), q])
        return cv2.imdecode(enc, cv2.IMREAD_COLOR) if ok else img

    def write_data_yaml(self):
        yaml_path = os.path.join(self.out_dir, 'data.yaml')
        lines = [
            f'path: {self.out_dir}',
            'train: images/train',
            'val: images/val',
            '',
            'names:',
        ] + [f'  {i}: {n}' for i, n in enumerate(CLASSES)]
        with open(yaml_path, 'w') as f:
            f.write('\n'.join(lines) + '\n')

    def run(self):
        self.arm_ac.wait_for_server()
        while self.latest_bgr is None:
            rclpy.spin_once(self, timeout_sec=0.1)

        self.write_data_yaml()
        saved = 0
        t0 = time.monotonic()

        while saved < self.samples:
            # تنويع ارتفاع وزاوية الذراع كل 5 صور (كلها جوه حدود MG996R)
            if saved % 5 == 0:
                scan_pose = [
                    random.uniform(-0.35, 0.35),
                    random.uniform(0.05, 0.38),
                    random.uniform(0.70, 1.30),
                    random.uniform(1.30, 1.85),
                    random.uniform(-0.45, 0.45),
                ]
                self.move_arm(scan_pose, sec=0.75)
                self.wait_new_frames(3)

            self.set_boxes_poses(self.random_non_overlapping_poses())
            self.wait_new_frames(3)

            clean = self.latest_bgr.copy()
            h_img, w_img = clean.shape[:2]
            boxes = self.extract_pixel_labels(clean)
            if not boxes:
                continue

            # 80% صور بظروف OV2640 و 20% نضيفة
            out_img = self.augment_ov2640(clean) if random.random() < 0.80 else clean

            label_lines = []
            preview = out_img.copy() if saved < 12 else None
            for cls_id, x1, y1, x2, y2 in boxes:
                xc = ((x1 + x2) / 2.0) / w_img
                yc = ((y1 + y2) / 2.0) / h_img
                wn = (x2 - x1) / w_img
                hn = (y2 - y1) / h_img
                label_lines.append(f'{cls_id} {xc:.6f} {yc:.6f} {wn:.6f} {hn:.6f}')
                if preview is not None:
                    cv2.rectangle(preview, (x1, y1), (x2, y2), COLORS_BGR[cls_id], 2)
                    cv2.putText(preview, CLASSES[cls_id], (x1, max(15, y1 - 5)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLORS_BGR[cls_id], 2)

            split = 'val' if random.random() < self.val_ratio else 'train'
            stem = f'frame_{saved:05d}'
            cv2.imwrite(os.path.join(self.out_dir, 'images', split, f'{stem}.jpg'), out_img)
            with open(os.path.join(self.out_dir, 'labels', split, f'{stem}.txt'), 'w') as f:
                f.write('\n'.join(label_lines) + '\n')

            if preview is not None:
                cv2.imwrite(os.path.join(self.out_dir, 'debug_previews', f'{stem}.jpg'), preview)

            saved += 1
            if saved % 25 == 0 or saved == self.samples:
                rate = saved / max(time.monotonic() - t0, 1e-3)
                eta = (self.samples - saved) / max(rate, 1e-3)
                self.get_logger().info(f'Saved {saved}/{self.samples} ({rate:.1f} img/s | ETA: {eta:.0f}s)')

        self.get_logger().info(f'DONE! {saved} pixel-exact labeled images saved in {self.out_dir}')


def main():
    rclpy.init()
    node = DatasetGenerator()
    try:
        node.run()
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
