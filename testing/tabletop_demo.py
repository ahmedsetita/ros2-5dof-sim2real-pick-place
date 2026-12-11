import json
import math
import random
import shutil
import statistics
import subprocess
import sys
import time

import rclpy
from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory, GripperCommand
from rclpy.action import ActionClient
from rclpy.node import Node
from std_msgs.msg import String
from trajectory_msgs.msg import JointTrajectoryPoint

from fc_mission.vision_pick_place import ARM_JOINTS, ik_top_down
SCAN_POSE = [0.0, 0.22, 0.85, 1.55, 0.0]

PAD_TOP_Z = 0.008
GRASP_Z = PAD_TOP_Z + 0.024      # 0.032 m فوق اللوحة البيج
HOVER_Z = 0.100
PLACE_Z = 0.030
GRIP_CLOSE_CMD = 0.028

TABLE_BINS = {
    'red_box':   (0.215, -0.225),
    'green_box': (0.125, -0.225),
    'blue_box':  (0.035, -0.225),
}


def reset_boxes_random():
    """يرجّع الـ 3 مكعبات بأماكن عشوائية جديدة على اللوحة البيج لو عايز تعمل جولة تانية"""
    gz = 'ign' if shutil.which('ign') else 'gz'
    placed = []
    for name in ['red_box', 'green_box', 'blue_box']:
        for _ in range(100):
            x = random.uniform(0.245, 0.305)
            y = random.uniform(-0.065, 0.085)
            if math.hypot(x, y) <= 0.312 and all(math.hypot(x - px, y - py) >= 0.080 for px, py in placed):
                placed.append((x, y))
                yaw = random.uniform(-0.20, 0.20)
                qz, qw = math.sin(yaw / 2.0), math.cos(yaw / 2.0)
                req = (
                    f'name: "{name}", position: {{x: {x:.4f}, y: {y:.4f}, z: 0.0290}}, '
                    f'orientation: {{z: {qz:.5f}, w: {qw:.5f}}}'
                )
                subprocess.run(
                    [
                        gz, 'service', '-s', '/world/factory/set_pose',
                        '--reqtype', 'ignition.msgs.Pose', '--reptype', 'ignition.msgs.Boolean',
                        '--timeout', '1500', '--req', req,
                    ],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False,
                )
                break


class TabletopSorter(Node):
    def __init__(self):
        super().__init__('fc_tabletop_sorter')
        self.latest_det = {}
        self.det_seq = 0

        self.create_subscription(String, '/fc/detected_boxes', self.det_cb, 10)
        self.arm_ac = ActionClient(self, FollowJointTrajectory, '/arm_controller/follow_joint_trajectory')
        self.grip_ac = ActionClient(self, GripperCommand, '/gripper_controller/gripper_cmd')

        self.get_logger().info('Waiting for arm & gripper controllers...')
        self.arm_ac.wait_for_server()
        self.grip_ac.wait_for_server()

    def det_cb(self, msg: String):
        try:
            self.latest_det = json.loads(msg.data)
            self.det_seq += 1
        except Exception:
            pass

    def move_arm(self, positions, sec: float = 0.55):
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
            rclpy.spin_until_future_complete(self, res, timeout_sec=sec + 4.0)
        time.sleep(0.06)

    def move_gripper(self, pos: float, max_effort: float = 25.0):
        goal = GripperCommand.Goal()
        goal.command.position = float(pos)
        goal.command.max_effort = float(max_effort)

        fut = self.grip_ac.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, fut, timeout_sec=5.0)
        handle = fut.result()
        res_pos = pos
        if handle and handle.accepted:
            res_fut = handle.get_result_async()
            rclpy.spin_until_future_complete(self, res_fut, timeout_sec=4.0)
            if res_fut.result():
                res_pos = res_fut.result().result.position
        time.sleep(0.08)
        return res_pos

    def detect_pad_boxes(self, needed: int = 3, timeout_sec: float = 3.5):
        """يكتشف كل المكعبات الموجودة حالياً فوق اللوحة البيج فقط (بعيد عن الصناديق)"""
        for _ in range(30):
            rclpy.spin_once(self, timeout_sec=0.0)
        time.sleep(0.20)
        for _ in range(30):
            rclpy.spin_once(self, timeout_sec=0.0)

        votes = {}
        last_seq = self.det_seq
        t0 = time.monotonic()

        while (time.monotonic() - t0) < timeout_sec:
            rclpy.spin_once(self, timeout_sec=0.02)
            if self.det_seq != last_seq:
                last_seq = self.det_seq
                for cls_name, info in self.latest_det.items():
                    if cls_name not in TABLE_BINS:
                        continue
                    # حدود اللوحة البيج (عشان مياخدش المكعبات اللي اتحطت في الصناديق عند y=-0.185)
                    if 0.20 <= info['x'] <= 0.40 and -0.12 <= info['y'] <= 0.16:
                        votes.setdefault(cls_name, []).append((info['x'], info['y'], info['conf']))
                ready = {k: v for k, v in votes.items() if len(v) >= needed}
                if ready:
                    # اختار أول مكعب جاهز بثقة عالية
                    cls_name = max(ready.keys(), key=lambda k: len(ready[k]))
                    pts = ready[cls_name]
                    return (
                        cls_name,
                        statistics.median(p[0] for p in pts),
                        statistics.median(p[1] for p in pts),
                        statistics.mean(p[2] for p in pts),
                    )
        return None

    def read_specific_on_pad(self, cls_name: str, needed: int = 2, timeout_sec: float = 2.0):
        for _ in range(30):
            rclpy.spin_once(self, timeout_sec=0.0)
        time.sleep(0.20)
        for _ in range(30):
            rclpy.spin_once(self, timeout_sec=0.0)

        samples = []
        last_seq = self.det_seq
        t0 = time.monotonic()
        while len(samples) < needed and (time.monotonic() - t0) < timeout_sec:
            rclpy.spin_once(self, timeout_sec=0.02)
            if self.det_seq != last_seq:
                last_seq = self.det_seq
                info = self.latest_det.get(cls_name)
                if info and 0.19 <= info['x'] <= 0.41 and -0.13 <= info['y'] <= 0.17:
                    samples.append((info['x'], info['y']))
        if not samples:
            return None
        return statistics.median(s[0] for s in samples), statistics.median(s[1] for s in samples)

    def sort_one_visible(self) -> bool:
        self.move_gripper(0.0)
        self.move_arm(SCAN_POSE, sec=0.65)

        det = self.detect_pad_boxes(needed=3)
        if det is None:
            return False

        cls_name, px, py, conf = det
        self.get_logger().info(f'YOLO detected [{cls_name}] (conf={conf:.2f}) at ({px:.3f}, {py:.3f})')

        # 1) النزول للتنشين
        self.move_arm(ik_top_down(px, py, HOVER_Z), sec=0.60)

        # 2) Look-then-Move Visual Servoing
        for step in range(1, 4):
            meas = self.read_specific_on_pad(cls_name, needed=2)
            if meas is None:
                self.get_logger().warn(f'  [Servo {step}] Lost {cls_name} -> skipping')
                return False
            mx, my = meas
            ex, ey = mx - px, my - py
            err = math.hypot(ex, ey)
            self.get_logger().info(f'  [Servo {step}] err={err*1000:.1f} mm')
            if err < 0.006:
                break
            px += max(-0.04, min(0.04, 0.80 * ex))
            py += max(-0.04, min(0.04, 0.80 * ey))
            self.move_arm(ik_top_down(px, py, HOVER_Z), sec=0.35)

        # 3) المسك والتحقق
        self.move_arm(ik_top_down(px, py, GRASP_Z), sec=0.45)
        pos = self.move_gripper(GRIP_CLOSE_CMD)
        if pos >= 0.024:
            self.get_logger().warn(f'Empty grasp (finger_pos={pos:.4f})!')
            self.move_arm(ik_top_down(px, py, HOVER_Z), sec=0.45)
            return False

        # 4) النقل للصندوق المطابق للون
        bx, by = TABLE_BINS[cls_name]
        self.get_logger().info(f'Placing [{cls_name}] -> {cls_name.split("_")[0]}_bin ({bx:.3f}, {by:.3f})')
        self.move_arm(ik_top_down(px, py, HOVER_Z), sec=0.45)
        self.move_arm(ik_top_down(bx, by, HOVER_Z), sec=0.65)
        self.move_arm(ik_top_down(bx, by, PLACE_Z), sec=0.45)
        self.move_gripper(0.0)
        self.move_arm(ik_top_down(bx, by, HOVER_Z), sec=0.40)
        return True


def main():
    shuffle_first = ('--shuffle' in sys.argv)
    rclpy.init()
    node = TabletopSorter()

    try:
        if shuffle_first:
            reset_boxes_random()
            time.sleep(0.5)

        sorted_count = 0
        for i in range(3):
            t0 = time.monotonic()
            if node.sort_one_visible():
                sorted_count += 1
                print(f'>>> Sorted {sorted_count}/3 in {time.monotonic()-t0:.1f}s <<<')
            else:
                print('No more cubes detected on workspace pad.')
                break

        node.move_arm(SCAN_POSE, sec=0.7)
        print(f'\n========== TABLETOP DEMO COMPLETE: {sorted_count}/3 SORTED ==========')
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
