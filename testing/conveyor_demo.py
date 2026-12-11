import json
import math
import random
import shutil
import statistics
import subprocess
import time

import rclpy
from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory, GripperCommand
from rclpy.action import ActionClient
from rclpy.node import Node
from std_msgs.msg import String
from trajectory_msgs.msg import JointTrajectoryPoint

from fc_mission.vision_pick_place import ARM_JOINTS, SCAN_POSE, ik_top_down

BELT_TOP_Z = 0.020
BOX_HALF_Z = 0.020
BELT_GRASP_Z = BELT_TOP_Z + 0.024      # 0.044 m فوق سطح السير
HOVER_Z = 0.132
GRIP_CLOSE_CMD = 0.028

CONVEYOR_BINS = {
    'red_box':   (0.145, -0.105),
    'green_box': (0.145,  0.000),
    'blue_box':  (0.145,  0.105),
}

BOX_MODELS = [
    'green_box_1', 'red_box_1', 'blue_box_1',
    'red_box_2', 'blue_box_2', 'green_box_2',
]


class ConveyorBeltDriver:
    """يحرّك خطوط السير البيضاء والمكعب بسلاسة لحد دائرة الالتقاط (Photo-Eye)"""
    def __init__(self):
        self.gz = 'ign' if shutil.which('ign') else 'gz'
        self.srv = '/world/factory/set_pose'
        self.cleat_ys = [0.30, 0.08, -0.14]

    def set_pose(self, name: str, x: float, y: float, z: float, yaw: float = 0.0):
        qz, qw = math.sin(yaw / 2.0), math.cos(yaw / 2.0)
        req = (
            f'name: "{name}", position: {{x: {x:.4f}, y: {y:.4f}, z: {z:.4f}}}, '
            f'orientation: {{z: {qz:.5f}, w: {qw:.5f}}}'
        )
        subprocess.run(
            [
                self.gz, 'service', '-s', self.srv,
                '--reqtype', 'ignition.msgs.Pose', '--reptype', 'ignition.msgs.Boolean',
                '--timeout', '1000', '--req', req,
            ],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False,
        )

    def feed_box(self, model_name: str, target_x: float, target_y: float, yaw: float):
        y_start = 0.34
        steps = 28
        dy = (y_start - target_y) / steps
        box_z = BELT_TOP_Z + BOX_HALF_Z + 0.001

        for i in range(steps + 1):
            cur_y = y_start - i * dy
            self.set_pose(model_name, target_x, cur_y, box_z, yaw)
            for c_idx in range(3):
                self.cleat_ys[c_idx] -= dy
                if self.cleat_ys[c_idx] < -0.27:
                    self.cleat_ys[c_idx] += 0.63
                self.set_pose(f'cleat_{c_idx}', 0.285, self.cleat_ys[c_idx], 0.0206, 0.0)
            time.sleep(0.03)


class ConveyorSorter(Node):
    def __init__(self):
        super().__init__('fc_conveyor_sorter')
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

    def move_arm(self, positions, sec: float = 1.0):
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
            rclpy.spin_until_future_complete(self, res, timeout_sec=sec + 5.0)
        time.sleep(0.12)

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
            rclpy.spin_until_future_complete(self, res_fut, timeout_sec=5.0)
            if res_fut.result():
                res_pos = res_fut.result().result.position
        time.sleep(0.18)
        return res_pos

    def flush_and_detect_any_on_belt(self, needed: int = 4, timeout_sec: float = 4.5):
        """الذراع يتعرف بنفسه على لون ومكان المكعب الموجود على السير"""
        for _ in range(30):
            rclpy.spin_once(self, timeout_sec=0.0)
        time.sleep(0.28)
        for _ in range(30):
            rclpy.spin_once(self, timeout_sec=0.0)

        votes = {}
        last_seq = self.det_seq
        t0 = time.monotonic()

        while (time.monotonic() - t0) < timeout_sec:
            rclpy.spin_once(self, timeout_sec=0.03)
            if self.det_seq != last_seq:
                last_seq = self.det_seq
                for cls_name, info in self.latest_det.items():
                    if cls_name not in CONVEYOR_BINS:
                        continue
                    if 0.22 <= info['x'] <= 0.35 and -0.10 <= info['y'] <= 0.10:
                        votes.setdefault(cls_name, []).append((info['x'], info['y'], info['conf']))
                best = max(votes.items(), key=lambda kv: len(kv[1]), default=(None, []))
                if best[0] and len(best[1]) >= needed:
                    xs = [p[0] for p in best[1]]
                    ys = [p[1] for p in best[1]]
                    confs = [p[2] for p in best[1]]
                    return best[0], statistics.median(xs), statistics.median(ys), statistics.mean(confs)
        return None

    def read_specific_on_belt(self, cls_name: str, needed: int = 3, timeout_sec: float = 2.5):
        for _ in range(30):
            rclpy.spin_once(self, timeout_sec=0.0)
        time.sleep(0.25)
        for _ in range(30):
            rclpy.spin_once(self, timeout_sec=0.0)

        samples = []
        last_seq = self.det_seq
        t0 = time.monotonic()
        while len(samples) < needed and (time.monotonic() - t0) < timeout_sec:
            rclpy.spin_once(self, timeout_sec=0.03)
            if self.det_seq != last_seq:
                last_seq = self.det_seq
                info = self.latest_det.get(cls_name)
                if info and 0.21 <= info['x'] <= 0.36:
                    samples.append((info['x'], info['y']))
        if not samples:
            return None
        return statistics.median(s[0] for s in samples), statistics.median(s[1] for s in samples)

    def sort_belt_item(self, bin_counts: dict) -> bool:
        self.move_gripper(0.0)
        self.move_arm(SCAN_POSE, sec=1.0)

        det = self.flush_and_detect_any_on_belt(needed=4)
        if det is None:
            self.get_logger().warn('No box detected in Pick Zone!')
            return False

        cls_name, px, py, conf = det
        self.get_logger().info(f'YOLO identified [{cls_name}] (conf={conf:.2f}) at ({px:.3f}, {py:.3f})')

        self.move_arm(ik_top_down(px, py, HOVER_Z), sec=1.0)

        for step in range(1, 5):
            meas = self.read_specific_on_belt(cls_name, needed=3)
            if meas is None:
                self.get_logger().warn(f'  [Servo {step}] Lost {cls_name} -> aborting')
                return False
            mx, my = meas
            ex, ey = mx - px, my - py
            err = math.hypot(ex, ey)
            self.get_logger().info(f'  [Servo {step}] err={err*1000:.1f} mm')
            if err < 0.005:
                break
            px += max(-0.04, min(0.04, 0.75 * ex))
            py += max(-0.04, min(0.04, 0.75 * ey))
            self.move_arm(ik_top_down(px, py, HOVER_Z), sec=0.55)

        self.move_arm(ik_top_down(px, py, BELT_GRASP_Z), sec=0.9)
        pos = self.move_gripper(GRIP_CLOSE_CMD)
        if pos >= 0.024:
            self.get_logger().warn(f'Empty grasp (finger_pos={pos:.4f})!')
            self.move_arm(ik_top_down(px, py, HOVER_Z), sec=0.8)
            return False

        bx, by = CONVEYOR_BINS[cls_name]
        stack_idx = bin_counts.get(cls_name, 0)
        place_z = 0.030 + stack_idx * 0.042

        self.get_logger().info(f'Placing [{cls_name}] -> {cls_name.split("_")[0]}_bin (level {stack_idx + 1})')
        self.move_arm(ik_top_down(px, py, HOVER_Z), sec=0.85)
        self.move_arm(ik_top_down(bx, by, HOVER_Z), sec=1.05)
        self.move_arm(ik_top_down(bx, by, place_z), sec=0.85)
        self.move_gripper(0.0)
        self.move_arm(ik_top_down(bx, by, HOVER_Z), sec=0.75)

        bin_counts[cls_name] = stack_idx + 1
        return True


def main():
    rclpy.init()
    belt = ConveyorBeltDriver()
    node = ConveyorSorter()

    queue = BOX_MODELS.copy()
    random.shuffle(queue)
    bin_counts = {}
    sorted_ok = 0

    try:
        node.move_gripper(0.0)
        node.move_arm(SCAN_POSE, sec=1.2)
        time.sleep(0.5)

        for idx, model_name in enumerate(queue, 1):
            tx = random.uniform(0.273, 0.295)
            ty = random.uniform(-0.015, 0.015)
            yaw = random.uniform(-0.18, 0.18)

            print(f'\n=== Conveyor Feeding Box {idx}/{len(queue)}: {model_name} ===')
            belt.feed_box(model_name, tx, ty, yaw)

            ok = node.sort_belt_item(bin_counts)
            if ok:
                sorted_ok += 1
                print(f'>>> SORTED ({sorted_ok}/{idx}) <<<')

        node.move_arm([0.0, 0.0, 0.0, 0.0, 0.0], sec=1.2)
        print(f'\n========== CONVEYOR DEMO COMPLETE: {sorted_ok}/{len(queue)} SORTED ==========')
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
