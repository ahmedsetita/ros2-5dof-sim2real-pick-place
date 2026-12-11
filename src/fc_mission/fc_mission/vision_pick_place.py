import json
import math
import statistics
import sys
import time
import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from builtin_interfaces.msg import Duration
from std_msgs.msg import String
from trajectory_msgs.msg import JointTrajectoryPoint
from control_msgs.action import FollowJointTrajectory, GripperCommand

Z_SHOULDER = 0.110
L1 = 0.200
L2 = 0.180
L_WRIST = 0.191

ARM_JOINTS = [
    'shoulder_pan_joint',
    'shoulder_lift_joint',
    'elbow_joint',
    'wrist_pitch_joint',
    'wrist_roll_joint',
]

SCAN_POSE = [0.0, 0.15, 0.90, 1.65, 0.0]

# أماكن التنزيل لكل لون (كلها جوه مدى الذراع بأمان)
BINS = {
    'red_box':   (0.22, -0.16),
    'green_box': (0.14, -0.22),
    'blue_box':  (0.22,  0.16),
}

HOVER_Z = 0.12
GRASP_Z = 0.024
GRIP_CLOSE_CMD = 0.028


def ik_top_down(x: float, y: float, z: float):
    q0 = math.atan2(y, x)
    r = math.hypot(x, y)
    dz = (z + L_WRIST) - Z_SHOULDER
    d = math.hypot(r, dz)

    if d > (L1 + L2 - 0.005) or d < abs(L1 - L2) + 0.005:
        raise ValueError(f'Target ({x:.3f}, {y:.3f}, {z:.3f}) out of reach (d={d:.3f}m)')

    cos_q2 = max(-1.0, min(1.0, (d * d - L1 * L1 - L2 * L2) / (2.0 * L1 * L2)))
    q2 = math.acos(cos_q2)
    phi = math.atan2(r, dz)
    beta = math.atan2(L2 * math.sin(q2), L1 + L2 * math.cos(q2))
    q1 = phi - beta
    q3 = math.pi - (q1 + q2)
    q4 = q0

    limits = [(-1.57, 1.57), (-1.57, 1.57), (-0.60, 2.45), (-1.05, 2.05), (-1.57, 1.57)]
    qs = [q0, q1, q2, q3, q4]
    for name, q, (lo, hi) in zip(ARM_JOINTS, qs, limits):
        if not (lo <= q <= hi):
            raise ValueError(f'Joint {name} out of limits: {q:.2f} rad')
    return qs


class VisionPickPlace(Node):
    def __init__(self):
        super().__init__('fc_vision_pick_place')
        self.arm_ac = ActionClient(self, FollowJointTrajectory, '/arm_controller/follow_joint_trajectory')
        self.grip_ac = ActionClient(self, GripperCommand, '/gripper_controller/gripper_cmd')

        self.latest_det = {}
        self.det_seq = 0
        self.create_subscription(String, '/fc/detected_boxes', self.det_cb, 10)

        self.arm_ac.wait_for_server()
        self.grip_ac.wait_for_server()

    def det_cb(self, msg: String):
        try:
            self.latest_det = json.loads(msg.data)
            self.det_seq += 1
        except Exception:
            pass

    def move_arm(self, positions, sec=1.6):
        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = ARM_JOINTS
        pt = JointTrajectoryPoint()
        pt.positions = [float(p) for p in positions]
        pt.time_from_start = Duration(sec=int(sec), nanosec=int((sec % 1.0) * 1e9))
        goal.trajectory.points = [pt]

        fut = self.arm_ac.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, fut)
        handle = fut.result()
        if not handle or not handle.accepted:
            raise RuntimeError('Arm goal rejected!')
        res = handle.get_result_async()
        rclpy.spin_until_future_complete(self, res)
        time.sleep(0.2)

    def move_gripper(self, pos: float, max_effort: float = 25.0):
        goal = GripperCommand.Goal()
        goal.command.position = float(pos)
        goal.command.max_effort = float(max_effort)
        fut = self.grip_ac.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, fut)
        handle = fut.result()
        if not handle or not handle.accepted:
            raise RuntimeError('Gripper goal rejected!')
        res_fut = handle.get_result_async()
        rclpy.spin_until_future_complete(self, res_fut)
        res = res_fut.result().result
        time.sleep(0.25)
        return res.position, res.stalled, res.reached_goal

    def read_target_median(self, target_name: str, needed: int = 4, timeout_sec: float = 4.0):
        """يفرّغ أي فريمات قديمة في الطابور ثم ينتظر فريمات جديدة بعد ثبات الذراع"""
        # تفريغ الطابور بالكامل من رسائل وقت الحركة
        for _ in range(30):
            rclpy.spin_once(self, timeout_sec=0.0)
        time.sleep(0.25)
        for _ in range(30):
            rclpy.spin_once(self, timeout_sec=0.0)
        samples = []
        last_seq = self.det_seq
        t0 = time.monotonic()
        while len(samples) < needed and (time.monotonic() - t0) < timeout_sec:
            rclpy.spin_once(self, timeout_sec=0.05)
            if self.det_seq != last_seq:
                last_seq = self.det_seq
                if target_name in self.latest_det:
                    d = self.latest_det[target_name]
                    samples.append((d['x'], d['y']))
        if not samples:
            return None
        return (
            statistics.median(s[0] for s in samples),
            statistics.median(s[1] for s in samples),
        )

    def visual_servo_align(self, target_name: str, px: float, py: float):
        """Look-then-Move Visual Servoing عند ارتفاع 12 سم فوق المكعب"""
        self.move_arm(ik_top_down(px, py, HOVER_Z), sec=1.6)

        for step in range(1, 5):
            # استنى شوية لاستقرار الذراع والكاميرا (يحاكي تأخير OV2640)
            time.sleep(0.35)
            meas = self.read_target_median(target_name, needed=3, timeout_sec=2.0)
            if meas is None:
                self.get_logger().warn(f'  [Servo {step}] {target_name} NOT found under gripper -> aborting grasp!')
                return None

            mx, my = meas
            ex, ey = mx - px, my - py
            err = math.hypot(ex, ey)
            self.get_logger().info(
                f'  [Servo {step}] err={err * 1000:.1f} mm (dx={ex * 1000:+.1f}mm, dy={ey * 1000:+.1f}mm)'
            )

            if err < 0.005:  # أقل من 5 مللي -> متسنتر بالظبط
                self.get_logger().info(f'  [Servo] Aligned! Final target: ({px:.3f}, {py:.3f})')
                break

            # خطوة تصحيح ناعمة (P-gain = 0.75) مع حد أقصى 4 سم للأمان
            step_x = max(-0.04, min(0.04, 0.75 * ex))
            step_y = max(-0.04, min(0.04, 0.75 * ey))
            px += step_x
            py += step_y
            self.move_arm(ik_top_down(px, py, HOVER_Z), sec=0.8)

        return px, py

    def pick_and_place_one(self, target_name: str, place_xy, max_retries: int = 2):
        dx, dy = place_xy

        for attempt in range(1, max_retries + 1):
            self.get_logger().info(f'=== [{target_name}] Attempt {attempt}/{max_retries}: Scanning... ===')
            self.move_gripper(0.0)
            self.move_arm(SCAN_POSE, sec=1.6)
            time.sleep(0.4)

            coarse = self.read_target_median(target_name, needed=5, timeout_sec=5.0)
            if coarse is None:
                self.get_logger().error(f'[{target_name}] Not visible from scan pose!')
                continue

            px, py = coarse
            self.get_logger().info(f'1) Coarse pose: ({px:.3f}, {py:.3f}) -> Visual Servoing at {HOVER_Z*100:.0f}cm...')
            aligned = self.visual_servo_align(target_name, px, py)
            if aligned is None:
                self.get_logger().warn(f'[{target_name}] Visual alignment lost target! Retrying...')
                continue
            px, py = aligned

            self.get_logger().info('2) Descending & grasping...')
            self.move_arm(ik_top_down(px, py, GRASP_Z), sec=1.4)
            pos, stalled, reached = self.move_gripper(GRIP_CLOSE_CMD, max_effort=25.0)
            self.get_logger().info(f'3) Grasp Verify -> finger_pos={pos:.4f}, stalled={stalled}, reached={reached}')

            # الصوابع بتقف عند ~0.015-0.019 لو ماسكة مكعب، وتعدّي 0.024 لو قفلت على الهوا
            if pos >= 0.024:
                self.get_logger().warn(f'[{target_name}] Empty grasp detected! Retrying...')
                self.move_arm(ik_top_down(px, py, HOVER_Z), sec=1.2)
                continue

            self.get_logger().info(f'4) Lifting & placing at ({dx:.2f}, {dy:.2f})...')
            self.move_arm(ik_top_down(px, py, HOVER_Z), sec=1.4)
            self.move_arm(ik_top_down(dx, dy, HOVER_Z), sec=1.8)
            self.move_arm(ik_top_down(dx, dy, 0.028), sec=1.4)
            self.move_gripper(0.0)
            self.move_arm(ik_top_down(dx, dy, HOVER_Z), sec=1.2)
            self.get_logger().info(f'=== [{target_name}] SORTED SUCCESSFULLY! ===')
            return True

        self.get_logger().error(f'[{target_name}] Failed after {max_retries} attempts.')
        return False


def main():
    rclpy.init()
    node = VisionPickPlace()
    arg = sys.argv[1] if len(sys.argv) >= 2 else 'all'
    targets = ['red_box', 'green_box', 'blue_box'] if arg == 'all' else [arg]

    try:
        for t in targets:
            if t not in BINS:
                node.get_logger().error(f'Unknown target: {t}. Use: red_box, green_box, blue_box, or all')
                continue
            node.pick_and_place_one(t, BINS[t])
        node.move_arm([0.0, 0.0, 0.0, 0.0, 0.0], sec=1.6)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
