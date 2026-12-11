import math
import sys
import time
import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from builtin_interfaces.msg import Duration
from trajectory_msgs.msg import JointTrajectoryPoint
from control_msgs.action import FollowJointTrajectory, GripperCommand

# الأبعاد الفيزيائية الدقيقة لذراع fc_arm (بالمتر)
Z_SHOULDER = 0.110   # ارتفاع مفصل الكتف عن الأرض (base_link 0.05 + link1 0.06)
L1 = 0.200           # طول link2
L2 = 0.180           # طول link3
L_WRIST = 0.191      # من wrist_pitch لحد نقطة الإمساك tool0 (0.05 + 0.04 + 0.101)

ARM_JOINTS = [
    'shoulder_pan_joint',
    'shoulder_lift_joint',
    'elbow_joint',
    'wrist_pitch_joint',
    'wrist_roll_joint',
]


def ik_top_down(x: float, y: float, z: float):
    """حساب زوايا الـ 5 مفاصل للوصول لنقطة (x, y, z) بحيث الجريبر باصص عمودي لتحت."""
    q0 = math.atan2(y, x)
    r = math.hypot(x, y)

    # مكان مفصل wrist_pitch عشان tool0 يبقى عند z والجريبر عمودي لتحت
    dz = (z + L_WRIST) - Z_SHOULDER
    d = math.hypot(r, dz)

    if d > (L1 + L2 - 0.005) or d < abs(L1 - L2) + 0.005:
        raise ValueError(f'النقطة ({x:.2f}, {y:.2f}, {z:.2f}) خارج مدى الذراع! (d={d:.3f}m)')

    cos_q2 = (d * d - L1 * L1 - L2 * L2) / (2.0 * L1 * L2)
    cos_q2 = max(-1.0, min(1.0, cos_q2))
    q2 = math.acos(cos_q2)  # وضعية الكوع لفوق (Elbow-up)

    phi = math.atan2(r, dz)
    beta = math.atan2(L2 * math.sin(q2), L1 + L2 * math.cos(q2))
    q1 = phi - beta

    # مجموع زوايا الـ pitch = pi عشان الجريبر يبص لتحت بالظبط
    q3 = math.pi - (q1 + q2)
    # تعويض دوران القاعدة عشان صوابع الجريبر تفضل موازية لمحاور المكعب
    q4 = q0

    # التأكد إن الزوايا جوه حدود المفاصل
    limits = [(-3.05, 3.05), (-1.95, 1.95), (-2.35, 2.35), (-1.95, 1.95), (-3.05, 3.05)]
    qs = [q0, q1, q2, q3, q4]
    for name, q, (lo, hi) in zip(ARM_JOINTS, qs, limits):
        if not (lo <= q <= hi):
            raise ValueError(f'المفصل {name} عدّى الحد المسموح: {q:.2f} rad')
    return qs


class PickPlaceClient(Node):
    def __init__(self):
        super().__init__('fc_pick_place')
        self.arm_ac = ActionClient(self, FollowJointTrajectory, '/arm_controller/follow_joint_trajectory')
        self.grip_ac = ActionClient(self, GripperCommand, '/gripper_controller/gripper_cmd')

        self.get_logger().info('Waiting for arm & gripper controllers...')
        self.arm_ac.wait_for_server()
        self.grip_ac.wait_for_server()
        self.get_logger().info('Controllers ready!')

    def move_arm(self, positions, sec=2.0):
        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = ARM_JOINTS
        pt = JointTrajectoryPoint()
        pt.positions = [float(p) for p in positions]
        pt.time_from_start = Duration(sec=int(sec), nanosec=int((sec % 1.0) * 1e9))
        goal.trajectory.points = [pt]

        future = self.arm_ac.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, future)
        handle = future.result()
        if not handle or not handle.accepted:
            raise RuntimeError('Arm goal rejected!')
        res_future = handle.get_result_async()
        rclpy.spin_until_future_complete(self, res_future)
        time.sleep(0.3)

    def move_gripper(self, pos: float, max_effort: float = 25.0):
        goal = GripperCommand.Goal()
        goal.command.position = float(pos)
        goal.command.max_effort = float(max_effort)

        future = self.grip_ac.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, future)
        handle = future.result()
        if not handle or not handle.accepted:
            raise RuntimeError('Gripper goal rejected!')
        res_future = handle.get_result_async()
        rclpy.spin_until_future_complete(self, res_future)
        time.sleep(0.3)

    def run_pick_and_place(self, pick_xy, place_xy):
        px, py = pick_xy
        dx, dy = place_xy

        self.get_logger().info(f'Pick ({px}, {py}) -> Place ({dx}, {dy})')

        # 1. فتح الجريبر والوقوف فوق المكعب
        self.get_logger().info('1) Opening gripper & moving above box...')
        self.move_gripper(0.0)
        self.move_arm(ik_top_down(px, py, 0.11), sec=2.5)

        # 2. النزول حوالين المكعب
        self.get_logger().info('2) Descending to grasp...')
        self.move_arm(ik_top_down(px, py, 0.024), sec=2.0)

        # 3. قفل الجريبر على المكعب (0.018 ملامسة، 0.021 ضغط محكم)
        self.get_logger().info('3) Closing gripper...')
        self.move_gripper(0.021, max_effort=25.0)

        # 4. رفع المكعب لفوق
        self.get_logger().info('4) Lifting box...')
        self.move_arm(ik_top_down(px, py, 0.12), sec=2.0)

        # 5. التحرك فوق مكان الوضع الجديد
        self.get_logger().info('5) Moving to place location...')
        self.move_arm(ik_top_down(dx, dy, 0.12), sec=2.5)

        # 6. النزول وفتح الجريبر لترك المكعب
        self.get_logger().info('6) Placing box...')
        self.move_arm(ik_top_down(dx, dy, 0.028), sec=2.0)
        self.move_gripper(0.0)

        # 7. الارتفاع والعودة لوضع الوقوف (Home)
        self.get_logger().info('7) Retreating to home...')
        self.move_arm(ik_top_down(dx, dy, 0.12), sec=1.5)
        self.move_arm([0.0, 0.0, 0.0, 0.0, 0.0], sec=2.0)
        self.get_logger().info('Pick & Place DONE!')


def main():
    rclpy.init()
    node = PickPlaceClient()
    # الإحداثيات الافتراضية: مكان red_box في factory.sdf -> مكان جديد على اليمين
    if len(sys.argv) == 5:
        pick_xy = (float(sys.argv[1]), float(sys.argv[2]))
        place_xy = (float(sys.argv[3]), float(sys.argv[4]))
    else:
        pick_xy = (0.30, 0.06)
        place_xy = (0.25, -0.15)

    try:
        node.run_pick_and_place(pick_xy, place_xy)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
