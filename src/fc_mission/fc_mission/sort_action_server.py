import json
import math
import statistics
import threading
import time

import rclpy
from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory, GripperCommand
from fc_msgs.action import SortObject
from rclpy.action import ActionClient, ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from std_msgs.msg import String
from trajectory_msgs.msg import JointTrajectoryPoint

from fc_mission.vision_pick_place import (
    ARM_JOINTS,
    BINS,
    GRASP_Z,
    GRIP_CLOSE_CMD,
    HOVER_Z,
    SCAN_POSE,
    ik_top_down,
)

ALIAS = {
    'red': 'red_box',
    'green': 'green_box',
    'blue': 'blue_box',
    'any': 'all',
}


def _wait_future(fut, timeout: float = 15.0):
    ev = threading.Event()
    fut.add_done_callback(lambda _: ev.set())
    if not fut.done():
        ev.wait(timeout)
    return fut.result() if fut.done() else None


class SortActionServer(Node):
    def __init__(self):
        super().__init__('fc_sort_action_server')
        self.cb_group = ReentrantCallbackGroup()

        self._lock = threading.Lock()
        self.latest_det = {}
        self.det_seq = 0

        self.create_subscription(
            String, '/fc/detected_boxes', self.det_cb, 10, callback_group=self.cb_group
        )
        self.arm_ac = ActionClient(
            self, FollowJointTrajectory, '/arm_controller/follow_joint_trajectory',
            callback_group=self.cb_group,
        )
        self.grip_ac = ActionClient(
            self, GripperCommand, '/gripper_controller/gripper_cmd',
            callback_group=self.cb_group,
        )
        self._action_server = ActionServer(
            self,
            SortObject,
            '/fc/sort_object',
            execute_callback=self.execute_cb,
            goal_callback=self.goal_cb,
            cancel_callback=self.cancel_cb,
            callback_group=self.cb_group,
        )
        self.get_logger().info('SortActionServer ready on /fc/sort_object')

    def det_cb(self, msg: String):
        try:
            data = json.loads(msg.data)
            with self._lock:
                self.latest_det = data
                self.det_seq += 1
        except Exception:
            pass

    def goal_cb(self, goal_request):
        raw = goal_request.object_class.strip().lower()
        target = ALIAS.get(raw, raw)
        if target in BINS or target == 'all':
            return GoalResponse.ACCEPT
        self.get_logger().warn(f'Rejected unknown object_class: {goal_request.object_class}')
        return GoalResponse.REJECT

    def cancel_cb(self, goal_handle):
        return CancelResponse.ACCEPT

    def move_arm(self, positions, sec: float = 1.6):
        if not self.arm_ac.wait_for_server(timeout_sec=5.0):
            raise RuntimeError('arm_controller server unavailable')
        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = ARM_JOINTS
        pt = JointTrajectoryPoint()
        pt.positions = [float(p) for p in positions]
        pt.time_from_start = Duration(sec=int(sec), nanosec=int((sec % 1.0) * 1e9))
        goal.trajectory.points = [pt]

        handle = _wait_future(self.arm_ac.send_goal_async(goal), timeout=5.0)
        if not handle or not handle.accepted:
            raise RuntimeError('Arm goal rejected')
        res = _wait_future(handle.get_result_async(), timeout=sec + 6.0)
        if res is None:
            raise RuntimeError('Arm trajectory timeout')
        time.sleep(0.2)

    def move_gripper(self, pos: float, max_effort: float = 25.0):
        if not self.grip_ac.wait_for_server(timeout_sec=5.0):
            raise RuntimeError('gripper_controller server unavailable')
        goal = GripperCommand.Goal()
        goal.command.position = float(pos)
        goal.command.max_effort = float(max_effort)

        handle = _wait_future(self.grip_ac.send_goal_async(goal), timeout=5.0)
        if not handle or not handle.accepted:
            raise RuntimeError('Gripper goal rejected')
        res_wrap = _wait_future(handle.get_result_async(), timeout=6.0)
        if res_wrap is None:
            raise RuntimeError('Gripper command timeout')
        res = res_wrap.result
        time.sleep(0.25)
        return res.position, res.stalled, res.reached_goal

    def read_target_median(self, target_name: str, needed: int = 4, timeout_sec: float = 4.0):
        """انتظار استقرار الكاميرا بعد الحركة ثم تجميع فريمات جديدة وحساب الوسيط"""
        time.sleep(0.30)
        with self._lock:
            last_seq = self.det_seq

        samples = []
        t0 = time.monotonic()
        while len(samples) < needed and (time.monotonic() - t0) < timeout_sec:
            with self._lock:
                cur_seq = self.det_seq
                det_copy = self.latest_det.get(target_name)
            if cur_seq != last_seq:
                last_seq = cur_seq
                if det_copy is not None:
                    samples.append((det_copy['x'], det_copy['y']))
            else:
                time.sleep(0.02)

        if not samples:
            return None
        return (
            statistics.median(s[0] for s in samples),
            statistics.median(s[1] for s in samples),
        )

    def _pub_fb(self, goal_handle, stage: str, progress: float, attempt: int):
        fb = SortObject.Feedback()
        fb.stage = stage
        fb.progress = float(progress)
        fb.attempt = int(attempt)
        goal_handle.publish_feedback(fb)

    def _sort_one(self, goal_handle, target_name: str, max_retries: int = 2):
        dx, dy = BINS[target_name]
        timings = {k: 0.0 for k in ['scan', 'detect', 'coarse', 'servo', 'grasp', 'lift', 'place']}
        last_fail = 'none'

        for attempt in range(1, max_retries + 1):
            if goal_handle.is_cancel_requested:
                return False, 'canceled', timings

            # 1) SCAN
            self._pub_fb(goal_handle, 'scan', 0.10, attempt)
            t = time.monotonic()
            self.move_gripper(0.0)
            self.move_arm(SCAN_POSE, sec=1.6)
            timings['scan'] += time.monotonic() - t

            # 2) DETECT
            self._pub_fb(goal_handle, 'detect', 0.25, attempt)
            t = time.monotonic()
            coarse = self.read_target_median(target_name, needed=5, timeout_sec=5.0)
            timings['detect'] += time.monotonic() - t
            if coarse is None:
                last_fail = 'detect'
                self.get_logger().warn(f'[{target_name}] Attempt {attempt}: not visible at scan')
                continue

            px, py = coarse

            # 3) COARSE APPROACH
            self._pub_fb(goal_handle, 'coarse', 0.40, attempt)
            t = time.monotonic()
            try:
                self.move_arm(ik_top_down(px, py, HOVER_Z), sec=1.6)
            except ValueError as e:
                last_fail = 'coarse'
                self.get_logger().warn(f'[{target_name}] Coarse IK failed: {e}')
                continue
            timings['coarse'] += time.monotonic() - t

            # 4) VISUAL SERVO (Look-then-Move)
            self._pub_fb(goal_handle, 'servo', 0.55, attempt)
            t = time.monotonic()
            aligned = True
            for step in range(1, 5):
                time.sleep(0.35)
                meas = self.read_target_median(target_name, needed=3, timeout_sec=2.0)
                if meas is None:
                    self.get_logger().warn(f'[{target_name}] Lost target under gripper at servo {step}')
                    aligned = False
                    break
                mx, my = meas
                ex, ey = mx - px, my - py
                err = math.hypot(ex, ey)
                if err < 0.005:
                    break
                px += max(-0.04, min(0.04, 0.75 * ex))
                py += max(-0.04, min(0.04, 0.75 * ey))
                try:
                    self.move_arm(ik_top_down(px, py, HOVER_Z), sec=0.8)
                except ValueError:
                    aligned = False
                    break
            timings['servo'] += time.monotonic() - t
            if not aligned:
                last_fail = 'servo'
                continue

            # 5) GRASP + VERIFY
            self._pub_fb(goal_handle, 'grasp', 0.70, attempt)
            t = time.monotonic()
            try:
                self.move_arm(ik_top_down(px, py, GRASP_Z), sec=1.4)
            except ValueError:
                last_fail = 'grasp'
                continue
            pos, stalled, _ = self.move_gripper(GRIP_CLOSE_CMD, max_effort=25.0)
            timings['grasp'] += time.monotonic() - t
            if pos >= 0.024:
                last_fail = 'grasp'
                self.get_logger().warn(f'[{target_name}] Empty grasp (finger_pos={pos:.4f}), retrying')
                self.move_arm(ik_top_down(px, py, HOVER_Z), sec=1.2)
                continue

            # 6) LIFT
            self._pub_fb(goal_handle, 'lift', 0.82, attempt)
            t = time.monotonic()
            self.move_arm(ik_top_down(px, py, HOVER_Z), sec=1.4)
            timings['lift'] += time.monotonic() - t

            # 7) PLACE
            self._pub_fb(goal_handle, 'place', 0.95, attempt)
            t = time.monotonic()
            self.move_arm(ik_top_down(dx, dy, HOVER_Z), sec=1.8)
            self.move_arm(ik_top_down(dx, dy, 0.028), sec=1.4)
            self.move_gripper(0.0)
            self.move_arm(ik_top_down(dx, dy, HOVER_Z), sec=1.2)
            timings['place'] += time.monotonic() - t

            self._pub_fb(goal_handle, 'place', 1.0, attempt)
            return True, 'none', timings

        return False, last_fail, timings

    def execute_cb(self, goal_handle):
        raw = goal_handle.request.object_class.strip().lower()
        target = ALIAS.get(raw, raw)
        targets = ['red_box', 'green_box', 'blue_box'] if target == 'all' else [target]

        t0 = time.monotonic()
        agg_timings = {k: 0.0 for k in ['scan', 'detect', 'coarse', 'servo', 'grasp', 'lift', 'place']}
        all_ok = True
        failed_stage = 'none'

        for name in targets:
            ok, fstage, tdict = self._sort_one(goal_handle, name, max_retries=2)
            for k, v in tdict.items():
                agg_timings[k] += v
            if not ok:
                all_ok = False
                failed_stage = fstage
                break

        cycle_s = time.monotonic() - t0
        result = SortObject.Result()
        result.success = all_ok
        result.failed_stage = failed_stage
        result.cycle_time_s = float(cycle_s)
        result.message = json.dumps({
            'target': target,
            'timings': {k: round(v, 2) for k, v in agg_timings.items()},
        })

        if goal_handle.is_cancel_requested:
            goal_handle.canceled()
        elif all_ok:
            goal_handle.succeed()
        else:
            goal_handle.abort()
        return result


def main():
    rclpy.init()
    node = SortActionServer()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    try:
        executor.spin()
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
