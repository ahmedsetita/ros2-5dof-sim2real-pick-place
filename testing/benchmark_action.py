from collections import Counter
import json
import math
import random
import re
import shutil
import subprocess
import sys
import time

import rclpy
from fc_msgs.action import SortObject
from rclpy.action import ActionClient
from rclpy.node import Node

CLASSES = ['red_box', 'green_box', 'blue_box']
STAGES = ['scan', 'detect', 'coarse', 'servo', 'grasp', 'lift', 'place']


def find_pose_service():
    gz_cli = 'ign' if shutil.which('ign') else 'gz'
    srv_list = subprocess.check_output([gz_cli, 'service', '-l'], text=True)
    m_one = re.search(r'(/world/[^/\s]+/set_pose)\b', srv_list)
    return gz_cli, (m_one.group(1) if m_one else None)


def teleport_boxes(gz_cli, pose_one_srv, poses):
    for name, (x, y, z, yaw) in poses.items():
        qz, qw = math.sin(yaw / 2.0), math.cos(yaw / 2.0)
        req = (
            f'name: "{name}", position: {{x: {x:.4f}, y: {y:.4f}, z: {z:.4f}}}, '
            f'orientation: {{z: {qz:.5f}, w: {qw:.5f}}}'
        )
        subprocess.run(
            [
                gz_cli, 'service', '-s', pose_one_srv,
                '--reqtype', 'ignition.msgs.Pose', '--reptype', 'ignition.msgs.Boolean',
                '--timeout', '2000', '--req', req,
            ],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False,
        )


def sample_random_poses():
    poses = {}
    placed = []
    for name in CLASSES:
        for _ in range(100):
            x = random.uniform(0.20, 0.30)
            y = random.uniform(-0.10, 0.10)
            if all(math.hypot(x - px, y - py) >= 0.085 for px, py in placed):
                poses[name] = (x, y, 0.025, random.uniform(-0.25, 0.25))
                placed.append((x, y))
                break
    return poses


class ActionBenchmarkClient(Node):
    def __init__(self):
        super().__init__('fc_benchmark_client')
        self.ac = ActionClient(self, SortObject, '/fc/sort_object')

    def send_sort(self, box_name: str):
        goal = SortObject.Goal()
        goal.object_class = box_name
        fut = self.ac.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, fut)
        handle = fut.result()
        if not handle or not handle.accepted:
            return False, 'rejected', 0.0, {}
        res_fut = handle.get_result_async()
        rclpy.spin_until_future_complete(self, res_fut)
        res = res_fut.result().result
        timings = {}
        try:
            timings = json.loads(res.message).get('timings', {})
        except Exception:
            pass
        return res.success, res.failed_stage, res.cycle_time_s, timings


def main():
    rounds = int(sys.argv[1]) if len(sys.argv) >= 2 else 10
    gz_cli, pose_one_srv = find_pose_service()
    if not pose_one_srv:
        print('ERROR: Gazebo /set_pose service not found! Launch factory.launch.py first.')
        sys.exit(1)

    rclpy.init()
    node = ActionBenchmarkClient()
    print('Waiting for /fc/sort_object action server...')
    node.ac.wait_for_server()

    total = 0
    passed = 0
    cycles = []
    fail_tax = Counter()
    stage_sums = {s: 0.0 for s in STAGES}

    try:
        for r in range(1, rounds + 1):
            poses = sample_random_poses()
            teleport_boxes(gz_cli, pose_one_srv, poses)
            time.sleep(0.8)
            print(f'\n--- ROUND {r}/{rounds} ---')
            for box in CLASSES:
                ok, fstage, dt, timings = node.send_sort(box)
                total += 1
                if ok:
                    passed += 1
                    cycles.append(dt)
                    for s in STAGES:
                        stage_sums[s] += float(timings.get(s, 0.0))
                    print(f'  [{box:9s}] PASS ({dt:.2f}s) | {timings}')
                else:
                    fail_tax[fstage] += 1
                    print(f'  [{box:9s}] FAIL at stage={fstage} ({dt:.2f}s)')
    finally:
        node.destroy_node()
        rclpy.shutdown()

    rate = (100.0 * passed / total) if total else 0.0
    print('\n================ BENCHMARK REPORT ================')
    print(f'  Total Picks  : {total}')
    print(f'  Succeeded    : {passed} ({rate:.1f}%)')
    print(f'  Failed       : {total - passed}')
    if fail_tax:
        print(f'  Failure Taxonomy: {dict(fail_tax)}')
    else:
        print('  Failure Taxonomy: none')
    if cycles:
        print(f'  Cycle Time   : avg={sum(cycles)/len(cycles):.2f}s | min={min(cycles):.2f}s | max={max(cycles):.2f}s')
        print('  Avg Stage Breakdown (succeeded picks):')
        for s in STAGES:
            print(f'    - {s:7s}: {stage_sums[s]/passed:.2f} s')
    print('==================================================')


if __name__ == '__main__':
    main()
