import math
import random
import re
import shutil
import subprocess
import sys
import time
import rclpy
from fc_mission.vision_pick_place import BINS, VisionPickPlace

CLASSES = ['red_box', 'green_box', 'blue_box']


def find_pose_service():
    gz_cli = 'ign' if shutil.which('ign') else 'gz'
    srv_list = subprocess.check_output([gz_cli, 'service', '-l'], text=True)
    m_vec = re.search(r'(/world/[^/\s]+/set_pose_vector)', srv_list)
    m_one = re.search(r'(/world/[^/\s]+/set_pose)\b', srv_list)
    return gz_cli, (m_vec.group(1) if m_vec else None), (m_one.group(1) if m_one else None)


def teleport_boxes(gz_cli, pose_vec_srv, pose_one_srv, poses):
    if pose_vec_srv:
        parts = []
        for name, (x, y, z, yaw) in poses.items():
            qz, qw = math.sin(yaw / 2.0), math.cos(yaw / 2.0)
            parts.append(
                f'pose {{ name: "{name}" position {{ x: {x:.4f} y: {y:.4f} z: {z:.4f} }} '
                f'orientation {{ z: {qz:.5f} w: {qw:.5f} }} }}'
            )
        subprocess.run(
            [
                gz_cli, 'service', '-s', pose_vec_srv,
                '--reqtype', 'ignition.msgs.Pose_V', '--reptype', 'ignition.msgs.Boolean',
                '--timeout', '1500', '--req', ' '.join(parts),
            ],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False,
        )
    elif pose_one_srv:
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
                    '--timeout', '1500', '--req', req,
                ],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False,
            )


def sample_random_poses():
    """أماكن عشوائية جوه مدى الـ MG996R وكادر المسح وبعيد عن الصناديق"""
    poses = {}
    placed = []
    for name in CLASSES:
        for _ in range(100):
            x = random.uniform(0.20, 0.31)
            y = random.uniform(-0.11, 0.11)
            if all(math.hypot(x - px, y - py) >= 0.085 for px, py in placed):
                yaw = random.uniform(-0.25, 0.25)
                poses[name] = (x, y, 0.025, yaw)
                placed.append((x, y))
                break
    return poses


def main():
    rounds = int(sys.argv[1]) if len(sys.argv) >= 2 else 5
    gz_cli, pose_vec_srv, pose_one_srv = find_pose_service()
    if not (pose_vec_srv or pose_one_srv):
        print('ERROR: Gazebo set_pose service not found! Is Gazebo running?')
        sys.exit(1)

    rclpy.init()
    node = VisionPickPlace()

    total_picks = 0
    success_picks = 0
    pick_times = []

    try:
        for r in range(1, rounds + 1):
            poses = sample_random_poses()
            print(f'\n================ ROUND {r}/{rounds} ================')
            for k, (x, y, _, yaw) in poses.items():
                print(f'  Spawn {k:10s} -> x={x:.3f}, y={y:.3f}, yaw={math.degrees(yaw):+.1f}°')

            teleport_boxes(gz_cli, pose_vec_srv, pose_one_srv, poses)
            time.sleep(0.6)

            for box in CLASSES:
                t0 = time.monotonic()
                ok = node.pick_and_place_one(box, BINS[box], max_retries=2)
                dt = time.monotonic() - t0
                total_picks += 1
                if ok:
                    success_picks += 1
                    pick_times.append(dt)
                print(f'  Result [{box}]: {"PASS" if ok else "FAIL"} ({dt:.1f}s)')

        node.move_arm([0.0, 0.0, 0.0, 0.0, 0.0], sec=1.2)
    finally:
        node.destroy_node()
        rclpy.shutdown()

    rate = (100.0 * success_picks / total_picks) if total_picks else 0.0
    avg_t = (sum(pick_times) / len(pick_times)) if pick_times else 0.0
    print('\n================ BENCHMARK SCORECARD ================')
    print(f'  Total Picks : {total_picks}')
    print(f'  Succeeded   : {success_picks}')
    print(f'  Success Rate: {rate:.1f}%')
    print(f'  Avg Cycle   : {avg_t:.2f} s / object')
    print('=====================================================')


if __name__ == '__main__':
    main()
