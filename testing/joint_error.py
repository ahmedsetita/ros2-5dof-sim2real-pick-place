import math
import sys
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState

NAMES = [
    'shoulder_pan_joint',
    'shoulder_lift_joint',
    'elbow_joint',
    'wrist_pitch_joint',
    'wrist_roll_joint',
]

GOAL = [float(x) for x in sys.argv[1:6]] if len(sys.argv) >= 6 else [0.0, 0.15, 0.90, 1.65, 0.0]


class JointErrorMonitor(Node):
    def __init__(self):
        super().__init__('joint_error_monitor')
        self.create_subscription(JointState, '/joint_states', self.cb, 10)
        self.get_logger().info(f'Measuring error against goal (rad): {GOAL}')

    def cb(self, msg: JointState):
        try:
            actual = [msg.position[msg.name.index(n)] for n in NAMES]
        except ValueError:
            return
        errs = [math.degrees(g - a) for g, a in zip(GOAL, actual)]
        short = ['pan', 'lift', 'elbow', 'pitch', 'roll']
        line = ' | '.join(f'{s}: {e:+.2f}°' for s, e in zip(short, errs))
        print(f'{line}  || max={max(abs(e) for e in errs):.2f}°   ', end='\r', flush=True)


def main():
    rclpy.init()
    node = JointErrorMonitor()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        print()
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
