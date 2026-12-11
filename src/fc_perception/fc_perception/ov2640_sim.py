from collections import deque
import math
import time
import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image


class OV2640SimNode(Node):
    def __init__(self):
        super().__init__('fc_ov2640_sim')
        self.declare_parameter('in_topic', '/fc_cam/image')
        self.declare_parameter('out_topic', '/arm_cam/image')
        self.declare_parameter('fps', 12.0)
        self.declare_parameter('delay_ms', 150.0)
        self.declare_parameter('jpeg_quality', 55)
        self.declare_parameter('noise_std', 7.0)
        self.declare_parameter('awb_drift', True)

        self.fps = float(self.get_parameter('fps').value)
        self.delay_sec = float(self.get_parameter('delay_ms').value) / 1000.0
        self.jpeg_quality = int(self.get_parameter('jpeg_quality').value)
        self.noise_std = float(self.get_parameter('noise_std').value)
        self.awb_drift = bool(self.get_parameter('awb_drift').value)

        self.min_period = 1.0 / max(1.0, self.fps)
        self.last_capture = 0.0
        self.t0 = time.monotonic()
        self.rng = np.random.default_rng()
        self.queue = deque(maxlen=30)

        in_topic = str(self.get_parameter('in_topic').value)
        out_topic = str(self.get_parameter('out_topic').value)

        self.create_subscription(Image, in_topic, self.image_cb, 10)
        self.pub = self.create_publisher(Image, out_topic, 10)
        self.create_timer(0.02, self.flush_queue)

        self.get_logger().info(
            f'OV2640 Sim active: {in_topic} -> {out_topic} | '
            f'{self.fps:.0f}fps | delay={self.delay_sec*1000:.0f}ms | '
            f'JPEG Q={self.jpeg_quality} | noise={self.noise_std}'
        )

    def image_cb(self, msg: Image):
        now = time.monotonic()
        if (now - self.last_capture) < self.min_period:
            return
        self.last_capture = now

        arr = np.frombuffer(msg.data, dtype=np.uint8).reshape((msg.height, msg.width, 3))
        bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR) if msg.encoding == 'rgb8' else arr.copy()

        # 1) تذبذب إضاءة وتوازن أبيض شبيه بـ OV2640
        if self.awb_drift:
            dt = now - self.t0
            b_gain = 1.0 + 0.08 * math.sin(dt * 0.7)
            g_gain = 1.0 + 0.04 * math.sin(dt * 0.5 + 1.0)
            r_gain = 1.0 + 0.08 * math.cos(dt * 0.6)
            gains = np.array([b_gain, g_gain, r_gain], dtype=np.float32)
            bgr = np.clip(bgr.astype(np.float32) * gains, 0, 255).astype(np.uint8)

        # 2) نويز حساس الكاميرا
        if self.noise_std > 0.0:
            noise = self.rng.normal(0.0, self.noise_std, bgr.shape).astype(np.int16)
            bgr = np.clip(bgr.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        # 3) ضغط JPEG زي بث الـ ESP32-CAM
        ok, enc = cv2.imencode('.jpg', bgr, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality])
        if not ok:
            return
        degraded = cv2.imdecode(enc, cv2.IMREAD_COLOR)

        out = Image()
        out.header = msg.header
        out.height, out.width = degraded.shape[:2]
        out.encoding = 'bgr8'
        out.step = out.width * 3
        out.data = degraded.tobytes()

        self.queue.append((now + self.delay_sec, out))

    def flush_queue(self):
        now = time.monotonic()
        while self.queue and self.queue[0][0] <= now:
            _, out_msg = self.queue.popleft()
            self.pub.publish(out_msg)


def main():
    rclpy.init()
    node = OV2640SimNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
