import json
import time
import numpy as np
import cv2
import rclpy
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import Image, CameraInfo
from std_msgs.msg import String
from tf2_ros import Buffer, TransformListener


COLOR_RANGES = {
    'red_box': {
        'ranges': [((0, 50, 40), (12, 255, 255)), ((165, 50, 40), (180, 255, 255))],
        'bgr': (0, 0, 255),
    },
    'green_box': {
        'ranges': [((35, 50, 40), (85, 255, 255))],
        'bgr': (0, 220, 0),
    },
    'blue_box': {
        'ranges': [((95, 50, 40), (135, 255, 255))],
        'bgr': (255, 120, 0),
    },
}


def quat_to_rot_matrix(x: float, y: float, z: float, w: float) -> np.ndarray:
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w),       2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w),       1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w),       2.0 * (y * z + x * w),       1.0 - 2.0 * (x * x + y * y)],
    ], dtype=np.float64)


class MultiBoxDetector(Node):
    def __init__(self):
        super().__init__('fc_box_detector')
        self.declare_parameter('box_z_plane', 0.025)
        self.declare_parameter('min_area', 80.0)
        self.declare_parameter('image_topic', '/fc_cam/image')
        self.box_z = float(self.get_parameter('box_z_plane').value)
        self.min_area = float(self.get_parameter('min_area').value)

        self.fx = self.fy = self.cx = self.cy = None
        self.last_log = 0.0

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.create_subscription(CameraInfo, '/fc_cam/camera_info', self.info_cb, 10)
        img_topic = str(self.get_parameter('image_topic').value)
        self.create_subscription(Image, img_topic, self.image_cb, 10)

        self.det_pub = self.create_publisher(String, '/fc/detected_boxes', 10)
        self.dbg_pub = self.create_publisher(Image, '/fc/debug_image', 10)
        self.get_logger().info('MultiBoxDetector (red/green/blue) started. Waiting for image topic...')

    def info_cb(self, msg: CameraInfo):
        if self.fx is None:
            self.fx = float(msg.k[0])
            self.fy = float(msg.k[4])
            self.cx = float(msg.k[2])
            self.cy = float(msg.k[5])
            self.get_logger().info(f'Intrinsics loaded: fx={self.fx:.1f}, fy={self.fy:.1f}')

    def pixel_to_world(self, u: float, v: float, R: np.ndarray, cam_w: np.ndarray):
        ray_opt = np.array([(u - self.cx) / self.fx, (v - self.cy) / self.fy, 1.0], dtype=np.float64)
        ray_w = R @ ray_opt
        if ray_w[2] >= -0.08:
            return None
        scale = (self.box_z - cam_w[2]) / ray_w[2]
        if scale <= 0.02 or scale > 2.0:
            return None
        hit = cam_w + scale * ray_w
        return float(hit[0]), float(hit[1])

    def image_cb(self, msg: Image):
        if self.fx is None:
            return

        arr = np.frombuffer(msg.data, dtype=np.uint8).reshape((msg.height, msg.width, 3))
        bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR) if msg.encoding == 'rgb8' else arr.copy()
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

        try:
            tf = self.tf_buffer.lookup_transform('world', 'camera_optical_frame', Time())
            t = tf.transform.translation
            q = tf.transform.rotation
            R = quat_to_rot_matrix(q.x, q.y, q.z, q.w)
            cam_w = np.array([t.x, t.y, t.z], dtype=np.float64)
        except Exception:
            R = cam_w = None

        detected = {}
        kernel = np.ones((3, 3), np.uint8)

        for name, cfg in COLOR_RANGES.items():
            mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
            for lo, hi in cfg['ranges']:
                mask = cv2.bitwise_or(mask, cv2.inRange(hsv, np.array(lo), np.array(hi)))
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                continue
            c = max(contours, key=cv2.contourArea)
            area = float(cv2.contourArea(c))
            if area < self.min_area:
                continue

            M = cv2.moments(c)
            if M['m00'] <= 0:
                continue
            u = float(M['m10'] / M['m00'])
            v = float(M['m01'] / M['m00'])

            if R is not None:
                xy = self.pixel_to_world(u, v, R, cam_w)
                if xy is not None:
                    wx, wy = xy
                    detected[name] = {'x': wx, 'y': wy, 'u': u, 'v': v, 'area': area}
                    x, y, w, h = cv2.boundingRect(c)
                    cv2.rectangle(bgr, (x, y), (x + w, y + h), cfg['bgr'], 2)
                    cv2.circle(bgr, (int(u), int(v)), 4, (0, 255, 255), -1)
                    cv2.putText(
                        bgr, f'{name} ({wx:.2f},{wy:.2f})',
                        (max(5, x - 10), max(18, y - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, cfg['bgr'], 2,
                    )

        out = String()
        out.data = json.dumps(detected)
        self.det_pub.publish(out)

        now = time.time()
        if now - self.last_log >= 2.0:
            self.last_log = now
            summary = ', '.join(f"{k}:({v['x']:.3f},{v['y']:.3f})" for k, v in detected.items())
            self.get_logger().info(f'Visible -> {summary if summary else "none"}')

        dbg = Image()
        dbg.header = msg.header
        dbg.height, dbg.width = bgr.shape[:2]
        dbg.encoding = 'bgr8'
        dbg.step = dbg.width * 3
        dbg.data = bgr.tobytes()
        self.dbg_pub.publish(dbg)


def main():
    rclpy.init()
    node = MultiBoxDetector()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
