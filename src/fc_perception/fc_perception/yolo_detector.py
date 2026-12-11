import os
import sys

VENV_SITE = '/data/venvs/fc/lib/python3.10/site-packages'
if os.path.isdir(VENV_SITE) and VENV_SITE not in sys.path:
    sys.path.insert(0, VENV_SITE)

import json
import time
import cv2
import numpy as np
import rclpy
import torch
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String
from tf2_ros import Buffer, TransformListener
from ultralytics import YOLO

COLORS_BGR = {
    'red_box':   (0, 0, 255),
    'green_box': (0, 220, 0),
    'blue_box':  (255, 120, 0),
}


def quat_to_rot_matrix(x: float, y: float, z: float, w: float) -> np.ndarray:
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w),       2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w),       1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w),       2.0 * (y * z + x * w),       1.0 - 2.0 * (x * x + y * y)],
    ], dtype=np.float64)


class YoloBoxDetector(Node):
    def __init__(self):
        super().__init__('fc_yolo_detector')
        self.declare_parameter('weights', '/data/models/fc/v1/weights/best.pt')
        self.declare_parameter('image_topic', '/arm_cam/image')
        self.declare_parameter('box_z_plane', 0.025)
        self.declare_parameter('conf', 0.50)
        self.declare_parameter('roi_x_min', -10.0)

        weights = str(self.get_parameter('weights').value)
        img_topic = str(self.get_parameter('image_topic').value)
        self.box_z = float(self.get_parameter('box_z_plane').value)
        self.conf = float(self.get_parameter('conf').value)
        self.roi_x_min = float(self.get_parameter('roi_x_min').value)

        self.use_cuda = torch.cuda.is_available()
        self.device = 0 if self.use_cuda else 'cpu'
        self.use_half = self.use_cuda and weights.endswith('.pt')

        self.get_logger().info(f'Loading YOLO weights: {weights} (device={self.device}, fp16={self.use_half})')
        self.model = YOLO(weights)
        # تسخين سريع للموديل على كارت الشاشة عشان أول فريم ميتأخرش
        self.model.predict(np.zeros((480, 640, 3), dtype=np.uint8), device=self.device, verbose=False)

        self.fx = self.fy = self.cx = self.cy = None
        self.last_log = 0.0

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.create_subscription(CameraInfo, '/fc_cam/camera_info', self.info_cb, 10)
        self.create_subscription(Image, img_topic, self.image_cb, 10)

        self.det_pub = self.create_publisher(String, '/fc/detected_boxes', 10)
        self.dbg_pub = self.create_publisher(Image, '/fc/debug_image', 10)
        self.get_logger().info(f'YoloBoxDetector ready! Listening on {img_topic}')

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

        t0 = time.perf_counter()
        results = self.model.predict(
            bgr, conf=self.conf, device=self.device, verbose=False
        )
        infer_ms = (time.perf_counter() - t0) * 1000.0

        try:
            tf = self.tf_buffer.lookup_transform('world', 'camera_optical_frame', Time.from_msg(msg.header.stamp))
            t = tf.transform.translation
            q = tf.transform.rotation
            R = quat_to_rot_matrix(q.x, q.y, q.z, q.w)
            cam_w = np.array([t.x, t.y, t.z], dtype=np.float64)
        except Exception:
            R = cam_w = None

        detected = {}
        r0 = results[0]
        if r0.boxes is not None and len(r0.boxes) > 0:
            for box in r0.boxes:
                cls_id = int(box.cls[0].item())
                conf = float(box.conf[0].item())
                name = r0.names[cls_id]
                x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
                u = (x1 + x2) / 2.0
                v = (y1 + y2) / 2.0

                # لو لقى نفس اللون مرتين، احتفظ بالثقة الأعلى
                if name in detected and detected[name]['conf'] >= conf:
                    continue

                if R is not None:
                    xy = self.pixel_to_world(u, v, R, cam_w)
                    if xy is None:
                        continue
                    wx, wy = xy
                    if wx < self.roi_x_min:
                        continue
                    detected[name] = {
                        'x': wx, 'y': wy, 'u': u, 'v': v,
                        'w': x2 - x1, 'h': y2 - y1, 'conf': conf,
                    }
                    color = COLORS_BGR.get(name, (0, 255, 255))
                    cv2.rectangle(bgr, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
                    cv2.circle(bgr, (int(u), int(v)), 4, (0, 255, 255), -1)
                    cv2.putText(
                        bgr, f'{name} {conf:.2f} ({wx:.2f},{wy:.2f})',
                        (max(5, int(x1)), max(18, int(y1) - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 2,
                    )

        cv2.putText(
            bgr, f'YOLOv8n FP16 | {infer_ms:.1f} ms',
            (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2,
        )

        out = String()
        out.data = json.dumps(detected)
        self.det_pub.publish(out)

        now = time.time()
        if now - self.last_log >= 2.0:
            self.last_log = now
            summary = ', '.join(f"{k}:{v['conf']:.2f}@({v['x']:.3f},{v['y']:.3f})" for k, v in detected.items())
            self.get_logger().info(f'[{infer_ms:.1f}ms] {summary if summary else "none"}')

        dbg = Image()
        dbg.header = msg.header
        dbg.height, dbg.width = bgr.shape[:2]
        dbg.encoding = 'bgr8'
        dbg.step = dbg.width * 3
        dbg.data = bgr.tobytes()
        self.dbg_pub.publish(dbg)


def main():
    rclpy.init()
    node = YoloBoxDetector()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
