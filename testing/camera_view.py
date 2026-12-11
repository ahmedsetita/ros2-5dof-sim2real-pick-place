import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image


class CameraViewer(Node):
    def __init__(self):
        super().__init__('fc_camera_viewer')
        self.frame = None
        self.create_subscription(Image, '/fc/debug_image', self.cb, 10)
        self.get_logger().info('Camera window ready! Listening on /fc/debug_image (press Q to quit)')

    def cb(self, msg: Image):
        arr = np.frombuffer(msg.data, dtype=np.uint8).reshape((msg.height, msg.width, 3))
        if msg.encoding == 'rgb8':
            self.frame = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        else:
            self.frame = arr.copy()


def main():
    rclpy.init()
    node = CameraViewer()
    win = 'Eye-in-Hand Camera | YOLOv8n Live'
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 640, 480)

    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.02)
            if node.frame is not None:
                img = node.frame.copy()
                # خط سنتر خفيف عشان يبان الـ Visual Servoing في الفيديو
                h, w = img.shape[:2]
                cv2.line(img, (w // 2 - 14, h // 2), (w // 2 + 14, h // 2), (255, 255, 255), 1)
                cv2.line(img, (w // 2, h // 2 - 14), (w // 2, h // 2 + 14), (255, 255, 255), 1)
                cv2.imshow(win, img)
            if (cv2.waitKey(10) & 0xFF) == ord('q'):
                break
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
