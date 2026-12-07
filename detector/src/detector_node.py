#!/usr/bin/env python3
import time

import cv2
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

from cv_bridge import CvBridge
from sensor_msgs.msg import Image
from ultralytics import YOLO
from vision_msgs.msg import (
    Detection2D,
    Detection2DArray,
    ObjectHypothesisWithPose,
)


class DetectorNode(Node):
    def __init__(self):
        super().__init__("detector")

        self.bridge = CvBridge()

        # Pretrained YOLOv8 nano model. Ultralytics downloads the weights
        # automatically the first time they are needed.
        self.model = YOLO("yolov8n.pt")

        self.confidence_threshold = 0.40
        self.minimum_interval = 1.0 / 3.0
        self.last_inference_time = 0.0

        self.detection_publisher = self.create_publisher(
            Detection2DArray,
            "/detections",
            10,
        )
        self.annotated_image_publisher = self.create_publisher(
            Image,
            "/detections/image",
            10,
        )

        self.image_subscription = self.create_subscription(
            Image,
            "/rgbd_camera/image",
            self.image_callback,
            qos_profile_sensor_data,
        )

        self.get_logger().info(
            "YOLO detector listening on /rgbd_camera/image; "
            "publishing on /detections and /detections/image"
        )

    def image_callback(self, image_msg):
        now = time.monotonic()
        if now - self.last_inference_time < self.minimum_interval:
            return

        self.last_inference_time = now

        try:
            image = self.bridge.imgmsg_to_cv2(
                image_msg,
                desired_encoding="bgr8",
            )

            result = self.model.predict(
                source=image,
                classes=[0],  # "person" in the pretrained COCO model
                conf=self.confidence_threshold,
                imgsz=640,
                device="cpu",
                verbose=False,
            )[0]

            annotated_image = image.copy()
            detections_msg = Detection2DArray()
            detections_msg.header = image_msg.header

            for box in result.boxes:
                confidence = float(box.conf.item())
                if confidence <= self.confidence_threshold:
                    continue

                x1, y1, x2, y2 = box.xyxy[0].cpu().tolist()

                detection = Detection2D()
                detection.header = image_msg.header
                detection.bbox.center.position.x = (x1 + x2) / 2.0
                detection.bbox.center.position.y = (y1 + y2) / 2.0
                detection.bbox.center.theta = 0.0
                detection.bbox.size_x = x2 - x1
                detection.bbox.size_y = y2 - y1

                hypothesis = ObjectHypothesisWithPose()
                hypothesis.hypothesis.class_id = "person"
                hypothesis.hypothesis.score = confidence
                detection.results.append(hypothesis)

                detections_msg.detections.append(detection)

                pt1 = (int(round(x1)), int(round(y1)))
                pt2 = (int(round(x2)), int(round(y2)))
                cv2.rectangle(annotated_image, pt1, pt2, (0, 255, 0), 2)
                label_y = max(pt1[1] - 10, 15)
                cv2.putText(
                    annotated_image,
                    f"person {confidence:.2f}",
                    (pt1[0], label_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 0),
                    2,
                )

            self.detection_publisher.publish(detections_msg)

            annotated_msg = self.bridge.cv2_to_imgmsg(
                annotated_image,
                encoding="bgr8",
            )
            annotated_msg.header = image_msg.header
            self.annotated_image_publisher.publish(annotated_msg)

        except Exception as error:
            self.get_logger().error(f"Failed to process camera image: {error}")


def main(args=None):
    rclpy.init(args=args)
    node = DetectorNode()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()