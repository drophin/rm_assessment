#!/usr/bin/env python3
"""Minimal ROS 2 subscriber for RM assessment task 2.

Subscribes to /image_raw and prints resolution on the first frame,
then prints frames-per-second once per second. Does no recognition.
Run with Daedalus already running in another terminal.
"""
import time

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image


class MinimalSubscriber(Node):
    def __init__(self):
        super().__init__('minimal_subscriber')
        self.count = 0
        self.t0 = time.time()
        self.sub = self.create_subscription(
            Image, '/image_raw', self.cb, 10)

    def cb(self, msg):
        self.count += 1
        if self.count == 1:
            self.get_logger().info(
                f'first frame: width={msg.width} height={msg.height} '
                f'encoding={msg.encoding} step={msg.step}')
        now = time.time()
        if now - self.t0 >= 1.0:
            fps = self.count / (now - self.t0)
            self.get_logger().info(f'fps ~= {fps:.1f}')
            self.count = 0
            self.t0 = now


def main():
    rclpy.init()
    node = MinimalSubscriber()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
