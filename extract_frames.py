#!/usr/bin/env python3
"""从 bag 中抽取图像帧的 ROS 2 节点。

订阅 /image_raw，每隔 N 帧保存一张 .ppm 图像。
bag 中记录的是原始图像消息，直接保存为图像文件，
无需使用 ros2 bag 自带的导出功能。

用法（两个终端，无需启动 Daedalus，播放 bag 即可）：
    # 终端 1：播放 bag（先切换到 bag 文件夹的上一级目录）
    source /opt/ros/jazzy/setup.bash
    ros2 bag play <bag 文件夹名>

    # 终端 2：抽帧，每 10 帧保存 1 张（35 帧/秒时约每秒保存 3-4 张）
    source /opt/ros/jazzy/setup.bash
    python3 extract_frames.py frames/静止 --every 10

    # 播放结束后按 Ctrl+C 停止终端 2，再查看 frames/静止/ 中的帧数。
    # 每个场景单独播放、单独抽取，文件夹按场景分别命名：
    # frames/静止、frames/平移、frames/自转、frames/绕行、frames/遮挡。
    # 20 秒的场景、每 10 帧保存 1 张，约 70 张。

注意：图像消息为 rgb8 格式（R、G、B 顺序），.ppm 按此顺序写入；
s1_traditional.py 读取时转换为 BGR。
"""
import argparse
import os
import sys

import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image


class FrameExtractor(Node):
    """订阅 /image_raw 并定期保存图像帧的节点。"""

    def __init__(self, out_dir, every):
        super().__init__('frame_extractor')
        self.out_dir = out_dir
        self.every = every
        self.count = 0      # 已接收帧数
        self.saved = 0      # 已保存帧数
        os.makedirs(out_dir, exist_ok=True)
        self.sub = self.create_subscription(Image, '/image_raw', self.cb, 10)

    def cb(self, msg):
        self.count += 1
        if self.count % self.every != 0:
            return  # 仅保存每第 N 帧
        # msg.data 为原始字节数据，rgb8 每像素 3 字节（R、G、B），
        # 按（高、宽、3）排列。
        arr = np.frombuffer(msg.data, dtype=np.uint8)
        arr = arr.reshape((msg.height, msg.width, 3))
        name = os.path.join(self.out_dir, f"frame_{self.saved:04d}.ppm")
        # PPM 格式：文件头三行为格式、宽高、最大值，
        # 其后为原始像素数据，无需额外依赖。
        with open(name, "wb") as f:
            f.write(f"P6\n{msg.width} {msg.height}\n255\n".encode())
            f.write(arr.tobytes())
        self.saved += 1
        if self.saved == 1:
            self.get_logger().info(
                f'first frame saved: {msg.width}x{msg.height} -> {name}')
        elif self.saved % 10 == 0:
            self.get_logger().info(f'saved {self.saved} frames')


def main():
    parser = argparse.ArgumentParser(description="从 /image_raw 抽帧存图")
    parser.add_argument("out_dir", help="存图文件夹，如 frames/静止")
    parser.add_argument("--every", type=int, default=10,
                        help="每隔几帧存 1 张，默认 10")
    args = parser.parse_args()
    if args.every < 1:
        print("--every 至少是 1")
        sys.exit(1)
    rclpy.init()
    node = FrameExtractor(args.out_dir, args.every)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        print(f"共收到 {node.count} 帧，存了 {node.saved} 张到 {args.out_dir}/")
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
