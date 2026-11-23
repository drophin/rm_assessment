#!/usr/bin/env python3
"""最小订阅节点 · 带注释版（给宝看类用）。

和 minimal_subscriber.py 功能完全一样：订阅 /image_raw，
第一帧打印分辨率，之后每秒打印一次帧率，不做识别。
区别只是每段都写了“这行在干什么”+“对应 C++ 里的什么”。

用法不变（Daedalus 要先在另一个终端开着）：
    source /opt/ros/jazzy/setup.bash
    python3 minimal_subscriber_annotated.py

对照 C++ 看，重点就三样：类、__init__（构造函数）、self（就是 this）。
"""
import time  # 计时用的，跟 C++ 里 <ctime> 的 time() 一个意思

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
# 上面这三行 import = C++ 的 #include：把别人写好的东西拿来用。
# rclpy 是 ROS 2 的 Python 库；Node 是现成的“节点”类；
# Image 是图像消息类型（对应 /image_raw 里每帧数据的格式）。


# ===== 1. 类：节点本身就是一个类 =====
# 对应 C++：class MinimalSubscriber : public Node { ... };
# 冒号 + Node 的意思是继承：我的节点是一种 ROS 节点，
# Node 已经会的能力（建订阅、打日志……）直接拿来用，不用自己写。
class MinimalSubscriber(Node):

    # ===== 2. __init__：构造函数 =====
    # 对应 C++：MinimalSubscriber() { ... }
    # 创建节点对象时自动先跑它。self 是第一个参数，
    # 相当于 C++ 里的 this（指“节点自己”），Python 必须显式写出来。
    def __init__(self):
        # super().__init__(...)：先调用父类 Node 的构造函数，
        # 给节点起名字 'minimal_subscriber'。对应 C++ 构造函数的初始化列表。
        super().__init__('minimal_subscriber')

        # 下面两个是“成员变量”，挂在 self 上，整个类的方法都能用：
        # 对应 C++ 结构体/类里的成员，或者你学过的结构体字段。
        self.count = 0          # 已经收到的帧数计数器
        self.t0 = time.time()   # 计时起点（秒），用来算帧率

        # 建订阅：订阅 /image_raw，收到一帧图像就调用 self.cb。
        # 对应 C++：把回调函数注册给订阅器；队列深度 10 = 最多攒 10 帧。
        # self.sub 把订阅对象存起来，防止被回收（Python 里不存会被当垃圾清掉）。
        self.sub = self.create_subscription(
            Image, '/image_raw', self.cb, 10)

    # ===== 3. 方法：类里面的函数 =====
    # 对应 C++：类里面的成员函数。第一个参数永远是 self（this）。
    # cb 是回调函数：话题一来消息，ROS 自动调它，并把那帧图像作为 msg 传进来。
    def cb(self, msg):
        self.count += 1  # 计数器 +1（对应 C++ 的 self.count++）

        # 第一帧：打印分辨率、编码格式、每行字节数。
        # msg.width / msg.height 等就是图像消息里的字段，
        # 类比 C++ 结构体成员的访问：msg->width（这里用点号）。
        if self.count == 1:
            self.get_logger().info(
                f'first frame: width={msg.width} height={msg.height} '
                f'encoding={msg.encoding} step={msg.step}')
            # f'...' 是格式化字符串，对应 C++ 里拼字符串输出；
            # msg.width 直接嵌在 {} 里，不用手动转字符串。

        # 每过 1 秒打印一次帧率：帧数 / 经过的秒数。
        now = time.time()
        if now - self.t0 >= 1.0:
            fps = self.count / (now - self.t0)
            self.get_logger().info(f'fps ~= {fps:.1f}')  # {fps:.1f} = 保留 1 位小数
            self.count = 0   # 计数器清零，下一秒重新数
            self.t0 = now    # 计时起点挪到现在


# ===== 4. main：程序入口（对应 C++ 的 main 函数）=====
def main():
    rclpy.init()                    # 初始化 ROS 2（对应 rclcpp::init）
    node = MinimalSubscriber()      # 创建节点对象，这时 __init__ 自动跑
    try:
        rclpy.spin(node)            # 让节点一直转着收消息，直到 Ctrl+C
    except KeyboardInterrupt:       # 按 Ctrl+C 时走这里，干净退出
        pass
    finally:
        node.destroy_node()         # 销毁节点
        rclpy.shutdown()            # 关闭 ROS 2


# 只有直接运行这个文件时才进 main；被别的文件 import 时不进。
# 对应 C++ 没有直接对应物，知道“这是入口开关”就行。
if __name__ == '__main__':
    main()
