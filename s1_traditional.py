#!/usr/bin/env python3
"""S1 传统路线离线检测脚本。

读取一个帧文件夹（由 extract_frames.py 从 bag 中抽取的图像），
按阈值分割、轮廓提取、灯条配对、绘制检测框的流程处理每一帧，
打印每帧耗时，最后输出平均与最慢单帧耗时，并保存 4 种调试图。

验收指标：检测准确率 >= 0.90，CPU 单帧耗时 <= 8 ms。

依赖：
    pip install opencv-python-headless numpy

用法：
    # 1. 抽帧（见 extract_frames.py），得到 frames/静止/ 这样的文件夹
    # 2. 检测，每次处理一个场景文件夹：
    python3 s1_traditional.py frames/静止
    python3 s1_traditional.py frames/平移 --color red

输出：
    终端每帧一行：帧名、灯条数、配对数、落单灯条数、耗时（毫秒）。
    末尾输出平均单帧耗时与最慢单帧耗时。
    out_xxx/ 文件夹：每帧 4 张调试图（二值图、轮廓图、配对图、检测框图）
    及 results.csv（帧名、灯条数、配对数、落单数、毫秒数）。
    准确率 = 检测框正确的装甲板数 / 测试帧中的装甲板总数，
    总数通过逐张检查检测框图人工计数：框正确记 1，漏检或误检记 0，
    再求比值。漏检与误检示例各保留一张。

颜色说明：
    默认 TARGET_COLOR = "blue"（录制对象为蓝方机器人）。
    若二值图中灯条为黑色、背景为白色，说明颜色选反，
    改用 --color red 重新运行。
"""
import argparse  # 命令行参数解析
import csv
import os
import sys
import time

import cv2
import numpy as np

# 可调参数
TARGET_COLOR = "blue"   # 默认检测蓝色灯条；红方使用 --color red
MIN_AREA = 100          # 轮廓面积下限，小于该值的轮廓不视为灯条
MIN_ASPECT = 2.0        # 灯条高宽比下限
# HSV 颜色范围：H 为色相（0-179），S 为饱和度，V 为亮度。
# 红色在色环两端，分两段区间；蓝色为单段区间。
COLOR_RANGES = {
    "blue": [(np.array([100, 80, 50]), np.array([130, 255, 255]))],
    "red": [(np.array([0, 80, 50]), np.array([10, 255, 255])),
            (np.array([160, 80, 50]), np.array([180, 255, 255]))],
}


def threshold_bars(bgr, color):
    """HSV 阈值分割，输出二值图（灯条为白色，背景为黑色）。"""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)  # 转换到 HSV 颜色空间
    mask = None
    for lo, hi in COLOR_RANGES[color]:  # 红色由两段区间合并，蓝色为单段区间
        part = cv2.inRange(hsv, lo, hi)  # 区间内像素置白，其余置黑
        mask = part if mask is None else cv2.bitwise_or(mask, part)
    kernel = np.ones((3, 3), np.uint8)  # 3x3 结构元
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)  # 开运算去除小噪点
    return mask


def find_bars(mask):
    """提取轮廓，按面积与高宽比筛选灯条。"""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    bars = []  # 每条灯条记录为外接矩形 (x, y, w, h)
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < MIN_AREA:
            continue  # 面积过小，舍弃
        x, y, w, h = cv2.boundingRect(cnt)
        if h < MIN_ASPECT * max(w, 1):
            continue  # 高宽比不足，舍弃
        bars.append((x, y, w, h))
    bars.sort(key=lambda b: b[0])  # 按 x 坐标升序排列
    return bars


def pair_bars(bars):
    """灯条配对：高度相近、上下对齐、横向间距合适的两条灯条构成一个装甲板。

    未配对的灯条单独返回。
    """
    pairs = []
    used = [False] * len(bars)
    for i in range(len(bars)):
        if used[i]:
            continue
        x1, y1, w1, h1 = bars[i]
        cx1, cy1 = x1 + w1 / 2, y1 + h1 / 2
        for j in range(i + 1, len(bars)):
            if used[j]:
                continue
            x2, y2, w2, h2 = bars[j]
            cx2, cy2 = x2 + w2 / 2, y2 + h2 / 2
            avg_h = (h1 + h2) / 2
            if not (0.5 <= h1 / max(h2, 1) <= 2.0):
                continue  # 高度比超出范围
            if abs(cy1 - cy2) > 0.5 * avg_h:
                continue  # 中心高度差超出范围
            dx = abs(cx2 - cx1)
            if not (0.5 * avg_h <= dx <= 5 * avg_h):
                continue  # 中心间距超出范围
            used[i] = used[j] = True
            # 装甲板框为包围两条灯条的最小矩形
            x = min(x1, x2)
            y = min(y1, y2)
            w = max(x1 + w1, x2 + w2) - x
            h = max(y1 + h1, y2 + h2) - y
            pairs.append((x, y, w, h))
            break
    unpaired = [b for b, u in zip(bars, used) if not u]
    return pairs, unpaired


def main():
    parser = argparse.ArgumentParser(description="S1 传统路线离线检测")
    parser.add_argument("frames_dir", help="帧文件夹，如 frames/静止")
    parser.add_argument("--color", default=TARGET_COLOR,
                        choices=["blue", "red"], help="灯条颜色，默认 blue")
    parser.add_argument("--out", default=None, help="输出文件夹，默认 out_帧文件夹名")
    args = parser.parse_args()

    files = sorted(f for f in os.listdir(args.frames_dir)
                   if f.lower().endswith((".jpg", ".png", ".ppm", ".bmp")))
    if not files:
        print(f"文件夹 {args.frames_dir} 里没有图片，请先运行 extract_frames.py 抽帧。")
        sys.exit(1)

    out_dir = args.out or ("out_" + os.path.basename(
        os.path.normpath(args.frames_dir)))
    os.makedirs(out_dir, exist_ok=True)

    times_ms = []  # 每帧耗时（毫秒）
    rows = []      # results.csv 数据行
    for name in files:
        path = os.path.join(args.frames_dir, name)
        bgr = cv2.imread(path)
        if bgr is None:
            print(f"{name}: 无法读取，已跳过")
            continue
        t0 = time.perf_counter()  # 计时起点
        mask = threshold_bars(bgr, args.color)   # 阈值分割
        bars = find_bars(mask)                   # 灯条检测
        pairs, unpaired = pair_bars(bars)        # 灯条配对
        ms = (time.perf_counter() - t0) * 1000  # 单帧耗时（毫秒）
        times_ms.append(ms)
        rows.append([name, len(bars), len(pairs), len(unpaired), f"{ms:.2f}"])
        print(f"{name}: 灯条 {len(bars)} 个，配对 {len(pairs)} 对，"
              f"落单 {len(unpaired)} 个，{ms:.2f} ms")

        # 保存 4 张调试图
        stem = os.path.splitext(name)[0]
        cv2.imwrite(os.path.join(out_dir, stem + "_binary.png"), mask)
        contour_img = bgr.copy()
        for (x, y, w, h) in bars:
            cv2.rectangle(contour_img, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.imwrite(os.path.join(out_dir, stem + "_contours.png"), contour_img)
        pair_img = bgr.copy()
        for (x, y, w, h) in bars:
            cv2.rectangle(pair_img, (x, y), (x + w, y + h), (0, 255, 0), 2)
        for (x, y, w, h) in unpaired:
            cv2.rectangle(pair_img, (x, y), (x + w, y + h), (0, 0, 255), 2)
        cv2.imwrite(os.path.join(out_dir, stem + "_pairs.png"), pair_img)
        final_img = bgr.copy()
        for (x, y, w, h) in pairs:  # 检测框
            cv2.rectangle(final_img, (x, y), (x + w, y + h), (0, 255, 0), 3)
        cv2.imwrite(os.path.join(out_dir, stem + "_final.png"), final_img)

    with open(os.path.join(out_dir, "results.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["frame", "bars", "pairs", "unpaired", "ms"])
        writer.writerows(rows)

    avg = sum(times_ms) / len(times_ms)
    worst = max(times_ms)
    print(f"\n共 {len(times_ms)} 帧，平均单帧 {avg:.2f} ms，最慢一帧 {worst:.2f} ms")
    # 首帧存在预热耗时，统计时排除首帧
    steady = times_ms[1:] if len(times_ms) > 1 else times_ms
    s_avg = sum(steady) / len(steady)
    s_worst = max(steady)
    print(f"去掉第一帧后：平均 {s_avg:.2f} ms，最慢 {s_worst:.2f} ms")
    print(f"验收：单帧 <= 8 ms；{'通过' if s_worst <= 8 else '未通过'}")
    print(f"图和 results.csv 在 {out_dir}/ 里，准确率需按检测框图逐帧统计。")


if __name__ == "__main__":
    main()
