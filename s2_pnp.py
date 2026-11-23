#!/usr/bin/env python3
"""S2 PnP 观察器离线脚本。

读取一个帧文件夹（由 extract_frames.py 从 bag 中抽取的图像），
先按 S1 的方法检测装甲板（阈值分割、轮廓提取、灯条配对），
再对每个装甲板求解 PnP，输出距离与横向角。

参数来源：
- 装甲板三维模型取自 autoaim_sentry_2025 的 pnp_solver.hpp：
  小装甲板宽 0.136 米、高 0.05603 米，大装甲板宽 0.231 米、高相同。
  四个角点顺序为左上、左下、右下、右上，
  对应三维点 (0, +W/2, +H/2)、(0, +W/2, -H/2)、(0, -W/2, -H/2)、(0, -W/2, +H/2)。
- 求解方法与 pnp_solver 一致：cv2.solvePnPGeneric + SOLVEPNP_IPPE，
  得到两个解，取重投影误差较小的解。
- 相机内参来自 2026-11-22 实测的 /camera_info：
  fx = fy = 1158.82，cx = 640，cy = 480，畸变系数全为 0。
- 坐标换算与 pnp_solver 一致：OpenCV 相机系（右 x，下 y，前 z）转换至
  tf 系（前 x，左 y，上 z），即 t_tf = (tz, -tx, -ty)。
  距离 = tvec 的长度（米），横向角 yaw = atan2(y_tf, x_tf)（度），
  俯仰角 pitch = atan2(z_tf, x_tf)（度）。

依赖：
    pip install opencv-python-headless numpy

用法：
    # 1. 抽帧（见 extract_frames.py），得到 frames/静止/ 这样的文件夹
    # 2. 求解 PnP，每次处理一个场景文件夹：
    python3 s2_pnp.py frames/静止
    python3 s2_pnp.py frames/平移 --color red
    python3 s2_pnp.py frames/静止 --armor big

输出：
    终端每帧一行：帧名、距离（米）、横向角（度）、重投影误差（像素）、耗时（毫秒）。
    无装甲板的帧输出配对数与解算数均为 0，不中断处理。
    末尾输出汇总：距离与横向角的平均值和标准差、
    平均重投影误差、平均与最慢单帧耗时（排除首帧预热后）。
    out_s2_xxx/ 文件夹：每帧一张标注距离与横向角的可视化图、
    results.csv 及 summary.json。
    验收指标：距离误差 <= 5%，横向角误差 <= 1 度。
    注意：本脚本输出距离与横向角本身，以及静止场景下的
    稳定性（距离标准差 / 平均值）；绝对的 5% 误差需与蓝方
    机器人在 /tf 中的真值比对，该步骤尚未接入。
"""
import argparse  # 命令行参数解析
import csv
import json
import math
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

# 相机内参（2026-11-22 实测 /camera_info 的 K）
FX = 1158.82
FY = 1158.82
CX = 640.0
CY = 480.0
CAM_MATRIX = np.array([[FX, 0.0, CX],
                       [0.0, FY, CY],
                       [0.0, 0.0, 1.0]], dtype=np.float64)
DIST_COEFFS = np.zeros(5, dtype=np.float64)  # 畸变系数全为 0

# 装甲板三维模型（autoaim_sentry_2025 pnp_solver.hpp，单位：米）
SMALL_WIDTH = 0.136    # 小装甲板宽
BIG_WIDTH = 0.231      # 大装甲板宽
HEIGHT = 0.05603       # 灯条长度（高）
# 四个角点顺序：左上、左下、右下、右上；坐标系为前 x、左 y、上 z。
SMALL_POINTS = np.array([
    [0.0, SMALL_WIDTH / 2, HEIGHT / 2],
    [0.0, SMALL_WIDTH / 2, -HEIGHT / 2],
    [0.0, -SMALL_WIDTH / 2, -HEIGHT / 2],
    [0.0, -SMALL_WIDTH / 2, HEIGHT / 2],
], dtype=np.float64)
BIG_POINTS = np.array([
    [0.0, BIG_WIDTH / 2, HEIGHT / 2],
    [0.0, BIG_WIDTH / 2, -HEIGHT / 2],
    [0.0, -BIG_WIDTH / 2, -HEIGHT / 2],
    [0.0, -BIG_WIDTH / 2, HEIGHT / 2],
], dtype=np.float64)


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


def pair_corners(pair, bars):
    """由一对灯条的外接矩形求装甲板的四个角点。

    左灯条为中心 x 较小的灯条，右灯条为中心 x 较大的灯条。
    角点顺序与 pnp_solver.hpp 的三维点顺序一一对应：
    左上、左下、右下、右上。
    每个灯条取中心线的上下两端：上端 y 为矩形顶，下端 y 为矩形底。
    按像素中心计算：高 h 行像素的首末行中心间距为 h - 1 像素，
    故下端 y = 顶 + h - 1；中心 x 同理为左 + (w - 1) / 2。
    """
    x, y, w, h = pair
    # 筛选中心点位于该框内的灯条
    inside = []
    for b in bars:
        bx, by, bw, bh = b
        cx, cy = bx + (bw - 1) / 2, by + (bh - 1) / 2
        if x - 1 <= cx <= x + w + 1 and y - 1 <= cy <= y + h + 1:
            inside.append(b)
    if len(inside) != 2:
        return None  # 框内灯条数不为 2，该配对无效
    inside.sort(key=lambda b: b[0] + (b[2] - 1) / 2)  # 按中心 x 升序排列
    (lx, ly, lw, lh), (rx, ry, rw, rh) = inside
    tl = (lx + (lw - 1) / 2, ly)
    bl = (lx + (lw - 1) / 2, ly + lh - 1)
    br = (rx + (rw - 1) / 2, ry + rh - 1)
    tr = (rx + (rw - 1) / 2, ry)
    return np.array([tl, bl, br, tr], dtype=np.float64)


def solve_one_armor(img_pts, obj_pts):
    """对一个装甲板求解 PnP，返回（距离、横向角、俯仰角、重投影误差）。

    方法与 pnp_solver 一致：solvePnPGeneric + SOLVEPNP_IPPE，得到两个解，
    取重投影误差较小的解。距离单位为米，角度单位为度。
    """
    retval, rvecs, tvecs, reproj_errs = cv2.solvePnPGeneric(
        obj_pts, img_pts, CAM_MATRIX, DIST_COEFFS,
        flags=cv2.SOLVEPNP_IPPE)
    if not retval or len(tvecs) == 0:
        return None
    # 取重投影误差较小的解（OpenCV 5 返回的误差为数组，先展平为数值）
    errs = [float(np.asarray(e).reshape(-1)[0]) for e in reproj_errs]
    best = int(np.argmin(errs))
    tvec = tvecs[best].reshape(3)
    reproj = errs[best]
    # OpenCV 相机系（右 x，下 y，前 z）转换至 tf 系（前 x，左 y，上 z）：
    # t_tf = (tz, -tx, -ty)，与 pnp_solver 的换算一致。
    tx, ty, tz = float(tvec[0]), float(tvec[1]), float(tvec[2])
    x_tf, y_tf, z_tf = tz, -tx, -ty
    distance = math.sqrt(x_tf ** 2 + y_tf ** 2 + z_tf ** 2)
    yaw = math.degrees(math.atan2(y_tf, x_tf))
    pitch = math.degrees(math.atan2(z_tf, x_tf))
    return distance, yaw, pitch, reproj


def main():
    parser = argparse.ArgumentParser(description="S2 PnP 观察器离线脚本")
    parser.add_argument("frames_dir", help="帧文件夹，如 frames/静止")
    parser.add_argument("--color", default=TARGET_COLOR,
                        choices=["blue", "red"], help="灯条颜色，默认 blue")
    parser.add_argument("--armor", default="small",
                        choices=["small", "big"],
                        help="装甲板大小，默认 small（步兵）")
    parser.add_argument("--out", default=None, help="输出文件夹，默认 out_s2_帧文件夹名")
    args = parser.parse_args()

    obj_pts = SMALL_POINTS if args.armor == "small" else BIG_POINTS

    files = sorted(f for f in os.listdir(args.frames_dir)
                   if f.lower().endswith((".jpg", ".png", ".ppm", ".bmp")))
    if not files:
        print(f"文件夹 {args.frames_dir} 里没有图片，请先运行 extract_frames.py 抽帧。")
        sys.exit(1)

    out_dir = args.out or ("out_s2_" + os.path.basename(
        os.path.normpath(args.frames_dir)))
    os.makedirs(out_dir, exist_ok=True)

    times_ms = []   # 每帧耗时（毫秒）
    rows = []       # results.csv 数据行
    distances = []  # 各帧首个装甲板的距离（用于汇总统计）
    yaws = []       # 各帧首个装甲板的横向角
    reprojs = []    # 各帧首个装甲板的重投影误差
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
        results = []  # 本帧各装甲板的求解结果
        for pair in pairs:
            img_pts = pair_corners(pair, bars)
            if img_pts is None:
                continue
            solved = solve_one_armor(img_pts, obj_pts)
            if solved is None:
                continue
            results.append((pair, solved))
        ms = (time.perf_counter() - t0) * 1000
        times_ms.append(ms)

        stem = os.path.splitext(name)[0]
        vis = bgr.copy()
        if not results:
            print(f"{name}: {len(pairs)} 对，0 个解出 PnP，{ms:.2f} ms")
            rows.append([name, len(bars), len(pairs), 0, "", "", "", "", f"{ms:.2f}"])
        else:
            for (pair, (distance, yaw, pitch, reproj)) in results:
                x, y, w, h = pair
                cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 0), 3)
                text = f"d={distance:.2f}m yaw={yaw:.2f}deg"
                cv2.putText(vis, text, (x, max(y - 10, 20)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            d0, y0, p0, r0 = results[0][1]
            distances.append(d0)
            yaws.append(y0)
            reprojs.append(r0)
            print(f"{name}: {len(pairs)} 对，d={d0:.3f} m，yaw={y0:.2f} 度，"
                  f"pitch={p0:.2f} 度，重投影误差 {r0:.2f} 像素，{ms:.2f} ms")
            rows.append([name, len(bars), len(pairs), len(results),
                         f"{d0:.3f}", f"{y0:.2f}", f"{p0:.2f}", f"{r0:.2f}",
                         f"{ms:.2f}"])
        cv2.imwrite(os.path.join(out_dir, stem + "_pnp.png"), vis)

    with open(os.path.join(out_dir, "results.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["frame", "bars", "pairs", "solved",
                         "distance_m", "yaw_deg", "pitch_deg",
                         "reproj_px", "ms"])
        writer.writerows(rows)

    # 汇总：耗时统计排除首帧
    steady = times_ms[1:] if len(times_ms) > 1 else times_ms
    s_avg = sum(steady) / len(steady)
    s_worst = max(steady)
    summary = {
        "frames": len(times_ms),
        "solved_frames": len(distances),
        "armor": args.armor,
        "color": args.color,
        "distance_mean_m": float(np.mean(distances)) if distances else None,
        "distance_std_m": float(np.std(distances)) if distances else None,
        "yaw_mean_deg": float(np.mean(yaws)) if yaws else None,
        "yaw_std_deg": float(np.std(yaws)) if yaws else None,
        "reproj_mean_px": float(np.mean(reprojs)) if reprojs else None,
        "ms_mean_steady": s_avg,
        "ms_worst_steady": s_worst,
    }
    if distances:
        rel_std = summary["distance_std_m"] / summary["distance_mean_m"]
        print(f"\n共 {len(times_ms)} 帧，解出 PnP {len(distances)} 帧")
        print(f"距离：平均 {summary['distance_mean_m']:.3f} 米，"
              f"标准差 {summary['distance_std_m']:.3f} 米")
        print(f"横向角：平均 {summary['yaw_mean_deg']:.2f} 度，"
              f"标准差 {summary['yaw_std_deg']:.2f} 度")
        print(f"平均重投影误差 {summary['reproj_mean_px']:.2f} 像素")
        print(f"静止场景下距离相对标准差 {rel_std * 100:.2f}%"
              f"（稳定性的参考，验收的 5% 是和真值比的误差）")
    else:
        print(f"\n共 {len(times_ms)} 帧，没有一帧解出 PnP，"
              f"请检查输出图中的灯条配对。")
    print(f"去掉第一帧后：平均 {s_avg:.2f} ms，最慢 {s_worst:.2f} ms")
    print(f"图、results.csv 和 summary.json 在 {out_dir}/ 里。")
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
