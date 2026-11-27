#!/usr/bin/env python3
"""S3 估计器离线脚本：等速模型卡尔曼滤波。

读取 S2 输出的 results.csv（每行一帧：距离、横向角，丢帧时距离为空），
把距离和横向角换算成目标在云台坐标系下的平面位置，再用卡尔曼滤波
做平滑与预测，输出滤波位置、100 毫秒后的预测位置与验收指标。

状态：位置与速度 [x, y, vx, vy]，x 为前方、y 为左方，单位米、米/秒。
观测：S2 每帧的距离 d 与横向角 yaw，换算为 x = d × cos(yaw)，
y = d × sin(yaw)。

参数来源（均有明确出处，不是凭感觉填的）：
- 帧间隔 dt：抽帧时每隔 every 帧存 1 张，bag 约 35 帧/秒，
  dt = every / 35。默认 every = 3，即 dt 约 0.086 秒，
  与 100 毫秒预测 horizon 接近，一步预测误差可近似当作
  100 毫秒预测误差。dt 与 horizon 相差超过 20 毫秒时脚本会提示。
- 观测噪声 R：由 2026-11-23 静止场景 S2 实测的标准差标定，
  距离标准差 0.052 米、横向角标准差 0.26 度；
  每帧按该帧距离把极坐标噪声换算到 x、y 上。
- 过程噪声 Q：等速模型加白噪声加速度，强度 sigma_a 默认 0.5 米/秒²。
  调法：跑平移场景，若预测位置系统性地落在实测位置后面（沿运动
  方向滞后），增大 sigma_a；若滤波位置随单帧噪声乱跳，减小 sigma_a。
  脚本输出新息（实测减预测）的均值与标准差供核对。

丢失约定：S2 某帧无解时该行距离为空，脚本记为丢失，输出里该帧
距离按约定写 -1.0；丢失累计时间达到 30 毫秒即触发丢失标记。
注意：抽帧间隔约 86 毫秒，大于 30 毫秒与 50 毫秒两项阈值，
这两项在离线抽帧数据上只能报到帧级精度，须用全速 bag 复核，
脚本会在汇总里如实注明。

依赖：
    pip install numpy

用法：
    # 1. 先用 S2 在运动场景上跑出 results.csv（红方加 --color red）：
    #    抽帧时建议每 3 帧存 1 张，使帧间隔接近 100 毫秒：
    #    python3 extract_frames.py frames/平移 --every 3
    #    python3 s2_pnp.py frames/平移 --color red
    # 2. 再跑 S3（输入为 S2 的 results.csv）：
    python3 s3_kalman.py out_s2_平移/results.csv
    python3 s3_kalman.py out_s2_遮挡/results.csv --simulate-occlusion 6

输出：
    终端汇总：一步预测误差的平均值与最大值、0.08 米以内占比、
    丢失触发时间、遮挡后重跟踪时间。
    out_s3_xxx/ 文件夹：每帧一行 results.csv 及 summary.json。
    验收指标：预测未来 100 毫秒误差 0.08 米以内；
    丢失 30 毫秒内触发；遮挡 0.5 秒后 50 毫秒内重跟踪。
"""
import argparse
import csv
import json
import math
import os
import sys

import numpy as np

# 默认参数（来源见文件头说明）
DEFAULT_DT = 3.0 / 35.0        # 每 3 帧存 1 张，bag 约 35 帧/秒
DEFAULT_HORIZON = 0.1          # 预测 horizon：100 毫秒
SIGMA_D = 0.052                # 静止场景距离标准差（米，2026-11-23 实测）
SIGMA_YAW_DEG = 0.26           # 静止场景横向角标准差（度，2026-11-23 实测）
SIGMA_A = 0.5                  # 过程噪声：加速度标准差（米/秒²），见文件头调法
LOST_TRIGGER_S = 0.03          # 丢失触发阈值：30 毫秒
OCCLUSION_S = 0.5              # 遮挡时长阈值：0.5 秒
PRED_TOL_M = 0.08              # 预测误差验收线：0.08 米


def read_s2_results(path):
    """读 S2 的 results.csv，返回每帧（距离、横向角），丢帧为 None。"""
    rows = []
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            d = (row.get("distance_m") or "").strip()
            y = (row.get("yaw_deg") or "").strip()
            if d == "" or y == "":
                rows.append((row.get("frame", ""), None))
            else:
                rows.append((row.get("frame", ""), (float(d), float(y))))
    return rows


def polar_to_xy(distance, yaw_deg):
    """距离与横向角换算为平面位置（米）。"""
    yaw = math.radians(yaw_deg)
    return distance * math.cos(yaw), distance * math.sin(yaw)


def measurement_cov(distance, yaw_deg):
    """观测噪声协方差：极坐标噪声换算到 x、y 上。

    极坐标下距离噪声 sigma_d、切向噪声为距离 × 横向角噪声（弧度），
    再按横向角旋转到 x、y 坐标系。
    """
    yaw = math.radians(yaw_deg)
    sigma_yaw = math.radians(SIGMA_YAW_DEG)
    var_d = SIGMA_D ** 2
    var_t = (distance * sigma_yaw) ** 2
    c, s = math.cos(yaw), math.sin(yaw)
    rot = np.array([[c, -s], [s, c]], dtype=np.float64)
    polar = np.diag([var_d, var_t])
    return rot @ polar @ rot.T


def process_cov(dt, sigma_a):
    """等速模型的过程噪声协方差（白噪声加速度模型）。"""
    q = sigma_a ** 2
    return q * np.array([
        [dt ** 4 / 4, 0.0, dt ** 3 / 2, 0.0],
        [0.0, dt ** 4 / 4, 0.0, dt ** 3 / 2],
        [dt ** 3 / 2, 0.0, dt ** 2, 0.0],
        [0.0, dt ** 3 / 2, 0.0, dt ** 2],
    ], dtype=np.float64)


def main():
    parser = argparse.ArgumentParser(description="S3 卡尔曼滤波估计器离线脚本")
    parser.add_argument("results_csv", help="S2 输出的 results.csv，如 out_s2_平移/results.csv")
    parser.add_argument("--dt", type=float, default=DEFAULT_DT,
                        help="帧间隔（秒），默认 0.086，等于 every / 35")
    parser.add_argument("--horizon", type=float, default=DEFAULT_HORIZON,
                        help="预测 horizon（秒），默认 0.1")
    parser.add_argument("--sigma-a", type=float, default=SIGMA_A,
                        help="过程噪声加速度标准差（米/秒²），默认 0.5")
    parser.add_argument("--simulate-occlusion", type=int, default=0,
                        help="从序列约 40%% 处起人为隐藏 N 帧观测，模拟遮挡，默认 0（不模拟）")
    parser.add_argument("--out", default=None, help="输出文件夹，默认 out_s3_场景名")
    args = parser.parse_args()

    dt = args.dt
    horizon = args.horizon
    frames = read_s2_results(args.results_csv)
    if not frames:
        print(f"{args.results_csv} 里没有数据行，请先跑 S2。")
        sys.exit(1)

    # 模拟遮挡：从约 40% 处起隐藏指定帧数的观测
    if args.simulate_occlusion > 0:
        start = int(len(frames) * 0.4)
        end = min(len(frames), start + args.simulate_occlusion)
        frames = [(name, None if start <= i < end else obs)
                  for i, (name, obs) in enumerate(frames)]
        print(f"模拟遮挡：隐藏第 {start} 到第 {end - 1} 帧的观测"
              f"（约 {args.simulate_occlusion * dt:.2f} 秒）")

    scene = os.path.basename(os.path.dirname(os.path.abspath(args.results_csv)))
    out_dir = args.out or ("out_s3_" + scene)
    os.makedirs(out_dir, exist_ok=True)

    # 卡尔曼滤波矩阵（等速模型）
    f_mat = np.array([
        [1.0, 0.0, dt, 0.0],
        [0.0, 1.0, 0.0, dt],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=np.float64)
    h_mat = np.array([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
    ], dtype=np.float64)
    q_mat = process_cov(dt, args.sigma_a)
    # 预测 horizon 步的转移矩阵
    f_h = np.array([
        [1.0, 0.0, horizon, 0.0],
        [0.0, 1.0, 0.0, horizon],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=np.float64)

    state = None       # [x, y, vx, vy]
    cov = None         # 4x4 协方差
    rows = []
    pred_errors = []   # 一步预测误差（米）
    innovations = []   # 新息（实测减预测），每维一个
    lost_run = 0       # 连续丢失帧数
    lost_trigger_ms = None
    occlusion_reacquire_ms = None
    occlusion_start_idx = None
    in_occlusion = False

    for idx, (name, obs) in enumerate(frames):
        # 预测一步（首帧除外）
        pred_err = ""
        if state is not None:
            state = f_mat @ state
            cov = f_mat @ cov @ f_mat.T + q_mat
        if obs is None:
            lost_run += 1
            if lost_run == 1:
                occlusion_start_idx = idx
            if lost_trigger_ms is None and lost_run * dt >= LOST_TRIGGER_S:
                lost_trigger_ms = round(lost_run * dt * 1000, 1)
                print(f"{name}：丢失触发，累计丢失 {lost_run} 帧"
                      f"（约 {lost_trigger_ms} 毫秒）")
            if lost_run * dt >= OCCLUSION_S:
                in_occlusion = True
            # 丢失帧：只预测不更新，距离按约定写 -1.0
            pred100 = f_h @ state if state is not None else None
            rows.append([name, "", "", "", "", "",
                         f"{-1.0:.1f}" if state is not None else "",
                         f"{pred100[0]:.3f}" if pred100 is not None else "",
                         f"{pred100[1]:.3f}" if pred100 is not None else "",
                         "", "lost", f"{lost_run * dt * 1000:.0f}"])
            continue

        distance, yaw_deg = obs
        zx, zy = polar_to_xy(distance, yaw_deg)
        z = np.array([zx, zy], dtype=np.float64)
        if state is None:
            # 首个有效观测：位置取实测，速度取 0，速度方差放宽
            state = np.array([zx, zy, 0.0, 0.0], dtype=np.float64)
            r_mat = measurement_cov(distance, yaw_deg)
            cov = np.diag([r_mat[0, 0], r_mat[1, 1], 1.0, 1.0])
        else:
            # 一步预测误差：预测位置与本帧实测位置之差
            pred_err_val = float(np.linalg.norm(z - state[:2]))
            pred_errors.append(pred_err_val)
            pred_err = f"{pred_err_val:.3f}"
            innovations.append(z - state[:2])
            # 更新
            r_mat = measurement_cov(distance, yaw_deg)
            s_mat = h_mat @ cov @ h_mat.T + r_mat
            gain = cov @ h_mat.T @ np.linalg.inv(s_mat)
            state = state + gain @ (z - h_mat @ state)
            cov = (np.eye(4) - gain @ h_mat) @ cov
        if lost_run > 0:
            # 目标重新出现：记录遮挡后重跟踪时间
            if in_occlusion and occlusion_reacquire_ms is None:
                occlusion_reacquire_ms = round(dt * 1000, 1)
                print(f"{name}：遮挡后重跟踪，距目标重现 {occlusion_reacquire_ms} 毫秒"
                      f"（1 帧，帧级精度）")
            lost_run = 0
            in_occlusion = False
        pred100 = f_h @ state
        filt_d = float(np.linalg.norm(state[:2]))
        filt_yaw = math.degrees(math.atan2(state[1], state[0]))
        rows.append([name, f"{distance:.3f}", f"{yaw_deg:.2f}",
                     f"{state[0]:.3f}", f"{state[1]:.3f}",
                     f"{filt_d:.3f}", f"{filt_yaw:.2f}",
                     f"{pred100[0]:.3f}", f"{pred100[1]:.3f}",
                     pred_err, "ok", "0"])

    if state is None:
        print("全部帧都丢失，没有有效观测，无法初始化滤波器。")
        sys.exit(1)

    with open(os.path.join(out_dir, "results.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["frame", "meas_distance_m", "meas_yaw_deg",
                         "filt_x_m", "filt_y_m", "filt_distance_m",
                         "filt_yaw_deg", "pred100_x_m", "pred100_y_m",
                         "pred_next_err_m", "status", "lost_ms"])
        writer.writerows(rows)

    n_valid = sum(1 for _, obs in frames if obs is not None)
    n_lost = len(frames) - n_valid
    if pred_errors:
        err_mean = float(np.mean(pred_errors))
        err_max = float(np.max(pred_errors))
        within = sum(1 for e in pred_errors if e <= PRED_TOL_M)
        within_rate = within / len(pred_errors)
    else:
        err_mean = err_max = within_rate = None
        within = 0
    if innovations:
        innov = np.array(innovations)
        innov_mean = [float(np.mean(innov[:, 0])), float(np.mean(innov[:, 1]))]
        innov_std = [float(np.std(innov[:, 0])), float(np.std(innov[:, 1]))]
    else:
        innov_mean = innov_std = None

    horizon_note = ""
    if abs(dt - horizon) > 0.02:
        horizon_note = (f"注意：帧间隔 {dt * 1000:.0f} 毫秒与 horizon "
                        f"{horizon * 1000:.0f} 毫秒相差超过 20 毫秒，"
                        f"一步预测误差只是 100 毫秒预测误差的近似；"
                        f"抽帧改用 --every 3（dt 约 86 毫秒）可使两者接近。")
    subframe_note = ""
    if dt > 0.05:
        subframe_note = ("注意：帧间隔大于 50 毫秒，30 毫秒丢失触发与 "
                         "50 毫秒重跟踪两项只能报到帧级精度，须用全速 bag 复核。")

    summary = {
        "frames": len(frames),
        "valid_frames": n_valid,
        "lost_frames": n_lost,
        "dt_s": dt,
        "horizon_s": horizon,
        "sigma_a": args.sigma_a,
        "sigma_d_m": SIGMA_D,
        "sigma_yaw_deg": SIGMA_YAW_DEG,
        "pred_next_err_mean_m": err_mean,
        "pred_next_err_max_m": err_max,
        "pred_within_0.08m_rate": within_rate,
        "pred_within_0.08m_count": within,
        "pred_next_err_count": len(pred_errors),
        "innovation_mean_m": innov_mean,
        "innovation_std_m": innov_std,
        "lost_trigger_ms": lost_trigger_ms,
        "occlusion_reacquire_ms": occlusion_reacquire_ms,
        "horizon_note": horizon_note,
        "subframe_note": subframe_note,
    }
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\n共 {len(frames)} 帧，有效 {n_valid} 帧，丢失 {n_lost} 帧")
    if pred_errors:
        print(f"一步预测误差：平均 {err_mean:.3f} 米，最差 {err_max:.3f} 米，"
              f"0.08 米以内 {within}/{len(pred_errors)} 帧"
              f"（{within_rate * 100:.0f}%）")
        print(f"新息均值 x {innov_mean[0]:.3f} 米、y {innov_mean[1]:.3f} 米，"
              f"标准差 x {innov_std[0]:.3f} 米、y {innov_std[1]:.3f} 米")
    if lost_trigger_ms is not None:
        print(f"丢失触发：{lost_trigger_ms} 毫秒")
    if occlusion_reacquire_ms is not None:
        print(f"遮挡后重跟踪：{occlusion_reacquire_ms} 毫秒")
    if horizon_note:
        print(horizon_note)
    if subframe_note:
        print(subframe_note)
    print(f"结果在 {out_dir}/ 里（results.csv、summary.json）。")


if __name__ == "__main__":
    main()
