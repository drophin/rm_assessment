#!/usr/bin/env python3
"""S4 规划器离线脚本：弹道提前量 + 开火决策（只算数，不开火）。

读取 S3 输出的 results.csv（每行一帧：滤波位置 filt_x_m / filt_y_m、
100 毫秒预测位置 pred100_x_m / pred100_y_m、一步预测误差
pred_next_err_m、状态 status），算每帧该往哪瞄、要不要开火，
输出瞄准角、提前量与开火决策汇总。

做法（每一步都有出处，不凭感觉）：
- 目标速度：由 S3 的预测位置减滤波位置、除以 horizon（默认 0.1 秒）
  估出来，v = (pred100 - filt) / 0.1。不另做速度估计。
- 飞行时间：弹速 25 米/秒（考核文档），tf = 滤波距离 / 25。
  提前量位置 = pred100 位置 + v * tf，即“子弹飞到时目标会在哪”。
- 瞄准角：yaw = atan2(lead_y, lead_x)；pitch 抬角补偿重力下坠，
  下坠 = 0.5 * 9.81 * tf^2，pitch = atan2(下坠, lead_x)。
  距离只有 0.55 米时 tf 约 0.022 秒、下坠约 0.002 米，pitch 只有
  零点几度，算出来小是正常的，不代表公式错了。
- 开火决策（默认阈值，可用命令行改）：目标在场（status 为 ok）
  且一步预测误差 <= 0.08 米（S3 验收线）且提前量转角
  （lead_yaw 与当前滤波 yaw 之差）<= 5 度。三个条件缺一不开火。
  5 度这个数是假设：默认云台一帧内能转过去，真机转速以实测为准，
  汇总里会原样写出来，别把它当测出来的数。

依赖：
    pip install numpy（只用标准库 math / csv / json 也能跑，
    这里不依赖 numpy，纯标准库）

用法：
    # 先跑 S2 再跑 S3，拿到 out_s3_平移/results.csv：
    python3 s3_kalman.py out_s2_平移/results.csv
    # 再跑 S4（输入为 S3 的 results.csv）：
    python3 s4_planning.py out_s3_平移/results.csv

输出：
    终端汇总：总帧数、有效帧数、满足开火条件的帧数与占比、
    平均飞行时间、平均提前量转角、平均 pitch 抬角。
    out_s4_xxx/ 文件夹：每帧一行 results.csv 及 summary.json。
    验收指标对照：首发命中 40% 以上、固定场景持续命中 60% 以上、
    端到端 30 帧/秒以上——这三项离线算不出来，汇总里如实写“待实测”，
    不编数。想测命中率得在 Daedalus 里真开火、看装甲板中没中弹；
    这里的“开火帧占比”只是“满足开火条件的帧占几成”，不是命中率，
    两回事，别混着写进 metrics.json。
"""
import argparse
import csv
import json
import math
import os
import sys

# 默认参数（来源见文件头说明）
BULLET_SPEED = 25.0     # 弹速（米/秒，考核文档）
GRAVITY = 9.81           # 重力加速度（米/秒²）
HORIZON = 0.1            # S3 预测 horizon（秒），速度由此估算
PRED_TOL_M = 0.08        # S3 验收线：一步预测误差 0.08 米以内
MAX_LEAD_YAW_DEG = 5.0   # 提前量转角上限（度，假设值，见文件头）


def read_s3_results(path):
    """读 S3 的 results.csv，返回每帧字典列表。"""
    rows = []
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    return rows


def _f(row, key):
    """取一列转 float，空串返回 None。"""
    v = (row.get(key) or "").strip()
    if v == "":
        return None
    try:
        return float(v)
    except ValueError:
        return None


def main():
    parser = argparse.ArgumentParser(description="S4 弹道提前量 + 开火决策离线脚本")
    parser.add_argument("results_csv", help="S3 输出的 results.csv，如 out_s3_平移/results.csv")
    parser.add_argument("--bullet-speed", type=float, default=BULLET_SPEED,
                        help="弹速（米/秒），默认 25")
    parser.add_argument("--pred-tol", type=float, default=PRED_TOL_M,
                        help="开火要求的一步预测误差上限（米），默认 0.08")
    parser.add_argument("--max-lead-yaw", type=float, default=MAX_LEAD_YAW_DEG,
                        help="开火要求的提前量转角上限（度），默认 5")
    parser.add_argument("--out", default=None, help="输出文件夹，默认 out_s4_场景名")
    args = parser.parse_args()

    frames = read_s3_results(args.results_csv)
    if not frames:
        print(f"{args.results_csv} 里没有数据行，请先跑 S3。")
        sys.exit(1)

    scene = os.path.basename(os.path.dirname(os.path.abspath(args.results_csv)))
    out_dir = args.out or ("out_s4_" + scene)
    os.makedirs(out_dir, exist_ok=True)

    out_rows = []
    n_valid = 0
    n_fire = 0
    flight_times = []
    lead_yaw_deltas = []
    pitches = []
    lead_dists = []

    for row in frames:
        name = row.get("frame", "")
        status = (row.get("status") or "").strip()
        filt_x = _f(row, "filt_x_m")
        filt_y = _f(row, "filt_y_m")
        filt_d = _f(row, "filt_distance_m")
        filt_yaw = _f(row, "filt_yaw_deg")
        pred_x = _f(row, "pred100_x_m")
        pred_y = _f(row, "pred100_y_m")
        pred_err = _f(row, "pred_next_err_m")

        if status != "ok" or filt_x is None or filt_y is None \
                or pred_x is None or pred_y is None or filt_d is None:
            out_rows.append([name, "", "", "", "", "", "", "", "lost"])
            continue

        n_valid += 1
        # 速度：预测位置减滤波位置，除以 horizon
        vx = (pred_x - filt_x) / HORIZON
        vy = (pred_y - filt_y) / HORIZON
        # 飞行时间与提前量位置
        tf = filt_d / args.bullet_speed
        lead_x = pred_x + vx * tf
        lead_y = pred_y + vy * tf
        lead_d = math.hypot(lead_x, lead_y)
        # 瞄准角：yaw 与 pitch（抬角补偿重力下坠）
        lead_yaw = math.degrees(math.atan2(lead_y, lead_x))
        drop = 0.5 * GRAVITY * tf * tf
        pitch = math.degrees(math.atan2(drop, lead_x)) if lead_x > 0 else 0.0
        # 提前量转角：相对当前滤波 yaw 要转多少
        yaw_now = filt_yaw if filt_yaw is not None else math.degrees(
            math.atan2(filt_y, filt_x))
        lead_yaw_delta = lead_yaw - yaw_now
        # 归一化到 -180 ~ 180 度
        while lead_yaw_delta > 180:
            lead_yaw_delta -= 360
        while lead_yaw_delta < -180:
            lead_yaw_delta += 360

        fire = (pred_err is not None and pred_err <= args.pred_tol
                and abs(lead_yaw_delta) <= args.max_lead_yaw)
        if fire:
            n_fire += 1
        flight_times.append(tf)
        lead_yaw_deltas.append(abs(lead_yaw_delta))
        pitches.append(pitch)
        lead_dists.append(lead_d)
        out_rows.append([name, f"{tf:.4f}", f"{lead_x:.3f}", f"{lead_y:.3f}",
                         f"{lead_d:.3f}", f"{lead_yaw:.2f}", f"{pitch:.2f}",
                         f"{lead_yaw_delta:.2f}", "fire" if fire else "hold"])

    with open(os.path.join(out_dir, "results.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["frame", "flight_time_s", "lead_x_m", "lead_y_m",
                         "lead_distance_m", "aim_yaw_deg", "aim_pitch_deg",
                         "lead_yaw_delta_deg", "decision"])
        writer.writerows(out_rows)

    def _mean(xs):
        return float(sum(xs) / len(xs)) if xs else None

    def _max(xs):
        return float(max(xs)) if xs else None

    summary = {
        "frames": len(frames),
        "valid_frames": n_valid,
        "fire_frames": n_fire,
        "fire_decision_rate": (n_fire / n_valid) if n_valid else None,
        "fire_decision_rate_note": "满足开火条件的帧占比，不是命中率；"
            "命中率（首发 40% / 持续 60%）须在 Daedalus 里真开火实测，离线算不出来",
        "bullet_speed_mps": args.bullet_speed,
        "pred_tol_m": args.pred_tol,
        "max_lead_yaw_deg": args.max_lead_yaw,
        "max_lead_yaw_note": "5 度为假设值：默认云台一帧内能转过去，"
            "真机转速以实测为准",
        "flight_time_s": {"mean": _mean(flight_times), "max": _max(flight_times)},
        "lead_yaw_delta_deg": {"mean": _mean(lead_yaw_deltas), "max": _max(lead_yaw_deltas)},
        "aim_pitch_deg": {"mean": _mean(pitches), "max": _max(pitches)},
        "lead_distance_m": {"mean": _mean(lead_dists), "max": _max(lead_dists)},
        "hit_rate": None,
        "hit_rate_note": "待实测：须在 Daedalus 里真开火、数装甲板中弹数；"
            "端到端帧率（30 帧/秒以上）同样待实测，离线脚本不编这两个数",
    }
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\n共 {len(frames)} 帧，有效 {n_valid} 帧，满足开火条件 {n_fire} 帧"
          f"（{n_fire / n_valid * 100:.0f}%）" if n_valid else
          f"\n共 {len(frames)} 帧，有效 0 帧")
    if flight_times:
        print(f"飞行时间：平均 {_mean(flight_times):.4f} 秒，"
              f"最长 {_max(flight_times):.4f} 秒")
        print(f"提前量转角：平均 {_mean(lead_yaw_deltas):.2f} 度，"
              f"最大 {_max(lead_yaw_deltas):.2f} 度")
        print(f"pitch 抬角：平均 {_mean(pitches):.2f} 度，"
              f"最大 {_max(pitches):.2f} 度")
    print("注意：这里的开火帧占比不是命中率，首发/持续命中率与端到端"
          "帧率须在 Daedalus 里真开火实测。")
    print(f"结果在 {out_dir}/ 里（results.csv、summary.json）。")


if __name__ == "__main__":
    main()
