#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""视觉 + 固连手机 IMU 的标定与融合

场景
----
- 相机手机固定（如吊在头顶），拍摄方块上的 AprilTag
- 另一台手机固连在方块上，phyphox 提供其世界系姿态
- 因相机固定，单标记帧的视觉姿态会翻转跳变；用固连 IMU 稳定

模型
----
记：
    R_MC : 方块本体系 -> 相机系          （视觉位姿的旋转部分）
    R_WD : 手机设备系 -> 世界系          （phyphox 姿态四元数）
    A    : 世界系 -> 相机系              （相机固定 -> 常数）
    B    : 方块本体系 -> 手机设备系      （固连安装 -> 常数）

刚体约束：
    R_MC = A · R_WD · B

标定（只需一次）
--------------
采集视觉可信（>=2 标记、低重投影误差）且与 IMU 时间对齐的样本对
(R_MC_i, R_WD_i)，先由相对旋转解 A：
    R_MC_i R_MC_j^T = A (R_WD_i R_WD_j^T) A^T
再对每个样本求 B_i = R_WD_i^T A^T R_MC_i 并做旋转平均。

运行时
------
R_pred = A · R_WD · B；单标记帧固定该旋转，只线性求平移，姿态不再跳变。
"""
import json
import math
import time

import numpy as np

from phone_imu import quat_to_matrix

_EPS = 1e-12


def rot_angle(R):
    """旋转矩阵对应的旋转角（弧度）。"""
    c = (np.trace(R) - 1.0) / 2.0
    return math.acos(max(-1.0, min(1.0, c)))


def rot_axis(R, angle=None):
    """旋转矩阵的转轴（单位向量）。角度接近 0/180 时返回 None。"""
    if angle is None:
        angle = rot_angle(R)
    if angle < 1e-6 or abs(angle - math.pi) < 1e-6:
        return None
    axis = np.array([R[2, 1] - R[1, 2],
                     R[0, 2] - R[2, 0],
                     R[1, 0] - R[0, 1]])
    n = np.linalg.norm(axis)
    return axis / n if n > _EPS else None


def quat_from_R(R):
    """旋转矩阵 -> 四元数 (w, x, y, z)（Shepperd 法）。"""
    tr = float(np.trace(R))
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float64)
    return q / np.linalg.norm(q)


def average_rotations(rotations):
    """旋转矩阵的平均（四元数符号对齐后求和归一化）。"""
    quats = []
    ref = quat_from_R(rotations[0])
    for R in rotations:
        q = quat_from_R(R)
        if np.dot(q, ref) < 0:
            q = -q
        quats.append(q)
    q = np.mean(quats, axis=0)
    return quat_to_matrix(q[0], q[1], q[2], q[3])


def solve_calibration(pairs, min_pair_angle_deg=5.0, max_angle_diff_deg=20.0):
    """由 (R_MC, R_WD) 样本对求解 A、B。

    pairs: [(R_MC, R_WD), ...]，至少 5 对且旋转要有足够多样性。
    返回 dict: A, B, n, residual_median_deg, residual_max_deg, axis_pairs
    """
    if len(pairs) < 5:
        raise ValueError("标定样本太少（至少 5 对）")

    a_list, b_list, w_list = [], [], []
    for i in range(len(pairs)):
        for j in range(i + 1, len(pairs)):
            Rmc_i, Rwd_i = pairs[i]
            Rmc_j, Rwd_j = pairs[j]
            M = Rwd_i @ Rwd_j.T
            N = Rmc_i @ Rmc_j.T
            th_m = rot_angle(M)
            th_n = rot_angle(N)
            if not (math.radians(min_pair_angle_deg) < th_m < math.radians(175.0)):
                continue
            if abs(th_m - th_n) > math.radians(max_angle_diff_deg):
                continue
            a = rot_axis(M, th_m)
            b = rot_axis(N, th_n)
            if a is None or b is None:
                continue
            a_list.append(a)
            b_list.append(b)
            w_list.append(math.sin(th_m / 2.0))

    if len(a_list) < 5:
        raise ValueError("有效的相对旋转约束太少：请让方块在标定过程中多换几个朝向")

    a_arr = np.asarray(a_list)
    b_arr = np.asarray(b_list)
    w = np.asarray(w_list).reshape(-1, 1)

    # 最大化 sum w * b^T A a  ->  Kabsch/Wahba
    H = (a_arr * w).T @ b_arr
    U, S, Vt = np.linalg.svd(H)
    V = Vt.T
    d = np.sign(np.linalg.det(V @ U.T)) or 1.0
    A = V @ np.diag([1.0, 1.0, d]) @ U.T

    Bs = [Rwd.T @ A.T @ Rmc for Rmc, Rwd in pairs]
    B = average_rotations(Bs)

    residuals = []
    for Rmc, Rwd in pairs:
        residuals.append(math.degrees(rot_angle(Rmc @ (A @ Rwd @ B).T)))
    residuals = np.asarray(residuals)

    return dict(
        A=A, B=B,
        n=len(pairs),
        axis_pairs=len(a_list),
        residual_median_deg=float(np.median(residuals)),
        residual_max_deg=float(np.max(residuals)),
    )


class ImuFusion:
    """加载标定结果，按 IMU 姿态预测方块在相机系中的旋转。"""

    def __init__(self, A, B, max_imu_age=0.5):
        self.A = np.asarray(A, dtype=np.float64)
        self.B = np.asarray(B, dtype=np.float64)
        self.max_imu_age = max_imu_age

    @classmethod
    def load(cls, path, max_imu_age=0.5):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls(data["A"], data["B"], max_imu_age=max_imu_age)

    def save(self, path, extra=None):
        data = {"A": self.A.tolist(), "B": self.B.tolist(),
                "created": time.strftime("%Y-%m-%dT%H:%M:%S")}
        if extra:
            data.update(extra)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def predict(self, imu_sample):
        """由 IMU 样本预测 R_MC（方块->相机）。样本过旧返回 None。"""
        if imu_sample is None:
            return None
        if "wall_t" in imu_sample and abs(time.time() - imu_sample["wall_t"]) > self.max_imu_age:
            return None
        try:
            Rwd = quat_to_matrix(imu_sample["attW"], imu_sample["attX"],
                                 imu_sample["attY"], imu_sample["attZ"])
        except (KeyError, TypeError):
            return None
        return self.A @ Rwd @ self.B
