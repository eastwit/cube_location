#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Tag-yaw + 手机 tilt 的 swing-twist 融合

方案要点（按用户提供的思路实现）：
- 零位锁存：首次同时拿到有效 tag 与手机姿态时，记录 q_hand0 / q_tag0 / q_phone0
- tag 分支：相对旋转 q_rel = q_tag0^-1 · q_tag，绕 tag z 轴做 swing-twist，
  只保留 twist（heading / yaw），丢弃 tag 的 tilt
- 手机分支：相对姿态 q_phone0^-1 · q_phone，绕屏幕法向 (0,0,1) 做 swing-twist，
  只保留 swing（pitch / roll），丢弃绕屏幕法向的 twist（避免 yaw 漂移、避免与 tag 重复）
- 组合：q_target = q_hand0 · q_tag_twist · q_phone_swing
- 手机数据过期 / 未就绪：返回 None，由调用方冻结上一帧姿态

约定：
- 四元数均为 (w, x, y, z)；q1 * q2 表示先应用 q2，再应用 q1（Hamilton）
- q_C：手机设备系 -> 方块本体系（安装旋转），由 mount_preset 给出
- 手机 z 轴（屏幕法向）必须与方块竖直轴对齐，这是本方案成立的前提
"""
import math
import time

import numpy as np

from imu_fusion import quat_from_R
from phone_imu import quat_to_matrix


# ----------------------------------------------------------------------------
# 四元数工具
# ----------------------------------------------------------------------------
def q_norm(q):
    q = np.asarray(q, dtype=np.float64)
    n = np.linalg.norm(q)
    return q / n if n > 1e-12 else np.array([1.0, 0.0, 0.0, 0.0])


def q_mul(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])


def q_conj(q):
    q = np.asarray(q, dtype=np.float64)
    return np.array([q[0], -q[1], -q[2], -q[3]])


def q_axis_angle(axis, angle):
    axis = np.asarray(axis, dtype=np.float64)
    n = np.linalg.norm(axis)
    if n < 1e-12 or abs(angle) < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0])
    axis = axis / n
    s = math.sin(angle / 2.0)
    return np.array([math.cos(angle / 2.0),
                     axis[0] * s, axis[1] * s, axis[2] * s])


def q_to_axis_angle(q):
    q = q_norm(q)
    if q[0] < 0:
        q = -q
    v = q[1:]
    n = np.linalg.norm(v)
    angle = 2.0 * math.atan2(n, q[0])
    axis = v / n if n > 1e-12 else np.array([1.0, 0.0, 0.0])
    return axis, angle


def q_slerp(a, b, t):
    a = q_norm(a)
    b = q_norm(b)
    dot = float(np.dot(a, b))
    if dot < 0:
        b = -b
        dot = -dot
    if dot > 0.9995:
        return q_norm(a + t * (b - a))
    theta = math.acos(max(-1.0, min(1.0, dot)))
    s = math.sin(theta)
    wa = math.sin((1.0 - t) * theta) / s
    wb = math.sin(t * theta) / s
    return q_norm(wa * a + wb * b)


def swing_twist(q, axis=(0.0, 0.0, 1.0)):
    """把 q 分解为 q = twist * swing，twist 绕给定轴（默认 z）。"""
    q = q_norm(q)
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / np.linalg.norm(axis)
    # 投影到轴上的分量
    proj = float(np.dot(q[1:], axis))
    tw = np.array([q[0], axis[0] * proj, axis[1] * proj, axis[2] * proj])
    n = np.linalg.norm(tw)
    if n < 1e-12:
        tw = np.array([1.0, 0.0, 0.0, 0.0])
    else:
        tw = tw / n
    sw = q_mul(q_conj(tw), q)
    return tw, sw


# ----------------------------------------------------------------------------
# 手机安装预设：手机 z 轴（屏幕法向）必须对齐方块竖直轴
# 预设矩阵的列 = 手机 x/y/z 轴在方块系下的方向
# ----------------------------------------------------------------------------
def _make_preset(z_axis, x_hint):
    z = np.asarray(z_axis, dtype=np.float64)
    z = z / np.linalg.norm(z)
    x = np.asarray(x_hint, dtype=np.float64)
    x = x - z * np.dot(x, z)
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    return np.column_stack([x, y, z])


def build_presets():
    """8 个预设：屏幕朝上/朝下 × 绕方块竖直轴 4 个旋转。"""
    presets = []
    for z in ((0.0, 1.0, 0.0), (0.0, -1.0, 0.0)):
        base = _make_preset(z, (1.0, 0.0, 0.0))
        for k in range(4):
            a = math.radians(90.0 * k)
            c, s = math.cos(a), math.sin(a)
            ry = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
            presets.append(ry @ base)
    return presets


class SwingTwistFusion:
    """tag-yaw + phone-tilt 融合器。

    q_CT: 顶面 tag 坐标系 -> 方块本体系 的旋转（四元数）
    """

    def __init__(self, q_CT, preset=0, stale_timeout=0.5, invert_z=False,
                 gain=1.0, deadzone_deg=0.0, max_tilt_deg=180.0, smoothing=0.0):
        self.q_CT = q_norm(np.asarray(q_CT, dtype=np.float64))
        self.presets = build_presets()
        self.stale_timeout = stale_timeout
        self.invert_z = invert_z
        self.gain = gain
        self.deadzone = math.radians(deadzone_deg)
        self.max_tilt = math.radians(max_tilt_deg)
        self.smoothing = max(0.0, min(0.99, smoothing))
        self.preset_idx = 0
        self.C = self.presets[0]
        self.q_C = quat_from_R(self.C)
        self.latched = False
        self.q_hand0 = None
        self.q_tag0 = None
        self.q_phone0 = None
        self.last_heading = 0.0
        self.last_q_target = None
        self.delta_prev = None
        self.set_preset(preset)

    # -- 安装预设 ---------------------------------------------------------
    def set_preset(self, idx, reset_state=True):
        self.preset_idx = int(idx) % len(self.presets)
        self.C = self.presets[self.preset_idx]
        self.q_C = quat_from_R(self.C)
        if reset_state:
            self.reset()

    def cycle_preset(self):
        self.set_preset(self.preset_idx + 1)
        return self.preset_name()

    def preset_name(self):
        side = "screen_up" if self.preset_idx < 4 else "screen_down"
        return f"{side}_rot{self.preset_idx % 4 * 90}° (#{self.preset_idx})"

    def reset(self):
        self.latched = False
        self.q_hand0 = None
        self.q_tag0 = None
        self.q_phone0 = None
        self.last_heading = 0.0
        self.last_q_target = None
        self.delta_prev = None

    # -- 每帧更新 ---------------------------------------------------------
    def update(self, q_cube, heading_ok, q_phone, now=None, latch_ok=None):
        """q_cube: 视觉得到的方块->相机姿态（可为 None）
        heading_ok: 该帧 tag 是否能提供可靠 heading
        q_phone: 手机设备->世界姿态（None=不可用）
        latch_ok: 是否允许锁存零位（默认同 heading_ok；建议只在多面 PnP 时锁存）
        返回 q_target（方块->相机），未锁存/不可用时返回 None
        """
        if q_phone is None:
            return None
        q_phone = q_norm(np.asarray(q_phone, dtype=np.float64))
        if latch_ok is None:
            latch_ok = heading_ok

        if not self.latched:
            if q_cube is None or not latch_ok:
                return None
            q_cube = q_norm(np.asarray(q_cube, dtype=np.float64))
            self.q_hand0 = q_cube
            self.q_tag0 = q_mul(q_cube, self.q_CT)
            self.q_phone0 = q_phone
            self.latched = True
            self.last_q_target = q_cube
            return q_cube

        # tag 分支：只取绕 tag z 的 twist（heading）
        if q_cube is not None and heading_ok:
            q_tag = q_mul(q_norm(np.asarray(q_cube, dtype=np.float64)), self.q_CT)
            q_rel = q_mul(q_conj(self.q_tag0), q_tag)
            tw, _ = swing_twist(q_rel, (0.0, 0.0, 1.0))
            theta = 2.0 * math.atan2(tw[3], tw[0])
            theta = (theta + math.pi) % (2.0 * math.pi) - math.pi
            if self.invert_z:
                theta = -theta
            self.last_heading = theta

        q_control = q_axis_angle(np.array([0.0, 1.0, 0.0]), self.last_heading)

        # 手机分支：只取 swing（tilt），丢弃绕屏幕法向的 twist
        q_prel = q_mul(q_conj(self.q_phone0), q_phone)
        _, sw_p = swing_twist(q_prel, (0.0, 0.0, 1.0))
        q_delta = q_mul(q_mul(self.q_C, sw_p), q_conj(self.q_C))

        # deadzone / gain / 限幅
        axis, ang = q_to_axis_angle(q_delta)
        if ang < self.deadzone:
            ang = 0.0
        else:
            ang = min(ang * self.gain, self.max_tilt)
        q_delta = q_axis_angle(axis, ang) if ang > 1e-9 else np.array([1.0, 0.0, 0.0, 0.0])

        # 平滑（简单 slerp；smoothing=0 关闭）
        if self.smoothing > 0.0 and self.delta_prev is not None:
            q_delta = q_slerp(self.delta_prev, q_delta, 1.0 - self.smoothing)
        self.delta_prev = q_delta

        q_target = q_mul(q_mul(self.q_hand0, q_control), q_delta)
        self.last_q_target = q_target
        return q_target

    def frozen(self):
        """手机数据过期时的冻结姿态。"""
        return self.last_q_target if self.latched else None
