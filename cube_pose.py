#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""基于 AprilTag 的正方体单目位姿估计

原理
----
方块每个面上贴一块已知尺寸的 AprilTag（36h11）。检测到标记后，把每个标记的
4 个角点按“该标记贴在方块的哪一面”映射到方块本体坐标系（body 系）下的 3D
坐标；若同一张图里看到多个面，就把所有角点放在一起联合 solvePnP，一次解出
方块本体系 → 相机系的刚体变换。多个标记的信息通过联合 PnP 自然融合，
无需手工平均。

已知几何（见 README.md）
------------------------
- 方块棱长 CUBE_EDGE = 60 mm
- AprilTag 黑色方框边长 TAG_SIZE = 40 mm，居中贴在各面
- 有效标记：ID 4=top, 0=front, 5=right, 2=left, 1=behind（底面未贴/未建模）

坐标系约定
----------
- 方块本体系 body：原点在方块中心，X 右、Y 上、Z 指向 behind 面
  （按现有 front/behind 命名，front 面的外法向为 -Z）
- 标记系（ArUco 定义）：原点在标记中心，x 右、y 上（标记图案正方向）、
  z 垂直标记面朝外。检测角点顺序与 OpenCV 约定一致：
  [(-s/2,+s/2,0), (+s/2,+s/2,0), (+s/2,-s/2,0), (-s/2,-s/2,0)]
- 相机系：OpenCV 约定，x 右、y 下、z 朝前（光轴方向）

贴法（实测，可改 MARKER_FACE / MARKER_INPLANE_DEG / FACE_FRAMES）
--------------------------------------------------------------
各标记所在面与绕面法向的旋转角是通过四张样张联合反解得到的（残差 ~2.7px）：
id4=顶面，id0=front，id1=behind，id2=left，id5=right；id0、id5 的贴纸相对
基准旋转了 90°。若以后重贴标记，更新这组参数即可。

相机内参
--------
未标定时用 --focal35（35mm 等效焦距，默认 26mm）按画面对角线估算 fx=fy，
主点取图像中心。此近似约 ±10% 尺度误差，需要精确结果请先做相机标定，
再用 --fx --fy --cx --cy 传入真实内参。

用法
----
    python cube_pose.py assets/cube_top_front.jpg
    python cube_pose.py assets/ --focal35 26          # 批量处理目录
    python cube_pose.py img.jpg --fx 1281 --fy 1281 --cx 639.5 --cy 853
    python cube_pose.py --camera 0                    # 实时摄像头（按 q 退出）
"""

import argparse
import csv
import glob
import json
import math
import os
import sys
import time

import cv2
import numpy as np

try:
    from phone_imu import PhoneIMU, quat_to_matrix
    from imu_fusion import ImuFusion, solve_calibration, rot_angle, quat_from_R
    from swingtwist import SwingTwistFusion, q_norm
except Exception:  # 没有相关模块时不影响纯视觉模式
    PhoneIMU = None
    quat_to_matrix = None
    ImuFusion = None
    solve_calibration = None
    rot_angle = None
    quat_from_R = None
    SwingTwistFusion = None
    q_norm = None

try:  # 避免 Windows 控制台中文乱码
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

# ----------------------------------------------------------------------------
# 已知实物参数（单位：米）
# ----------------------------------------------------------------------------
CUBE_EDGE = 0.060          # 方块棱长 60 mm
TAG_SIZE = 0.040           # AprilTag 黑框边长 40 mm

DICT_ID = cv2.aruco.DICT_APRILTAG_36H11

# 标记 ID -> 所在面（由四张样张的联合重投影误差反解得到，见 README.md）。
# 注意：assets 里的文件名是按拍摄视角起的，与方块的物理面并不一致，
# 这组映射才是方块上的真实贴法。
MARKER_FACE = {
    0: "front",
    1: "behind",
    2: "left",
    4: "top",
    5: "right",
    # 底面未贴/未建模
}

# 各标记绕自身面法向的贴纸旋转角（度）。手贴时未能保证同向，
# 这组角度同样是反解得到（其余面实测接近 0°/90°，允许 ±1° 贴纸误差）。
MARKER_INPLANE_DEG = {
    0: 90.0,
    1: 0.0,
    2: 0.0,
    4: 0.0,
    5: 90.0,
}

# 各面的标记系（x, y, z 三个单位轴）在方块本体系中的表示。
# z = 面法向（朝外），y = 标记图案正方向（假定朝方块 +Y，顶面朝 -Z）。
FACE_FRAMES = {
    "front":  dict(x=(-1, 0, 0), y=(0, 1, 0),  z=(0, 0, -1)),
    "behind": dict(x=(1, 0, 0),  y=(0, 1, 0),  z=(0, 0, 1)),
    "right":  dict(x=(0, 0, -1), y=(0, 1, 0),  z=(1, 0, 0)),
    "left":   dict(x=(0, 0, 1),  y=(0, 1, 0),  z=(-1, 0, 0)),
    "top":    dict(x=(1, 0, 0),  y=(0, 0, -1), z=(0, 1, 0)),
}

# 标记 4 个角点在标记系下的坐标（与 OpenCV 检测顺序一致）
_H = TAG_SIZE / 2.0
CORNERS_TAG = np.array([
    [-_H,  _H, 0.0],
    [ _H,  _H, 0.0],
    [ _H, -_H, 0.0],
    [-_H, -_H, 0.0],
], dtype=np.float64)

FACE_COLORS = {  # 画图用 BGR
    "front": (0, 0, 255),
    "behind": (255, 0, 0),
    "right": (0, 160, 255),
    "left": (255, 160, 0),
    "top": (0, 200, 0),
}


# ----------------------------------------------------------------------------
# 几何
# ----------------------------------------------------------------------------
def rot_z(deg):
    """绕标记轴 z 旋转（贴纸在面内的旋转角）。"""
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0],
                     [s,  c, 0.0],
                     [0.0, 0.0, 1.0]])


def face_rotation(face, inplane_deg=0.0):
    """返回标记系 -> 方块系的旋转矩阵 R（列 = 标记 x,y,z 轴）。"""
    f = FACE_FRAMES[face]
    R = np.column_stack([f["x"], f["y"], f["z"]]).astype(np.float64)
    return R @ rot_z(inplane_deg)


def face_center(face):
    """面的中心在方块系中的坐标。"""
    n = np.array(FACE_FRAMES[face]["z"], dtype=np.float64)
    return n * (CUBE_EDGE / 2.0)


def marker_corners_in_cube(face, inplane_deg=0.0):
    """该面上标记 4 角点在方块本体系下的 3D 坐标，顺序同检测结果。"""
    R = face_rotation(face, inplane_deg)
    t = face_center(face)
    return (R @ CORNERS_TAG.T).T + t


def default_intrinsics(width, height, focal35):
    """按 35mm 等效焦距估算内参。"""
    diag = math.hypot(width, height)
    fx = focal35 / 43.2666 * diag      # 全画幅对角线 43.2666 mm
    fy = fx
    cx = (width - 1) / 2.0
    cy = (height - 1) / 2.0
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)


def rotate_frame(img, angle):
    """按顺时针角度旋转画面（摄像头横竖屏方向不对时用）。"""
    if angle == 90:
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    if angle == 180:
        return cv2.rotate(img, cv2.ROTATE_180)
    if angle == 270:
        return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return img


def display_transform(frame, rotate_deg, scale):
    """仅用于窗口显示：先转再缩放，不影响检测/位姿计算。"""
    out = rotate_frame(frame, int(rotate_deg or 0))
    try:
        scale = float(scale)
    except (TypeError, ValueError):
        scale = 1.0
    if abs(scale - 1.0) > 1e-3:
        out = cv2.resize(out, None, fx=scale, fy=scale,
                         interpolation=cv2.INTER_AREA)
    return out


# ----------------------------------------------------------------------------
# 检测 + 位姿
# ----------------------------------------------------------------------------
def make_detector():
    dictionary = cv2.aruco.getPredefinedDictionary(DICT_ID)
    params = cv2.aruco.DetectorParameters()
    try:
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    except Exception:
        pass
    return cv2.aruco.ArucoDetector(dictionary, params)


def detect_markers(detector, gray):
    corners, ids, _ = detector.detectMarkers(gray)
    if ids is None:
        return [], np.empty((0,), dtype=int)
    return corners, ids.flatten()


def _translation_given_rotation(R, objp, imgp, K):
    """旋转固定时，平移由重投影方程线性求解（去畸变近似下精确）。"""
    P = (R @ objp.reshape(-1, 3).T).T
    pts = imgp.reshape(-1, 2)
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    u = (pts[:, 0] - cx) / fx
    v = (pts[:, 1] - cy) / fy
    n = len(P)
    A = np.zeros((2 * n, 3))
    b = np.zeros(2 * n)
    A[0::2, 0] = 1.0
    A[0::2, 2] = -u
    b[0::2] = u * P[:, 2] - P[:, 0]
    A[1::2, 1] = 1.0
    A[1::2, 2] = -v
    b[1::2] = v * P[:, 2] - P[:, 1]
    t, *_ = np.linalg.lstsq(A, b, rcond=None)
    return t


def _reproj_errors(rvec, tvec, objp, imgp, K, dist):
    proj, _ = cv2.projectPoints(objp, rvec, tvec, K, dist)
    return np.linalg.norm(proj.reshape(-1, 2) - imgp.reshape(-1, 2), axis=1)


def estimate_cube_pose(corners, ids, K, dist, pred_rot=None):
    """用所有可见标记的角点联合求解方块位姿。

    pred_rot 给定时（来自固连 IMU 的预测 R_方块->相机）：
        - 单标记帧固定该旋转，只线性求平移，消除平面翻转歧义造成的跳变；
        - 多标记帧仍用视觉联合 solvePnP。

    返回 dict：rvec, tvec, objp, imgp, used, point_errors, rmse, imu_stabilized
    """
    obj_list, img_list, used = [], [], []
    for mcorners, mid in zip(corners, ids):
        mid = int(mid)
        face = MARKER_FACE.get(mid)
        if face is None:
            continue
        obj_list.append(marker_corners_in_cube(face, MARKER_INPLANE_DEG.get(mid, 0.0)))
        img_list.append(np.asarray(mcorners, dtype=np.float64).reshape(4, 2))
        used.append((mid, face))

    if not used:
        return None

    objp = np.concatenate(obj_list, axis=0).reshape(-1, 1, 3)
    imgp = np.concatenate(img_list, axis=0).reshape(-1, 1, 2)

    imu_stabilized = False
    if pred_rot is not None and len(used) == 1:
        # 单标记：固定旋转，只求平移
        R = np.asarray(pred_rot, dtype=np.float64)
        tvec = _translation_given_rotation(R, objp, imgp, K)
        rvec = cv2.Rodrigues(R)[0].reshape(3)
        per_point = _reproj_errors(rvec, tvec, objp, imgp, K, dist)
        imu_stabilized = True
    else:
        flags = getattr(cv2, "SOLVEPNP_SQPNP", cv2.SOLVEPNP_ITERATIVE)
        ok, rvec, tvec = cv2.solvePnP(objp, imgp, K, dist, flags=flags)
        if not ok:
            ok, rvec, tvec = cv2.solvePnP(objp, imgp, K, dist,
                                          flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            return None
        try:
            rvec, tvec = cv2.solvePnPRefineLM(objp, imgp, K, dist, rvec, tvec)
        except Exception:
            pass
        per_point = _reproj_errors(rvec.reshape(3), tvec.reshape(3), objp, imgp, K, dist)

    rmse = float(np.sqrt(np.mean(per_point ** 2)))

    return dict(
        rvec=np.asarray(rvec).reshape(3),
        tvec=np.asarray(tvec).reshape(3),
        objp=objp,
        imgp=imgp,
        used=used,
        point_errors=per_point.reshape(-1, 4),
        rmse=rmse,
        imu_stabilized=imu_stabilized,
    )


def estimate_pose_fixed_rotation(corners, ids, K, dist, R):
    """给定旋转，仅用标记角点线性求平移（用于 swing-twist 融合姿态）。"""
    obj_list, img_list, used = [], [], []
    for mcorners, mid in zip(corners, ids):
        mid = int(mid)
        face = MARKER_FACE.get(mid)
        if face is None:
            continue
        obj_list.append(marker_corners_in_cube(face, MARKER_INPLANE_DEG.get(mid, 0.0)))
        img_list.append(np.asarray(mcorners, dtype=np.float64).reshape(4, 2))
        used.append((mid, face))
    if not used:
        return None
    objp = np.concatenate(obj_list, axis=0).reshape(-1, 1, 3)
    imgp = np.concatenate(img_list, axis=0).reshape(-1, 1, 2)
    R = np.asarray(R, dtype=np.float64)
    tvec = _translation_given_rotation(R, objp, imgp, K)
    rvec = cv2.Rodrigues(R)[0].reshape(3)
    per_point = _reproj_errors(rvec, tvec, objp, imgp, K, dist)
    return dict(
        rvec=rvec,
        tvec=tvec,
        objp=objp,
        imgp=imgp,
        used=used,
        point_errors=per_point.reshape(-1, 4),
        rmse=float(np.sqrt(np.mean(per_point ** 2))),
        imu_stabilized=True,
        fused=True,
    )


def process_frame_swingtwist(img, detector, K, dist, world_m, sw_fusion, imu,
                             max_rmse=8.0, min_tags=1):
    """tag-yaw + phone-tilt 融合的实时帧处理。"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    corners, ids = detect_markers(detector, gray)
    if len(ids) == 0:
        return None, None, ids

    raw = estimate_cube_pose(corners, ids, K, dist)
    q_cube = None
    heading_ok = False
    if raw is not None:
        Rvis = cv2.Rodrigues(np.asarray(raw["rvec"]).reshape(3, 1))[0]
        q_cube = quat_from_R(Rvis)
        used_ids = [mid for mid, _ in raw["used"]]
        heading_ok = (len(raw["used"]) >= 2) or (4 in used_ids)

    q_phone = None
    d = imu.latest if imu is not None else None
    if d is not None and abs(time.time() - d.get("wall_t", 0.0)) <= sw_fusion.stale_timeout:
        q_phone = q_norm(np.array([d["attW"], d["attX"], d["attY"], d["attZ"]],
                                  dtype=np.float64))

    # 零位锁存只用多面（非平面）PnP，避免单面翻转把零位 tilt 锁错
    latch_ok = raw is not None and len(raw["used"]) >= 2
    q_target = sw_fusion.update(q_cube, heading_ok, q_phone, latch_ok=latch_ok)
    if q_target is None:
        q_target = sw_fusion.frozen()

    if q_target is not None:
        Rf = quat_to_matrix(*q_target)
        result = estimate_pose_fixed_rotation(corners, ids, K, dist, Rf)
    else:
        result = raw

    if result is None:
        return None, None, ids
    rejected = (len(result["used"]) < min_tags or result["rmse"] > max_rmse)
    if rejected:
        overlay = draw_marker_boxes(img.copy(), corners, ids)
    else:
        overlay = draw_overlay(img, corners, ids, K, dist, result,
                               world_height_m=world_m)
    return result, overlay, ids


def pose_summary(result, K):
    """把解出的位姿整理成便于打印/存盘的形式。"""
    rvec, tvec = result["rvec"], result["tvec"]
    R, _ = cv2.Rodrigues(rvec)
    # 相机系 x右 y下 z前
    yaw = math.degrees(math.atan2(R[1, 0], R[0, 0]))          # R = Rz(yaw)Ry(pitch)Rx(roll)
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, -R[2, 0]))))
    roll = math.degrees(math.atan2(R[2, 1], R[2, 2]))
    return dict(
        markers={f"id{mid}": face for mid, face in result["used"]},
        n_markers=len(result["used"]),
        single_marker_ambiguous=len(result["used"]) == 1
        and not bool(result.get("imu_stabilized", False)),
        imu_stabilized=bool(result.get("imu_stabilized", False)),
        fused=bool(result.get("fused", False)),
        tvec_mm=[round(float(v) * 1000.0, 2) for v in tvec],
        distance_mm=round(float(np.linalg.norm(tvec)) * 1000.0, 2),
        R=[[round(float(v), 5) for v in row] for row in R],
        cube_axes_in_camera={
            "X": [round(float(v), 4) for v in R[:, 0]],
            "Y": [round(float(v), 4) for v in R[:, 1]],
            "Z": [round(float(v), 4) for v in R[:, 2]],
        },
        euler_deg=dict(
            note="R = Rz(yaw)*Ry(pitch)*Rx(roll)，基于相机系 x右 y下 z前",
            yaw=round(yaw, 2), pitch=round(pitch, 2), roll=round(roll, 2),
        ),
        reprojection_rmse_px=round(float(result["rmse"]), 3),
        per_marker_rmse_px={
            f"id{mid}_{face}": round(float(np.sqrt(np.mean(result["point_errors"][i] ** 2))), 3)
            for i, (mid, face) in enumerate(result["used"])
        },
    )


# ----------------------------------------------------------------------------
# 可视化
# ----------------------------------------------------------------------------
def draw_marker_boxes(out, corners, ids):
    """只画检测到的标记轮廓（位姿不可信时用）。"""
    for mcorners, mid in zip(corners, ids):
        face = MARKER_FACE.get(int(mid))
        color = FACE_COLORS.get(face, (200, 200, 200))
        pts = np.asarray(mcorners, dtype=np.int32).reshape(-1, 1, 2)
        cv2.polylines(out, [pts], True, color, 2, cv2.LINE_AA)
        label = f"id{int(mid)}:{face}" if face else f"id{int(mid)}:?"
        c = pts.reshape(-1, 2).mean(axis=0).astype(int)
        cv2.putText(out, label, (c[0] - 30, c[1]), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, color, 2, cv2.LINE_AA)
    return out


def draw_info_panel(out, lines, y0=28, line_h=26):
    """在画面左上角画半透明信息面板。"""
    if not lines:
        return out
    text_w = max(cv2.getTextSize(l, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0][0]
                 for l in lines)
    panel = out.copy()
    cv2.rectangle(panel, (8, y0 - 20), (18 + text_w, y0 + (len(lines) - 1) * line_h + 8),
                  (0, 0, 0), -1)
    cv2.addWeighted(panel, 0.45, out, 0.55, 0, out)
    for i, line in enumerate(lines):
        cv2.putText(out, line, (14, y0 + i * line_h), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def draw_world_frame(img, K, height_m, axis_len_m=0.1):
    """在画面中心画世界坐标系。

    原点：相机正下方 height_m 处的桌面点（画面中心）。
    世界系：X 画面右、Y 画面上、Z 竖直向上（朝相机）。
    假设光轴竖直向下（画面中心即原点方向）。
    """
    R_WC = np.diag([1.0, -1.0, -1.0])  # 相机系 -> 世界系
    R_CW = R_WC.T                      # 世界系 -> 相机系
    o = np.array([0.0, 0.0, height_m])
    axis_ends = [o + R_CW @ (np.eye(3)[i] * axis_len_m) for i in range(3)]
    pts = np.vstack([o] + axis_ends).reshape(-1, 1, 3)
    proj, _ = cv2.projectPoints(pts, np.zeros(3), np.zeros(3),
                                K, np.zeros((5, 1)))
    p = proj.reshape(-1, 2).astype(int)
    colors = [(0, 0, 255), (0, 200, 0), (255, 0, 0)]  # X红 Y绿 Z蓝 (BGR)
    for i, name in enumerate(("X", "Y")):
        cv2.line(img, tuple(p[0]), tuple(p[i + 1]), colors[i], 2, cv2.LINE_AA)
        cv2.putText(img, name, tuple(p[i + 1] + np.array([8, -6])),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, colors[i], 2, cv2.LINE_AA)
    # Z 轴沿光轴指向相机，投影退化为点：用“⊙”符号表示朝向观察者
    cv2.circle(img, tuple(p[0]), 8, colors[2], -1, cv2.LINE_AA)
    cv2.circle(img, tuple(p[0]), 3, (255, 255, 255), -1, cv2.LINE_AA)
    cv2.putText(img, "Z(out)", tuple(p[0] + np.array([10, 30])),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, colors[2], 2, cv2.LINE_AA)
    cv2.putText(img, "O", tuple(p[0] + np.array([10, -10])),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return img


def draw_overlay(img, corners, ids, K, dist, result, world_height_m=None):
    out = img.copy()
    draw_marker_boxes(out, corners, ids)
    rvec, tvec = result["rvec"], result["tvec"]

    # 方块线框
    h = CUBE_EDGE / 2.0
    verts = np.array([
        [-h, -h, -h], [h, -h, -h], [h, h, -h], [-h, h, -h],
        [-h, -h,  h], [h, -h,  h], [h, h,  h], [-h, h,  h],
    ])
    edges = [(0, 1), (1, 2), (2, 3), (3, 0),
             (4, 5), (5, 6), (6, 7), (7, 4),
             (0, 4), (1, 5), (2, 6), (3, 7)]
    proj, _ = cv2.projectPoints(verts, rvec, tvec, K, dist)
    proj = proj.reshape(-1, 2).astype(int)
    for a, b in edges:
        cv2.line(out, tuple(proj[a]), tuple(proj[b]), (0, 255, 255), 2, cv2.LINE_AA)

    # 方块本体轴（X红 Y绿 Z蓝，长度 0.75 棱长）
    cv2.drawFrameAxes(out, K, dist, rvec, tvec, CUBE_EDGE * 0.75, 2)

    # 位姿文字（半透明底板保证可读性）
    sx = pose_summary(result, K)
    lines = [
        f"markers: {','.join(f'id{k}' for k in sx['markers'])}",
        f"t_cam(mm): ({sx['tvec_mm'][0]:.1f}, {sx['tvec_mm'][1]:.1f}, {sx['tvec_mm'][2]:.1f})",
    ]
    if world_height_m is not None:
        # 世界系：原点在相机正下方 world_height_m 处；X 右、Y 上、Z 竖直向上
        wx = sx["tvec_mm"][0]
        wy = -sx["tvec_mm"][1]
        wz = world_height_m * 1000.0 - sx["tvec_mm"][2]
        lines.append(f"world(mm): ({wx:.1f}, {wy:.1f}, {wz:.1f})")
    lines.append(f"dist: {sx['distance_mm']:.1f} mm   rmse: {sx['reprojection_rmse_px']:.2f} px")
    return draw_info_panel(out, lines)


# ----------------------------------------------------------------------------
# 主流程
# ----------------------------------------------------------------------------
def process_frame(img, detector, K, dist, max_rmse=None, min_tags=1,
                  pred_rot=None, world_height_m=None):
    """检测并估位姿。

    max_rmse / min_tags 给定时用于实时模式的可信度过滤：不满足时只画检测框，
    位姿视为不可信（result 仍返回，便于终端打印诊断信息）。
    pred_rot 给定时启用 IMU 预测约束（单标记帧固定旋转、只求平移）。
    world_height_m 给定时，在信息面板中附加世界系坐标。
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    corners, ids = detect_markers(detector, gray)
    if len(ids) == 0:
        return None, None, ids
    result = estimate_cube_pose(corners, ids, K, dist, pred_rot=pred_rot)
    if result is None:
        return None, None, ids
    rejected = len(result["used"]) < min_tags
    if max_rmse is not None and result["rmse"] > max_rmse:
        rejected = True
    if rejected:
        return result, draw_marker_boxes(img.copy(), corners, ids), ids
    overlay = draw_overlay(img, corners, ids, K, dist, result,
                           world_height_m=world_height_m)
    return result, overlay, ids


def collect_inputs(paths):
    files = []
    for p in paths:
        if os.path.isdir(p):
            files += sorted(glob.glob(os.path.join(p, "*.jpg")) +
                            glob.glob(os.path.join(p, "*.jpeg")) +
                            glob.glob(os.path.join(p, "*.png")))
        else:
            files.append(p)
    seen, out = set(), []
    for f in files:
        key = os.path.abspath(f)
        if key not in seen and os.path.isfile(f):
            seen.add(key)
            out.append(f)
    return out


def run_imu_calibration(cap, detector, K, dist, imu, args):
    """采集视觉(>=2 标记) + IMU 时间对齐样本，求解 A、B 并保存。"""
    pairs = []
    metas = []  # (vision_rmse, imu_yaw, imu_pitch, imu_roll)
    t0 = time.time()
    print(f"开始 IMU 标定（最多 {args.calib_seconds:.0f} 秒）：请手持方块换到不同朝向，"
          "每个朝向保持静止约 1 秒；过程中尽量保持 >=2 个标记可见。")
    while time.time() - t0 < args.calib_seconds and len(pairs) < 400:
        ok, frame = cap.read()
        if not ok:
            break
        frame = rotate_frame(frame, args.rotate)
        res, ov, ids = process_frame(frame, detector, K, dist,
                                     max_rmse=5.0, min_tags=2)
        cv2.imshow("imu calibration", display_transform(
            ov if ov is not None else frame, args.display_rotate, args.display_scale))
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
        if res is None:
            continue
        sx = pose_summary(res, K)
        if sx["n_markers"] < 2 or sx["reprojection_rmse_px"] > 5.0:
            continue
        d = imu.latest
        if d is None or d.get("attW") is None:
            continue
        if abs(time.time() - d.get("wall_t", 0.0)) > 0.25:
            continue
        # 只接受静止样本：运动中视觉帧与 16Hz IMU 的时间错位会带来十几度误差
        speed = imu.angular_speed_dps()
        if speed is None or speed > 8.0:
            continue
        Rmc = cv2.Rodrigues(np.asarray(res["rvec"]).reshape(3, 1))[0]
        Rwd = quat_to_matrix(d["attW"], d["attX"], d["attY"], d["attZ"])
        pairs.append((Rmc, Rwd))
        metas.append((sx["reprojection_rmse_px"], d.get("yaw"), d.get("pitch"), d.get("roll")))
        if len(pairs) % 25 == 0:
            print(f"  已采集 {len(pairs)} 对样本（{time.time() - t0:.0f}s）")
        # 朝向多样性足够就提前结束
        if len(pairs) >= 60 and len(pairs) % 10 == 0:
            idx = list(range(0, len(pairs), max(1, len(pairs) // 20)))
            div = 0.0
            for a_i in range(len(idx)):
                for b_i in range(a_i + 1, len(idx)):
                    div = max(div, math.degrees(
                        rot_angle(pairs[idx[a_i]][1] @ pairs[idx[b_i]][1].T)))
            if div >= 50.0:
                print(f"  朝向多样性已足够（{div:.0f}°），提前结束采集")
                break
        time.sleep(0.15)

    if len(pairs) < 15:
        print(f"标定失败：只采集到 {len(pairs)} 对样本（至少需要 15 对，"
              "且过程中要改变方块朝向）")
        return

    # 检查朝向多样性（避免静止不动导致约束退化）
    max_div = 0.0
    step = max(1, len(pairs) // 40)
    for i in range(0, len(pairs), step):
        for j in range(i + 1, len(pairs), step):
            ang = math.degrees(rot_angle(pairs[i][1] @ pairs[j][1].T))
            if ang > max_div:
                max_div = ang
    if max_div < 15.0:
        print(f"标定失败：采集到的方块朝向变化太小（最大 {max_div:.1f}°）。"
              "请手持方块多翻转几个方向再试。")
        return
    try:
        cal = solve_calibration(pairs)
    except Exception as e:
        print(f"标定失败：{e}")
        return
    fusion = ImuFusion(cal["A"], cal["B"])
    fusion.save(args.calib_imu, extra={
        "n_samples": cal["n"],
        "axis_pairs": cal["axis_pairs"],
        "residual_median_deg": round(cal["residual_median_deg"], 4),
        "residual_max_deg": round(cal["residual_max_deg"], 4),
    })
    # 逐样本残差诊断
    resid = np.asarray([math.degrees(rot_angle(Rmc @ (cal["A"] @ Rwd @ cal["B"]).T))
                        for Rmc, Rwd in pairs])
    sample_csv = os.path.join(os.path.dirname(args.calib_imu) or ".",
                              "imu_calib_samples.csv")
    with open(sample_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["idx", "vision_rmse_px", "imu_yaw", "imu_pitch", "imu_roll",
                    "residual_deg"])
        for i, ((Rmc, Rwd), m, r) in enumerate(zip(pairs, metas, resid)):
            w.writerow([i, round(m[0], 3), m[1], m[2], m[3], round(float(r), 3)])
    print(f"标定完成：{cal['n']} 对样本，轴约束 {cal['axis_pairs']} 个，"
          f"残差 p50={np.median(resid):.2f}° p90={np.percentile(resid, 90):.2f}° "
          f"max={resid.max():.2f}°")
    print(f"逐样本诊断已保存: {sample_csv}")
    print(f"已保存: {args.calib_imu}")
    print("下一步直接运行 run.bat（或 python cube_pose.py）即可。")


def load_config():
    """读取同目录下的 config.json（不存在则返回空 dict）。"""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.json")
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def main():
    cfg = load_config()
    ap = argparse.ArgumentParser(description="AprilTag 正方体单目位姿估计")
    ap.add_argument("images", nargs="*", help="输入图片或目录")
    ap.add_argument("--camera", type=int, default=cfg.get("camera"),
                    help="摄像头编号（默认读 config.json）")
    ap.add_argument("--focal35", type=float, default=26.0,
                    help="35mm 等效焦距，用于估算内参（默认 26）")
    ap.add_argument("--fx", type=float, default=None)
    ap.add_argument("--fy", type=float, default=None)
    ap.add_argument("--cx", type=float, default=None)
    ap.add_argument("--cy", type=float, default=None)
    ap.add_argument("--outdir", default="out", help="标注结果输出目录")
    ap.add_argument("--json", default=None, help="把结果写成 JSON 文件")
    ap.add_argument("--rotate", type=int, default=None, choices=[0, 90, 180, 270],
                    help="处理用画面顺时针旋转角度（默认读 config.json）")
    ap.add_argument("--display-rotate", type=int, default=cfg.get("display_rotate"),
                    choices=[0, 90, 180, 270],
                    help="仅窗口显示的旋转角度（默认读 config.json）")
    ap.add_argument("--display-scale", type=float, default=cfg.get("display_scale"),
                    help="仅窗口显示的缩放比例（默认读 config.json）")
    ap.add_argument("--world-height-mm", type=float, default=cfg.get("world_height_mm"),
                    help="世界系原点在相机正下方的高度（mm，0=关闭；默认读 config.json）")
    ap.add_argument("--backend", default=None, choices=["any", "dshow", "msmf"],
                    help="摄像头后端（默认读 config.json，Plugcam 用 dshow）")
    ap.add_argument("--max-rmse", type=float, default=8.0,
                    help="实时模式重投影误差阈值（px），超过则丢弃该帧位姿")
    ap.add_argument("--min-tags", type=int, default=1,
                    help="实时模式最少标记数，建议 2（单标记存在平面翻转歧义）")
    ap.add_argument("--imu-url", default=cfg.get("imu_url"),
                    help="phyphox 姿态接口地址（默认读 config.json）")
    ap.add_argument("--calib-imu", default=None, metavar="PATH",
                    help="标定相机-方块-IMU（采集样本并保存标定文件，需 --imu-url）")
    ap.add_argument("--recalibrate", action="store_true",
                    help="重新标定 IMU，保存到配置的标定路径")
    ap.add_argument("--imu-calib", default=cfg.get("imu_calib"), metavar="PATH",
                    help="加载标定文件，启用单标记 IMU 姿态稳定（默认读 config.json）")
    ap.add_argument("--calib-seconds", type=float, default=90.0,
                    help="IMU 标定采集时长上限（秒）")
    ap.add_argument("--fusion", choices=["off", "calib", "swingtwist"],
                    default=cfg.get("fusion", "calib"),
                    help="融合模式：off/calib/swingtwist（默认读 config.json）")
    ap.add_argument("--mount-preset", type=int, default=cfg.get("phone_mount_preset", 0),
                    help="手机安装预设 0-7，运行中按 m 切换")
    ap.add_argument("--phone-stale", type=float,
                    default=cfg.get("phone_stale_timeout_s", 0.5),
                    help="手机姿态过期阈值（秒）")
    ap.add_argument("--invert-tag-z", action="store_true",
                    default=cfg.get("tag_rotation_invert_z", False),
                    help="反转 tag 绕 z 的 yaw 符号")
    ap.add_argument("--phone-gain", type=float, default=cfg.get("phone_gain", 1.0))
    ap.add_argument("--phone-deadzone", type=float,
                    default=cfg.get("phone_deadzone_deg", 0.0))
    ap.add_argument("--phone-max-tilt", type=float,
                    default=cfg.get("phone_max_tilt_deg", 180.0))
    ap.add_argument("--phone-smoothing", type=float,
                    default=cfg.get("phone_smoothing", 0.0))
    ap.add_argument("--log", default=cfg.get("log"),
                    help="实时模式把位姿+IMU 逐帧写入 CSV（默认读 config.json）")
    args = ap.parse_args()

    if args.recalibrate and not args.calib_imu:
        args.calib_imu = args.imu_calib or os.path.join("out", "imu_calib.json")

    BACKENDS = {"any": cv2.CAP_ANY, "dshow": cv2.CAP_DSHOW, "msmf": cv2.CAP_MSMF}

    if not args.images and args.camera is None:
        ap.error("请在 config.json 里配置 camera，或使用 --camera 0")

    detector = make_detector()
    dist = np.zeros((5, 1), dtype=np.float64)
    all_results = {}

    # 有图片参数时优先按图片处理；否则进入实时模式
    if args.camera is not None and not args.images:
        if args.backend is None:
            args.backend = cfg.get("backend", "any")
        if args.rotate is None:
            args.rotate = int(cfg.get("rotate", 0))
        if args.display_rotate is None:
            args.display_rotate = int(cfg.get("display_rotate", 0))
        if args.display_scale is None:
            args.display_scale = float(cfg.get("display_scale", 1.0))
        if args.world_height_mm is None:
            args.world_height_mm = float(cfg.get("world_height_mm", 0))
        cap = cv2.VideoCapture(args.camera, BACKENDS[args.backend])
        if not cap.isOpened():
            sys.exit(f"无法打开摄像头 {args.camera}（backend={args.backend}）")
        ok, frame = cap.read()
        if not ok:
            sys.exit("摄像头读取失败")
        frame = rotate_frame(frame, args.rotate)
        K = default_intrinsics(frame.shape[1], frame.shape[0], args.focal35)
        if args.fx is not None:
            K = np.array([[args.fx, 0, args.cx if args.cx is not None else frame.shape[1] / 2],
                          [0, args.fy if args.fy is not None else args.fx,
                           args.cy if args.cy is not None else frame.shape[0] / 2],
                          [0, 0, 1]], dtype=np.float64)
        print(f"摄像头 {args.camera}（{args.backend}）已打开，"
              f"画面 {frame.shape[1]}x{frame.shape[0]}，按 q 退出")

        # 可选：接入 phyphox 手机姿态
        imu = None
        if args.imu_url:
            if PhoneIMU is None:
                print("[提示] 未找到 phone_imu.py，忽略 --imu-url")
            else:
                imu = PhoneIMU(args.imu_url)
                imu.start()
                for _ in range(15):  # 等首次数据（最多 1.5s）
                    if imu.latest is not None:
                        break
                    time.sleep(0.1)
                if imu.latest:
                    print(f"IMU 已连接: {args.imu_url}  "
                          f"yaw={imu.latest['yaw']:.1f}° "
                          f"pitch={imu.latest['pitch']:.1f}° "
                          f"roll={imu.latest['roll']:.1f}°")
                else:
                    print(f"[提示] IMU 连接失败: {imu.last_error}")

        # 标定模式：采集视觉+IMU 样本，保存 A、B 后退出
        if args.calib_imu:
            if imu is None:
                sys.exit("--calib-imu 需要 --imu-url 且 IMU 在线")
            run_imu_calibration(cap, detector, K, dist, imu, args)
            imu.stop()
            cap.release()
            cv2.destroyAllWindows()
            return

        # swing-twist 融合：tag 负责 yaw、手机负责 tilt
        sw_fusion = None
        if args.fusion == "swingtwist":
            if SwingTwistFusion is None or quat_from_R is None:
                print("[提示] 未找到 swingtwist.py，退回纯视觉模式")
            elif imu is None:
                print("[提示] swingtwist 需要 --imu-url，退回纯视觉模式")
            else:
                q_ct = quat_from_R(face_rotation("top", 0.0))
                sw_fusion = SwingTwistFusion(
                    q_ct, preset=args.mount_preset,
                    stale_timeout=args.phone_stale,
                    invert_z=args.invert_tag_z,
                    gain=args.phone_gain,
                    deadzone_deg=args.phone_deadzone,
                    max_tilt_deg=args.phone_max_tilt,
                    smoothing=args.phone_smoothing)
                print(f"融合模式: swingtwist  手机安装预设 {sw_fusion.preset_name()}"
                      "（运行中按 m 切换）")

        # calib 模式：加载 A/B 标定
        fusion = None
        if args.fusion == "calib" and args.imu_calib:
            if ImuFusion is None:
                print("[提示] 未找到 imu_fusion.py，忽略 --imu-calib")
            else:
                try:
                    fusion = ImuFusion.load(args.imu_calib)
                    print(f"IMU 标定已加载: {args.imu_calib}")
                except Exception as e:
                    print(f"[提示] 加载标定失败: {e}")

        # 可选：逐帧记录 CSV（位姿 + IMU），便于后续离线融合
        log_file = log_writer = None
        if args.log:
            log_file = open(args.log, "w", newline="", encoding="utf-8")
            log_writer = csv.writer(log_file)
            log_writer.writerow([
                "wall_t", "n_markers", "rmse_px", "imu_stab",
                "tx_mm", "ty_mm", "tz_mm", "dist_mm",
                "cube_yaw", "cube_pitch", "cube_roll",
                "imu_w", "imu_x", "imu_y", "imu_z",
                "imu_yaw", "imu_pitch", "imu_roll", "imu_t"])

        black_run = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = rotate_frame(frame, args.rotate)

            if frame.mean() < 5:  # 手机端没推流时常见全黑帧
                black_run += 1
                if black_run in (1, 60, 300):
                    print("\n[提示] 画面接近全黑：请检查手机端 Plugcam 是否在推流"
                          "（保持亮屏/App 在前台）。")
                cv2.imshow("cube pose", display_transform(
                    frame, args.display_rotate, args.display_scale))
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("m") and sw_fusion is not None:
                    print(f"\n手机安装预设 -> {sw_fusion.cycle_preset()}")
                continue
            black_run = 0

            world_m = (args.world_height_mm / 1000.0
                       if args.world_height_mm and args.world_height_mm > 0 else None)
            if sw_fusion is not None:
                result, overlay, ids = process_frame_swingtwist(
                    frame, detector, K, dist, world_m, sw_fusion, imu,
                    max_rmse=args.max_rmse, min_tags=args.min_tags)
            else:
                pred_rot = None
                if fusion is not None and imu is not None:
                    pred_rot = fusion.predict(imu.latest)
                result, overlay, ids = process_frame(
                    frame, detector, K, dist,
                    max_rmse=args.max_rmse, min_tags=args.min_tags,
                    pred_rot=pred_rot, world_height_m=world_m)
            sx = None
            valid = False
            if result is not None:
                sx = pose_summary(result, K)
                valid = (sx["n_markers"] >= args.min_tags and
                         sx["reprojection_rmse_px"] <= args.max_rmse)
                if valid:
                    warn = ""
                    if sx["single_marker_ambiguous"]:
                        warn = "  [单标记：有平面翻转歧义]"
                    elif sx["imu_stabilized"]:
                        warn = "  [IMU 稳定旋转]"
                    if sx.get("fused"):
                        warn += "  [swing-twist融合]"
                    print(f"t(mm)={sx['tvec_mm']}  dist={sx['distance_mm']}mm  "
                          f"rmse={sx['reprojection_rmse_px']}px  "
                          f"markers={list(sx['markers'])}{warn}", end="\r")
                else:
                    print(f"[丢弃低可信帧] markers={list(sx['markers'])} "
                          f"rmse={sx['reprojection_rmse_px']}px",
                          end="\r")
                if overlay is not None:
                    frame = overlay

            # 世界坐标系（原点：相机正下方桌面上 1m 高度处）
            if world_m is not None:
                frame = draw_world_frame(frame, K, world_m)

            # 叠加手机姿态信息
            if imu is not None and imu.latest is not None:
                d = imu.latest
                lines = [f"imu: yaw={d['yaw']:.1f} pitch={d['pitch']:.1f} "
                         f"roll={d['roll']:.1f}"]
                if not d.get("measuring", True):
                    lines[0] += "  [实验未运行]"
                n_lines = 4 if world_m is not None else 3
                y0 = 28 + (n_lines * 26 + 14 if valid else 0)
                frame = draw_info_panel(frame, lines, y0=y0)

            # 记录日志
            if log_writer is not None and valid and sx is not None:
                row = [f"{time.time():.3f}", sx["n_markers"], sx["reprojection_rmse_px"],
                       1 if sx["imu_stabilized"] else 0,
                       *sx["tvec_mm"], sx["distance_mm"],
                       sx["euler_deg"]["yaw"], sx["euler_deg"]["pitch"],
                       sx["euler_deg"]["roll"]]
                if imu is not None and imu.latest is not None:
                    d = imu.latest
                    row += [d["attW"], d["attX"], d["attY"], d["attZ"],
                            d["yaw"], d["pitch"], d["roll"], d["attT"]]
                else:
                    row += [""] * 8
                log_writer.writerow(row)

            cv2.imshow("cube pose", display_transform(
                frame, args.display_rotate, args.display_scale))
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("m") and sw_fusion is not None:
                print(f"\n手机安装预设 -> {sw_fusion.cycle_preset()}")

        if imu is not None:
            imu.stop()
        if log_file is not None:
            log_file.close()
        cap.release()
        cv2.destroyAllWindows()
        return

    files = collect_inputs(args.images)
    if not files:
        sys.exit("未找到输入图片")

    os.makedirs(args.outdir, exist_ok=True)

    for path in files:
        img = cv2.imread(path)
        if img is None:
            print(f"[跳过] 读取失败: {path}")
            continue
        img = rotate_frame(img, args.rotate if args.rotate is not None else 0)

        if args.fx is not None:
            K = np.array([
                [args.fx, 0, args.cx if args.cx is not None else (img.shape[1] - 1) / 2],
                [0, args.fy if args.fy is not None else args.fx,
                 args.cy if args.cy is not None else (img.shape[0] - 1) / 2],
                [0, 0, 1],
            ], dtype=np.float64)
        else:
            K = default_intrinsics(img.shape[1], img.shape[0], args.focal35)

        result, overlay, ids = process_frame(img, detector, K, dist)
        name = os.path.basename(path)
        print(f"\n=== {name} ===")
        print(f"内参: fx={K[0,0]:.1f} fy={K[1,1]:.1f} cx={K[0,2]:.1f} cy={K[1,2]:.1f}"
              f"  ({'估算' if args.fx is None else '手动指定'})")
        print(f"检测到标记: {ids.tolist() if len(ids) else '无'}")
        if result is None:
            print("未检测到可用标记，无法求位姿")
            continue

        sx = pose_summary(result, K)
        print(f"使用标记: {sx['markers']}")
        print(f"方块中心 t (mm): {sx['tvec_mm']}   相机到方块距离: {sx['distance_mm']} mm")
        print(f"姿态欧拉角: yaw={sx['euler_deg']['yaw']}°, "
              f"pitch={sx['euler_deg']['pitch']}°, roll={sx['euler_deg']['roll']}°")
        print(f"重投影 RMSE: {sx['reprojection_rmse_px']} px")
        for k, v in sx["per_marker_rmse_px"].items():
            print(f"   {k}: {v} px")
        all_results[name] = sx

        out_path = os.path.join(args.outdir, os.path.splitext(name)[0] + "_pose.jpg")
        cv2.imwrite(out_path, overlay)
        print(f"标注图: {out_path}")

    if args.json and all_results:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(all_results, f, ensure_ascii=False, indent=2)
        print(f"\n结果已写入 {args.json}")


if __name__ == "__main__":
    main()
