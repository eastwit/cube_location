#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""phyphox 手机姿态数据客户端

手机端用 phyphox 的远程接口暴露姿态数据（实测 192.168.1.109:8080）：

    GET /get?attW&attX&attY&attZ&yaw&pitch&roll&attT

返回 JSON：
    {"buffer": {"attW": {"size":0, "updateMode":"single", "buffer":[0.487...]}, ...},
     "status": {"measuring": true, ...}}

其中：
  - attW/X/Y/Z 为姿态四元数 (w, x, y, z)，约定同 Android 旋转矢量
  - yaw / pitch / roll 为欧拉角，单位为度
  - attT 为实验内时间（秒）
  - 更新率约 16 Hz（实测）
"""
import collections
import json
import math
import threading
import time
import urllib.request

import numpy as np

DEFAULT_URL = "http://192.168.1.109:8080"
BUFFERS = ("attW", "attX", "attY", "attZ", "yaw", "pitch", "roll", "attT")


def _last_value(buf_dict):
    """兼容 phyphox 的 buffer（数组）和 value（单值）两种返回格式。"""
    arr = buf_dict.get("buffer")
    if arr:
        return float(arr[-1])
    if "value" in buf_dict:
        return float(buf_dict["value"])
    return None


def fetch(url=DEFAULT_URL, timeout=1.0):
    """读取一次姿态数据，失败抛异常。返回 dict。"""
    query = "&".join(BUFFERS)
    req = urllib.request.Request(f"{url.rstrip('/')}/get?{query}")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.load(resp)
    buffers = data.get("buffer", {})
    out = {name: _last_value(buffers.get(name, {})) for name in BUFFERS}
    status = data.get("status", {})
    out["measuring"] = bool(status.get("measuring", False))
    out["wall_t"] = time.time()  # 本机时间戳，便于和视觉帧对齐
    return out


class PhoneIMU(threading.Thread):
    """后台线程轮询手机姿态，latest 属性始终是最近一帧。

    用法：
        imu = PhoneIMU(); imu.start()
        ...
        if imu.latest: print(imu.latest["yaw"], ...)
        imu.stop()
    """

    def __init__(self, url=DEFAULT_URL, period=0.05, timeout=1.0):
        super().__init__(daemon=True)
        self.url = url
        self.period = period
        self.timeout = timeout
        self.latest = None
        self.last_error = None
        self.history = collections.deque(maxlen=200)
        self._stop_event = threading.Event()

    def run(self):
        while not self._stop_event.is_set():
            try:
                sample = fetch(self.url, self.timeout)
                self.latest = sample
                self.history.append(sample)
                self.last_error = None
            except Exception as e:  # 网络抖动/手机切后台都按掉线处理
                self.last_error = str(e)
            self._stop_event.wait(self.period)

    def angular_speed_dps(self):
        """由最近两个姿态样本估计角速度（度/秒），用于判断是否静止。"""
        if len(self.history) < 2:
            return None
        a, b = self.history[-2], self.history[-1]
        dt = b["wall_t"] - a["wall_t"]
        if dt <= 1e-6:
            return None
        Ra = quat_to_matrix(a["attW"], a["attX"], a["attY"], a["attZ"])
        Rb = quat_to_matrix(b["attW"], b["attX"], b["attY"], b["attZ"])
        rel = Ra.T @ Rb
        c = max(-1.0, min(1.0, (np.trace(rel) - 1.0) / 2.0))
        return math.degrees(math.acos(c)) / dt

    def stop(self):
        self._stop_event.set()


def quat_to_matrix(w, x, y, z):
    """四元数 -> 3x3 旋转矩阵（设备 -> 世界，与 Android 旋转矢量一致）。"""
    import numpy as np
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n == 0:
        return np.eye(3)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


if __name__ == "__main__":
    # 简单自测：连续打印 3 秒姿态
    t0 = time.time()
    try:
        while time.time() - t0 < 3:
            d = fetch()
            print(f"yaw={d['yaw']:8.2f}° pitch={d['pitch']:7.2f}° roll={d['roll']:8.2f}° "
                  f"q=({d['attW']:.4f},{d['attX']:.4f},{d['attY']:.4f},{d['attZ']:.4f}) "
                  f"measuring={d['measuring']}")
            time.sleep(0.2)
    except Exception as e:
        print("读取失败:", e)
