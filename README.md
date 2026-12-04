# cube_location

正方体 AprilTag 单目位姿估计实验。

## 快速开始

- **双击 `run.bat`**：直接启动实时位姿估计（常用参数已固化）
- **双击 `calibrate.bat`**：重新标定固连 IMU
- 配置都在 `config.json` 里（摄像头、后端、旋转、phyphox 地址、标定文件、日志路径），
  改配置即可，命令行参数仍可临时覆盖
- 窗口显示：`display_rotate`（默认 90）+ `display_scale`（默认 0.6667，
  即旋转后缩到 2/3，1920×1080 → 1280×720），只影响窗口，不影响检测/位姿
- 世界系原点高度：`world_height_mm`（默认 1000，原点在相机正下方 1m 的桌面上）

## 实物信息

- 载体：一个正方体，侧面 4 张 + 顶面 1 张 AprilTag（底面未贴）
- 码类型：**AprilTag 36h11**（OpenCV `DICT_APRILTAG_36H11`）
- 单个码实际宽度：**40 mm**（OpenCV `markerLength` = 黑色方框外边缘边长）
- 正方体棱长：**60 mm**；40mm 码居中贴，四周约留 10mm 白边
- 位姿估计参数：`markerLength = 0.04`（m）

## 标记 ID 与物理面映射（实测）

**注意：`assets/` 里的文件名是按拍摄视角起的，不代表方块的物理面。** 由四张样张
联合重投影误差反解出的真实贴法如下（以顶面 id4 为零基准）：

| 物理面 | 标记 ID | 贴纸绕面法向旋转 |
|---|---|---|
| top（顶面） | **4** | 0° |
| front | **0** | 90° |
| behind（后） | **1** | 0° |
| left | **2** | 0° |
| right | **5** | 90° |
| bottom（底面） | 未贴/未建模 | — |

- 四张图联合拟合残差约 2.7 px，几何自洽。
- 方块有 4 重对称性：整体绕竖直轴旋转 90° 的标签命名是等价的；上表选取的是
  与文件名多数吻合的一组。
- 若重贴标记，请同步更新 `cube_pose.py` 中的 `MARKER_FACE` /
  `MARKER_INPLANE_DEG`。

## 图片素材（assets/）

| 文件（视角名） | 可见内容（标记 ID） |
|---|---|
| `cube_top_front.jpg` | 顶面 4 + 侧面 0 |
| `cube_top_right.jpg` | 顶面 4 + 侧面 5 |
| `cube_top_left.jpg` | 顶面 4 + 侧面 2 |
| `cube_top_behind.jpg` | 顶面 4 + 侧面 1 |

四张均为同一正方体、不同朝向的拍摄，顶面标记 4 恒定可见。

## 位姿估计（cube_pose.py）

原理：检测标记 → 把每个可见标记的 4 个角点按“物理面 + 贴纸旋转”映射到方块
本体坐标系下的 3D 坐标 → 把所有可见标记的角点放在一起联合 `solvePnP`
（SQPNP 初值 + LM 精化）→ 一次解出方块位姿。多标记信息在联合 PnP 中自然融合，
无需手工平均；同一画面看到 1 个面或 2 个面都能工作。

坐标约定：

- 方块本体坐标系 body：原点在方块中心，X 右、Y 上、Z 指向 behind 面
  （front 面外法向为 -Z）
- 世界坐标系（桌面原点，用于显示/输出）：原点 = 相机正下方桌面点（相机高度
  1m，画面中心），X 画面右、Y 画面上、Z 竖直向上；画面中心绘制 X/Y 轴和
  Z 的“朝观察者”圆点标记。方块世界坐标 = `(x_cam, -y_cam, H - z_cam)`，
  H 为 `config.json` 中的 `world_height_mm`（默认 1000，设 0 关闭）。
  该换算假设相机光轴竖直向下；若有明显倾角，世界坐标会有系统偏差。
- 相机坐标系：OpenCV 约定，x 右、y 下、z 朝前
- 旋转：`R` 为 body→camera；欧拉角按 `R = Rz(yaw)·Ry(pitch)·Rx(roll)`
  （基于相机系），仅作参考，精确使用请用旋转矩阵

用法：

```bash
python cube_pose.py                                   # 实时模式（读 config.json）
python cube_pose.py assets/cube_top_front.jpg          # 单张
python cube_pose.py assets --json out/results.json     # 批量 + 存 JSON
python cube_pose.py img.jpg --fx 1228 --fy 1228 --cx 639 --cy 852   # 指定内参
python cube_pose.py --recalibrate                      # 重新标定 IMU
```

### 接入摄像头（Plugcam）

实测环境：Plugcam 把手机注册为摄像头 **index 1**（笔记本内置摄像头是 index 0），
输出 1920×1080，`dshow` 后端最稳；画面横置，需要顺时针旋转 90°：

```bash
python cube_pose.py --camera 1 --backend dshow --rotate 90
```

- 抓帧实测可同时检测到 3 个面（id5 right + id4 top + id0 front），联合位姿正常。
- 实时连续测试：检测率 100%，平均重投影 RMSE ≈3.7px，静止时距离抖动约 ±3mm；
  成功样例：距离 424mm、RMSE 5.3px（标注图见 `out/live_pose.jpg`）。
- 可信度过滤：`--max-rmse`（默认 8px，超阈值帧只显示检测框）和
  `--min-tags`（建议设 2；单标记存在平面翻转歧义，终端会给出提示）。
- 窗口里看到全黑时：确认手机保持亮屏、Plugcam App 在前台推流；脚本会在终端提示。
- 摄像头方向不对可换 `--rotate 0/90/180/270`；后端可选 `any/dshow/msmf`。
- 窗口太大/方向不合适：改 `config.json` 的 `display_rotate`（窗口旋转）和
  `display_scale`（缩放），或命令行 `--display-rotate` / `--display-scale`。

### 固连手机 IMU（phyphox）：单面姿态稳定

系统结构（双手机）：

- **相机手机**（Plugcam）**固定不动**（如吊装），拍摄方块标记
- **第二台手机固连在方块上**，phyphox 通过 HTTP 提供其世界系姿态，
  实测地址 `http://192.168.1.109:8080`，约 16 Hz
- 相机在高处时，只有 1 个面可见的帧靠视觉解姿态会翻转跳变；用固连 IMU
  预测姿态后，单标记帧固定旋转、只线性求平移，姿态不再跳变

模型：`R_方块→相机 = A · R_世界→手机 · B`

- `A`：世界系 → 相机系（相机固定，常数）
- `B`：方块系 → 手机设备系（固连安装，常数）
- 两者都由一次标定求出（`imu_fusion.py`）

phyphox 接口：

```
GET /get?attW&attX&attY&attZ&yaw&pitch&roll&attT
```

- 内容：四元数 `attW/X/Y/Z` + 欧拉角 `yaw/pitch/roll`（度）+ 时间戳 `attT`
- 这是陀螺仪+加速度计融合后的**姿态**，不是原始角速度

**标定（一次；相机或手机安装位置变动后需重标）**

```bash
python cube_pose.py --camera 1 --backend dshow --rotate 90 \
    --imu-url http://192.168.1.109:8080 \
    --calib-imu out/imu_calib.json
```

标定要点：**换到不同朝向后停稳约 1 秒再采样**（脚本只接受角速度 <8°/s 的
静止样本，运动中 16Hz IMU 与视觉帧的几十毫秒错位会带来十几度误差）。
至少 15 对样本；朝向变化足够（≥50°）会自动提前结束。完成后打印残差并保存：

- 实测（2026-12-04，60 对静止样本）：残差 **p50≈1.1°、p90≈1.7°、max≈2.2°**
- 逐样本诊断写入 `out/imu_calib_samples.csv`

**运行（单标记自动稳定）**

```bash
python cube_pose.py --camera 1 --backend dshow --rotate 90 \
    --imu-url http://192.168.1.109:8080 \
    --imu-calib out/imu_calib.json \
    --log out/live_log.csv
```

- 多标记帧：视觉联合 solvePnP
- 单标记帧：使用 IMU 预测旋转 + 线性平移求解，终端显示 `[IMU 稳定旋转]`
- IMU 样本超过 0.5s 未更新时自动退回普通视觉求解
- `--log` 记录逐帧位姿 + IMU，CSV 中 `imu_stab` 列标记是否用了 IMU 稳定
- 单独测试 IMU 连接：`python phone_imu.py`（连续打印 3 秒姿态）

**实测验证（2026-12-04，手持方块在相机下方）**

- 单标记帧 517 帧中 506 帧走 IMU 稳定路径（其余 11 帧为 IMU 短暂过期）
- 单标记稳定帧的帧间姿态变化：p50 = 0.00°、p90 = 0.47°（静止时几乎零跳变）
- 快速转动时最大帧间变化约 19°，来自 IMU 16Hz 采样间隔（非翻转歧义）；
  如需更快运动下也平滑，可提高 phyphox 输出频率或增加原始陀螺仪积分
- 标注样例：`out/imu_stab_overlay.jpg`

输出：方块中心在相机系下的平移 `t`（mm）、到相机距离、旋转矩阵、欧拉角、
重投影 RMSE，以及带检测框/立方体线框/坐标轴的标注图（默认写入 `out/`）。

## 样张实测结果

内参为默认估算（35mm 等效焦距 26mm → fx≈1281），重投影残差 1.6–3.6 px：

| 样张 | 使用标记（物理面） | 方块中心 t (mm) | 距离 (mm) | RMSE (px) |
|---|---|---|---|---|
| cube_top_behind.jpg | id1 behind + id4 top | (-3.2, -10.1, 178.0) | 178.3 | 1.57 |
| cube_top_front.jpg | id0 front + id4 top | (-9.6, -30.7, 177.0) | 179.9 | 2.30 |
| cube_top_left.jpg | id2 left + id4 top | (-3.6, -23.4, 172.2) | 173.8 | 3.35 |
| cube_top_right.jpg | id5 right + id4 top | (4.0, -10.2, 167.5) | 167.9 | 3.63 |

标注图见 `out/*_pose.jpg`，立方体线框与实物边缘贴合。

## 精度说明

- 照片无 EXIF，未做相机标定；默认内参按 26mm 等效焦距估算，深度方向约有
  数量级百分之几的系统误差。
- 用这组方块样张自拟合焦距得到 **fx ≈ 1228 px**（约 25mm 等效，水平 FOV≈55°），
  可用于该组照片：`--fx 1228 --fy 1228 --cx 639 --cy 852`。
- 正式使用前建议先做棋盘格相机标定，把真实内参 + 畸变系数传进来。
- 单目标定前的残差约 2–3 px，主要来自内参近似、镜头畸变和贴纸角度误差。

## 实验记录

- **2026-12-04**：整理样张，确认码型为 AprilTag 36h11、单码 40mm、方块棱长 60mm。
- **2026-12-04**：识别出文件名是按拍摄视角命名，并非物理面；用四张样张的联合
  重投影误差反解出真实贴法（见上文映射表），联合残差约 2.7px。
- **2026-12-04**：实现 `cube_pose.py`（多标记联合 PnP + 可视化），四张样张位姿
  全部解出，标注图存于 `out/`，结果存于 `out/results.json`。
- **2026-12-04**：接入 Plugcam 手机摄像头实时模式（index 1 / dshow / rotate 90），
  实测 30fps、检测率 100%。
- **2026-12-04**：接入 phyphox 手机姿态接口（`phone_imu.py`、`--imu-url`、
  `--log`），实时叠加姿态并支持 CSV 记录。
- **2026-12-04**：明确双手机结构（相机手机固定、第二台手机固连方块）；
  实现视觉+IMU 标定与单标记姿态稳定（`imu_fusion.py`、`--calib-imu`、
  `--imu-calib`）。合成测试：A/B 标定误差约 0.07°，单标记姿态零跳变、
  平移误差 ~1mm。
- **2026-12-04**：现场完成 IMU 标定（静止样本 60 对，残差 p50≈1.1°）；
  端到端验证单标记帧 506 帧 IMU 稳定，帧间姿态变化 p50=0.00°、p90=0.47°。
- **待办**：需要更快转动下也平滑的话，提高 phyphox 频率/加原始陀螺仪；
  用棋盘格标定相机内参/畸变；按需补充底面标记或更新贴纸参数。

## 备注

- 实时模式下终端打印位姿，窗口显示叠加结果；按 `q` 退出。
- 方块只看到 1 个面时也能估位姿，但绕面法向的绝对旋转由该面标记的贴法定义，
  和上面的映射保持一致即可。
