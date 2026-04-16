# PyBullet 差速小车赛道模拟

这个目录包含一套基于 PyBullet 的差速小车仿真，支持：
- 手动给定 `cmd_vel`（固定线速度/角速度）
- 基于 `HSV + IPM + PD` 的自动循迹
- 地图绘制与导出（`drawing_tool.py`）

主要入口：
- `run_pybullet_env.py`：运行仿真（GUI/无头、自动循迹、可视化）
- `drawing_tool.py`：绘制并导出赛道图

## 1. 环境准备

建议 Python 3.10+。

安装依赖：

```bash
pip install numpy pybullet opencv-python pillow PySide6
```

说明：
- `opencv-python`：IPM 预览和自动循迹需要
- `PySide6`：地图绘图工具需要

## 2. 地图文件与颜色约定

当前仿真默认从 `resource/ground/map.png` 读地图（在 `sim/race_env.py` 的 `SimConfig.map_path` 中定义）。

地图颜色建议：
- 红色 `#ff0000`：起点区域（自动检测初始位姿）
- 黄色 `#ffff00`：左边界线
- 蓝色 `#0000ff`：右边界线
- 绿色 `#00ff00`：终点区域（RL 模块会用到）

如果没有 `resource/ground/map.png`，运行会报错。可选方案：
- 按上述路径放置地图
- 或在代码中修改 `SimConfig.map_path`

## 3. 快速开始

在当前目录执行：

```bash
cd 模拟
python run_pybullet_env.py
```

默认行为：
- GUI 开启
- 自动循迹开启
- 运行 20 秒
- 使用 `tiny` 渲染器

退出：
- 在图像窗口按 `q`
- 或等待 `--seconds` 到时

## 4. 常用启动命令

1. 默认自动循迹（推荐）
```bash
python run_pybullet_env.py
```

2. 无头运行（不弹 GUI）
```bash
python run_pybullet_env.py --headless --no-views
```

3. 手动固定速度（关闭自动 PD）
```bash
python run_pybullet_env.py --disable-auto-pd --linear 0.8 --angular 0.0
```

4. 调高速度上限
```bash
python run_pybullet_env.py --auto-max-speed 2.5 --auto-min-speed 0.3
```

## 5. 参数说明（`run_pybullet_env.py`）

### 5.1 运行与显示
- `--gui` / `--headless`：是否开启 PyBullet GUI（默认 `--gui`）
- `--seconds`：总仿真时长，默认 `20.0`
- `--no-views`：关闭 OpenCV 预览窗口
- `--renderer {tiny,opengl}`：相机渲染器，默认 `tiny`

### 5.2 相机视角
- `--debug-camera {manual,free,topdown}`：主窗口初始化视角
- `--camera-target {car,map}`：主窗口相机中心跟随目标
- `--no-camera-follow`：当 target=car 时禁用持续跟随

### 5.3 图像与 IPM
- `--view-width` / `--view-height`：原始前视图尺寸（默认 `640x360`）
- `--ipm-width` / `--ipm-height`：IPM 图尺寸（默认 `640x360`）
- `--disable-ipm`：关闭 IPM 预览和相关控制

### 5.4 控制模式
- `--disable-auto-pd`：关闭自动循迹，改为固定 `cmd_vel`
- `--linear` / `--angular`：固定速度命令（仅手动模式生效）

### 5.5 自动循迹速度参数
- `--auto-max-speed`：自动模式最大速度，默认 `2.0 m/s`
- `--auto-min-speed`：自动模式最小速度，默认 `0.25 m/s`
- `--auto-speed`：`--auto-max-speed` 的兼容别名

### 5.6 PD 与转向参数
- `--pd-kp`：比例增益，默认 `1.9`
- `--pd-kd`：微分增益，默认 `0.30`
- `--pd-max-wz`：角速度上限，默认 `3.2 rad/s`
- `--lookahead-steer-gain`：前瞻转向增益，默认 `1.10`

### 5.7 速度平滑/减速策略
- `--turn-slowdown-gain`：转弯降速强度（0~1），默认 `0.65`
- `--turn-slowdown-wz-ref`：角速度参考，默认 `1.2`
- `--lookahead-slowdown-gain`：前瞻误差降速强度，默认 `0.55`
- `--lookahead-ref`：前瞻误差参考，默认 `0.30`
- `--speed-smooth-alpha`：速度平滑系数（0~1），默认 `0.35`
- `--max-accel`：加速限制，默认 `3.5 m/s^2`
- `--max-decel`：减速限制，默认 `6.0 m/s^2`

### 5.8 地图尺度
- `--target-long-edge-m`：若未显式给比例，令地图长边对应的世界长度（默认 `12.0 m`）
- `--pixels-per-meter`：手动指定比例（优先级高于自动换算）

## 6. 调参建议（按现象排查）

1. 车左右摆动明显（抖动）
- 先降 `--pd-kp`（如 `1.9 -> 1.4`）
- 再增 `--pd-kd`（如 `0.30 -> 0.45`）
- 降 `--lookahead-steer-gain`

2. 过弯冲出赛道
- 降 `--auto-max-speed`
- 增 `--turn-slowdown-gain`
- 适当降 `--turn-slowdown-wz-ref`（更早触发降速）

3. 弯道太慢、直道不敢跑
- 适当升 `--auto-max-speed`
- 降 `--turn-slowdown-gain`
- 降 `--lookahead-slowdown-gain`

4. 速度变化突兀
- 降 `--speed-smooth-alpha`（更平滑）
- 降 `--max-accel` / `--max-decel`（限制更强）

## 7. 地图绘制工具（`drawing_tool.py`）

启动：

```bash
python drawing_tool.py
```

功能：
- 自定义画布尺寸、背景色或背景图
- 画笔颜色/粗细调节
- 导出 PNG
- 可选同时导出 JSON（保存笔画轨迹）

建议流程：
1. 用黄色/蓝色绘边界，用红色标起点，用绿色标终点  
2. 导出为 PNG（以及 JSON，可用于 RL 相关模块）  
3. 将 PNG 放到仿真读取路径，启动 `run_pybullet_env.py`

## 8. 备注

- 预览窗口下可通过 `IPM Controls` 的滑条动态调整透视梯形（Top/Bottom/Height）。
- 控制台会周期打印位姿、速度与当前控制命令，便于调参观察。
