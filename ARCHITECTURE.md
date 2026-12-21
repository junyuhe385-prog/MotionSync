# MotionSync R155 技术架构说明（ARCHITECTURE）

本文档记录 MotionSync R155 **公开 CPU 版**与**可选本地 GPU 完整研究版**的模块结构、数据流、缓存校验及实测指标，供开发者审计和二次开发参考。

---

## 一、公开 CPU 版模块地图（`motionsync_r155/`）

| 文件 | 职责与核心符号 |
|---|---|
| `__init__.py` | 插件入口（`bl_info` 目标 Blender 5.3.1）、`MS155Settings`（含三档 `model_variant` 枚举）、`MS155Run`（安装/校验/提取子进程调度）、`MS155Import`、`MS155Demo`、`MS155Jump`、`MS155Restore`、`MS155Panel`、时间轴 GPU 绘制回调 `overlay()`，以及可选 `draw95` 外接研究引擎 UI |
| `runtime.py` | Windows x64 Python 3.13 隔离安装与运行器：`MODELS`（Lite/Full/Heavy URL、大小与 SHA-256）、`wheels_ok()`（快速切换复用 18 个依赖轮子）、`verify()`（SHA-256 + 路径隔离 + 模型实载测试）、`install()`（`curl.exe` 并行下载 + 离线 `pip --target` + `active` 原子切换） |
| `worker.py` | CPU 视频提取流水线：`run(d, video, out, n, variant)`（VIDEO 主路 + 双重竖条重叠低阈值补检）、`assign()`（全排列最小代价匹配 + 拥挤标记）、`solve()`（间隙线性/保持插值、2D 像素尺度根位移估算、平行输运防扭转、头部孤立反转抑制 + 两帧尖峰 SVD 修复，输出 `person{i}.npz` 并记录 `model_variant`） |
| `core.py` | 与 Full 版**逐字节一致**的 Blender 5.3.1 写入核心：支持 IR（19→22 骨）与 GVHMR World（22 骨）两种输入，支持独立 22 骨骨架或兼容 19 骨 ARP 骨架；基于 Slotted Actions + `foreach_set` 批量写入，包含异常事务回滚与 `restore()` |
| `alerts.py` | 与 Full 版**逐字节一致**的复查区间分析：`review(rots, track, fps)` 检测单帧 `> 100°` 旋转突变与边界框跳变/尺度突变（疑似切镜或换人） |
| `demo.py` | 完全离线的 144 帧 @ 24 fps 原创程序化挥手示例（解析两骨腿部 IK + 2 个合成复查标记 `[28,39]`、`[100,111]`） |
| `wheels.json` | 18 个锁定 PyPI Wheel 的名称、精确版本、HTTPS 地址与 SHA-256 摘要 |
| `LICENSE_NOTICE.txt` | 个人非商业评估声明与零权重分发说明 |

### 1.1 三档模型切换复用机制

```text
<Blender 用户配置目录>/MotionSync155/
├── active                         # 原子指针，内容如 env-xxxxxx
├── downloads/                     # 下载缓存（SHA-256 校验后落盘）
│   ├── *.whl                      # 18 个锁定依赖轮子
│   ├── pose_landmarker_lite.task  # 按需下载 (5.78 MB)
│   ├── pose_landmarker_full.task  # 按需下载 (9.40 MB)
│   └── pose_landmarker_heavy.task # 按需下载 (30.66 MB)
└── env-xxxxxx/
    ├── lib/                       # 独立 site-packages（切换模型不重装）
    ├── pose_lite.task             # 可并存
    ├── pose_full.task             # 可并存（兼容旧 pose.task）
    └── pose_heavy.task            # 可并存
```

---

## 二、本地 GPU 完整研究版模块地图（`R155 Full engine/`）

> 该引擎不在本仓库中打包分发，以下结构仅说明「高级 / 外接 R150 研究引擎」接口对接的真实技术管线。

### 2.1 内容寻址阶段缓存（`cache100.py` + `integrity/provenance.py`）
- 每个计算阶段通过输入哈希、参数哈希和代码摘要计算缓存键，存储在 `engine/app/.cache100/<stage>/<hash>`。
- 使用 `msvcrt` 文件锁防止并发写冲突，先写临时目录再原子提交，并在导出时写入 `ready` SHA-256 清单供 Blender 导入时二次核验。

### 2.2 端到端阶段与关键算法

1. **阶段 1 · 检测与全身 2D 姿态（`detect95`）**
   - `app/device115.py`：优先通过 ONNX Runtime DirectML 运行 `YOLOX-s`（640×640, NMS 0.48）与 `RTMW-x`（384×288, SimCC 576×768, 133 点）；若有效帧 `< 22%` 或躯干帧 `< 10%` 自动回退 CPU 复测。
   - `body/tracker.py`：结合 OpenVINO `person-reidentification-retail-0286`（全身 `0.62` + 上身 `0.38` 双嵌入）与 4 段 CIE-Lab 中位色距离，维护 5 状态机（`LOCKED` / `CROWD_LOCKED` / `AMBIGUOUS` / `LOST` / `REACQUIRED`）；人群重叠 (`crowd_iou > 0.08`) 期间严禁更新参考图库。
   - `body/shots.py` + `body/relink.py` + `body/dual.py`：48×27 帧差检测硬切与叠化；短遮挡几何重连与前/后向双滤波 Viterbi 晶格推断。

2. **阶段 2 · 多人身份锁定与实例分割归属**
   - 2 人（`app/sequence135.py`）与 3–4 人（`app/group140.py`）：全镜头 2 状态 / $N!$-状态 Viterbi 置换解码。
   - `app/mask96.py` + `ownership.py`：PyTorch CUDA `maskrcnn_resnet50_fpn` 生成 4-bit `256×144` 实例掩码（`instances.zip`）与 216 维 Hellinger RGB 直方图；前后向独立投票分离跨人肢体，必要时用 `img * (0.24 + 0.76 * mask)` 隔离重推 RTMW。
   - `app/repair150.py`（可选）：针对孤立低置信度关节在 `0.81` / `1.06` 双裁切尺度下复检。

3. **阶段 3 · 遮挡补全、六源头姿观测、相机解耦与 3D 世界抬升**
   - `anchors/bridge95.py`：腐蚀孤立单帧飞点，`<= 1.20s` 躯干缺口用单调三次 Hermite 插值，肢体缺口用父关节相对极坐标保骨长插值。
   - 6 个独立头姿/面部观测模块：`landmark/face.py`（MediaPipe Face）、`landmark/pose120.py`（OpenVINO ADAS）、`app/geometry135.py`（RTMW 11 点 EPnP）、`app/head140.py`（YuNet + SQPnP）、`app/observe150.py`（6DRepNet 6D + 肘腕 PyrLK 光流）、`landmark/head130.py`（6DRepNet360 + 头部光流）。
   - `world/camera_decouple.py`：遮罩人物后运行 Shi-Tomasi + 前后向 PyrLK（低纹理场景回退 CLAHE / Farneback）+ RANSAC 局部仿射，转化为 Rodrigues 相机角速度与累计位移 `cam_cum_px`。
   - `solve/world.py` + `motion/net.py` + `lift/fk.py`：加载 `HMR2.0b ViT-Huge`（FP16）+ `GVHMR NetworkEncoderRoPE`（FP32），480 帧滑窗 + 90 帧上下文 + 60 帧线性淡入淡出，SVD 正交投影至 $SO(3)$；纯 NumPy 22 关节标准 FK 展开重力朝上世界坐标并做静态关节漂移抵消，**运行时无需加载 SMPL `.pkl` 网格**。

4. **阶段 4 · Blender 5.3.1 生产级烘焙（`app/bake110.py`）**
   - `skeleton/retarget_fullbody.py`：对齐世界坐标系，写入动画相机 `MS50_Camera` 与 `MS50_CameraLens`（`shift_x/y`），将 22 关节映射至 19 根 ARP 骨并自动驱动 30 根手指骨（`apply_rtmw_hand_curl`）。
   - `solve/next/solver.py`：29 自由度无拉伸耦合 Levenberg-Marquardt 求解 + 精确 $O(T)$ 五对角 $LDL^T$ 样条平滑（`banded_smooth`）+ 闭环腕部加速度保护 + 快速动作单调相位对齐。
   - `operators/adaptive_filter.py`：测地 Hampel 四元数尖峰滤除 + 零相位爆发衰减双边滤波 + 极值保留 RDP 抽帧。
   - `sole65.py` → `feet90.py` → `plant75.py` + `load85.py`：基于 Blender Depsgraph 实际形变脚部网格采样（脚跟/前掌/脚尖 3 区域），结合逻辑回归接触后验与 **5 状态半马尔可夫 Viterbi (`AIR/HEEL/FLAT/TOE/GLIDE`)** 求解带单边地面屏障（`>= 0.0001 m`）的接地与防滑。
   - `refine150.py`：集成 R155 `spike155`（相对颈部局部旋转 `R_neck^T R_head` 孤立跳变剔除）。
   - `anchors/pin95.py` + `app/local130.py`：手调肘腕 2D 钉选与局部区间 3 帧斜坡融合，区间外与搭档骨架比特级一致。
   - **保存重开自检**：每次烘焙后自动重新打开 `actor.blend`，全帧采样 19 根骨头断言 `pos_err < 1e-5`、`rot_err < 1e-3`、`drivers == 208`。

5. **阶段 5 · 多人场景合成**
   - 双人（`Duel.blend`）：`app/pair.py` 对齐相机 + `joint98.py`（24 骨双向阻尼 IK）+ `mesh140.py`（真实形变网格 `BVHTree` 三角形交叠分离）+ `mesh135.py`（全序列穿插审计并写入时间轴标记）。
   - 3–4 人（`Group.blend`）：`app/group_scene150.py` 统一所有角色至主相机（`max_root_uv < 0.001`）并按射线正则化相对景深。

---

## 三、已验证实测数据摘录（Blender 5.3.1）

| 测试项 | 样本 | 实测结果 |
|---|---|---|
| 公开版 ZIP 体积（零权重） | `MotionSync_R155.zip` | ~24 KB（仅 `.py` / `.json` / `.txt`） |
| 公开版离线冒烟测试 | 144 帧 `demo` 骨架 | `MODEL SELECTOR PASS` + `SMOKE PASS` |
| 公开版三档模型切换 | `Lite` → `Full` → `Heavy` | 复用同一 `env-*` 目录，逐项 SHA-256 校验通过 |
| 完整版单人烘焙与重开校验 | `6005326`（187 帧，25 fps） | 烘焙耗时 `45.17 s` · `pos_err = 0.00e+00` · `rot_err = 0.00e+00` · `drivers = 208` |
| 完整版 3 人相机统一 | `walk.avi`（36 帧） | `max_root_uv = 1.33e-7` |
| 完整版双人网格防穿插 | `duel.mp4`（41 帧） | 峰值 `BVHTree` 交叠三角形 `744 → 674` |
| R155 `spike155` 触发统计 | `6005326`（187 帧） | `0` 次触发（未出现需修复的孤立头部反转） |

> 注：以上数据均来自本机隔离测试日志，未对客户原件或已安装生产插件进行修改。
