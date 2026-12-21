# MotionSync R155 · Blender 视频动捕插件

![Blender 5.3.1](https://img.shields.io/badge/Blender-5.3.1-orange)
![Platform Windows x64](https://img.shields.io/badge/Platform-Windows%20x64-blue)
![Models Lite / Full / Heavy](https://img.shields.io/badge/MediaPipe-Lite%20%7C%20Full%20%7C%20Heavy-brightgreen)
![Weights Zero Bundled](https://img.shields.io/badge/Repo%20Weights-None%20(Download%20on%20Demand)-lightgrey)
![License Notice](https://img.shields.io/badge/Usage-Personal%20Non--Commercial%20Evaluation-yellow)

![MotionSync R155 Preview](docs/cover.jpg)

> **完整原理拆解与三视窗实机演示视频（`MotionSync_R155_Showcase_ZH.mp4`）** 及可直接安装的 **`MotionSync_R155.zip`** 均位于本仓库 [Releases · v0.155.0](https://github.com/junyuhe385-prog/MotionSync/releases/tag/v0.155.0)。

从本地普通单目视频提取单人或多人动作，导入 Blender 5.3.1 独立 22 骨骨架（或外接完整 GPU 引擎时直接驱动 Auto-Rig Pro 角色并反求摄像机）。

本仓库遵循**零权重打包策略**：插件安装包 `MotionSync_R155.zip` 仅约 **24 KB**，不包含任何神经网络权重、视频素材或第三方依赖代码；首次使用时由用户在面板内**自主选择模型版本**，按 SHA-256 校验后下载至独立用户目录，绝不污染 Blender 内置 Python 环境。

---

## 快速导航

- [一、双引擎架构对照（GitHub 公开版 vs 本地 GPU 完整版）](#一双引擎架构对照github-公开版-vs-本地-gpu-完整版)
- [二、三档动作提取模型自由选配（Lite / Full / Heavy）](#二三档动作提取模型自由选配lite--full--heavy)
- [三、核心技术原理拆解](#三核心技术原理拆解)
- [四、完整技术栈、模型权重与许可清单](#四完整技术栈模型权重与许可清单)
- [五、快速安装与上手指南](#五快速安装与上手指南)
- [六、目录隔离、隐私与复现测试](#六目录隔离隐私与复现测试)
- [七、诚实的能力边界与后续计划（R156–R160）](#七诚实的能力边界与后续计划r156r160)
- [English Summary](#english-summary)

---

## 一、双引擎架构对照（GitHub 公开版 vs 本地 GPU 完整版）

MotionSync R155 目前采用「公开轻量 CPU 版 + 可选本地 GPU 研究引擎」双轨设计，两者共享同一套 Blender 5.3.1 Slotted Action 导入/回滚核心（`core.py`）、异常区间提示（`alerts.py`）和离线演示骨架（`demo.py`）：

| 对比维度 | GitHub 公开版（`motionsync_r155`，本仓库已包含） | 本地 GPU 完整研究版（`R155 Full`，需另行配置本地引擎） |
|---|---|---|
| **打包形态** | 约 24 KB 插件 ZIP，纯代码 + `wheels.json` | 独立本地 `engine/`（约 6.7 GiB 备份体积），仓库仅保留受信任目录接口 |
| **硬件要求** | 纯 **CPU** 即可运行（无需独立显卡） | **NVIDIA GPU + CUDA 12.4**（GVHMR 3D 推理强制 CUDA） |
| **默认姿态模型** | MediaPipe Pose Landmarker **Lite / Full / Heavy** 三档任选 | `YOLOX-s` + `RTMW-x (133点)` + `HMR2.0 ViT-Huge` + `GVHMR` |
| **依赖安装** | 一键并行下载 18 个锁定 PyPI Wheel + 所选 `.task` 权重（SHA-256 校验） | 两套独立 `uv` CPython 3.12 环境（`vision/env`、`motion/env`） |
| **多人追踪与防串人** | 1–4 人全排列轨迹匹配 + 躯干中位色 + 左右重叠裁切补检 | OpenVINO ReID 双裁切特征 + CIE-Lab 色彩 + Mask R-CNN 实例分割 + 双向投票 + $N!$-状态 Viterbi 全局解码 |
| **单目摄像机反求** | 无（根位移按 2D 像素比例与躯干尺度估算） | 背景光流 KLT / Farneback + RANSAC 解耦，输出独立 `MS50_Camera` + `shift_x/y` |
| **3D 接地与防穿插** | 脚底 3% 分位接地 | 实际形变网格 3 区域采样 + 5 状态半马尔可夫 Viterbi 接地 + 双人 `BVHTree` 网格防穿插 |
| **手指与头姿** | 鼻/耳/胸几何估算 + 两帧旋转尖峰 SVD 局部抑制 | `RTMW-133` 自动驱动 30 根 ARP 手指骨 + 六源头部融合 + `spike155` |
| **目标骨架** | 独立 22 骨骨架 / 兼容 19 骨骨架 | Auto-Rig Pro（保留 208 驱动）+ `VM_Basemesh_Female` / 独立 22 骨 |
| **局部精修与恢复** | 时间轴红橙异常提示条、一键跳转、时间设置恢复 | 区间重新提取（`local130` 区间外比特级保护）、手动框选/图库/关节钉选 |
| **适用许可** | 代码个人评估；MediaPipe 权重遵循 Apache-2.0 | 含 GVHMR PRL v1.0 / HMR2.0 等研究条款，**限个人非商业评估** |

> 说明：本仓库**不包含**也不提供 `R155 Full` 的权重、代码下载器或 SMPL 文件。面板中的「高级 / 外接 R150 研究引擎」仅面向已在本地合规配置引擎的用户开放。

---

## 二、三档动作提取模型自由选配（Lite / Full / Heavy）

从 R155 公开版起，用户在 Blender 侧边栏 `N -> MotionSync R155` 中可以直接下拉选择官方 **MediaPipe Pose Landmarker float16** 的三个版本，**切换版本时会自动复用已安装的 18 个 Python 依赖轮子，只补下对应 `.task` 权重文件**（不再重复解包整个环境）：

| 选项 | 权重文件 | 官方大小 | 官方 SHA-256（已实测校验） | 推荐场景 |
|---|---|---:|---|---|
| **Lite（轻量版）** | `pose_landmarker_lite.task` | 5.78 MB (`5,777,746` B) | `59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a` | 低配笔记本 / CPU 快速预览动作节奏 |
| **Full（标准版 · 默认）** | `pose_landmarker_full.task` | 9.40 MB (`9,398,198` B) | `5134a3aad27a58b93da0088d431f366da362b44e3ccfbe3462b3827a839011b1` | 日常使用，精度与速度均衡 |
| **Heavy（高精度版）** | `pose_landmarker_heavy.task` | 30.66 MB (`30,664,242` B) | `64437af838a65d18e5ba7a0d39b465540069bc8aae8308de3e318aad31fcbc7b` | 复杂动作、幅度较大或轻度遮挡视频 |

- 官方下载地址格式：`https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_<variant>/float16/1/pose_landmarker_<variant>.task`
- 模型说明与模型卡：[Google AI Edge · MediaPipe Pose Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker)
- 首次下载总量约 `86 MB 依赖 + 所选模型权重`（建议预留至少 `1 GB` 磁盘空间），安装器通过 Windows `System32\curl.exe --proto =https` 拉取并逐文件校验 SHA-256。
- 提取结果 `person{1..4}.npz` 内会记录 `model_variant` 字段，方便回溯对比不同版本的效果。

---

## 三、核心技术原理拆解

```mermaid
flowchart TD
    V["本地输入视频 (恒定帧率)"] --> SW{"选择推理路线"}

    subgraph CPU["路线 A · GitHub 公开 CPU 版 (motionsync_r155)"]
        A1["MediaPipe Pose Landmarker (Lite / Full / Heavy)"] --> A2["重叠横向裁切补检 + 全排列轨迹匹配"]
        A2 --> A3["间隙 Hermite/保持补全 + 2D 像素比例根位移估算"]
        A3 --> A4["平行输运防扭转 + 头部孤立反向与两帧尖峰 SVD 抑制"]
        A4 --> A5["person{1..4}.npz + alerts.py 异常区间"]
    end

    subgraph GPU["路线 B · 本地 GPU 完整研究版 (R155 Full)"]
        B1["YOLOX-s 目标检测 + RTMW-x (133 全身关键点)"] --> B2["OpenVINO ReID 双裁切 + Mask R-CNN 实例分割"]
        B2 --> B3["双向身份投票 + N! 状态 Viterbi 全局解锁"]
        B3 --> B4["单目背景光流 KLT/Farneback + RANSAC 相机解耦"]
        B3 --> B5["HMR2.0 ViT-Huge + GVHMR (480 帧滑窗, 无 SMPL pkl)"]
        B4 --> B5
        B5 --> B6["29 自由度无拉伸耦合 LM-IK + 五对角 LDL^T 样条平滑"]
        B6 --> B7["形变脚部网格 5 状态 Viterbi 接地 + 30 骨手指卷曲"]
        B7 --> B8["六源头姿融合 + R155 spike155 相对颈部防反转"]
        B8 --> B9["双人 joint98/BVHTree 防穿插 + local130 比特级保护"]
    end

    SW --> CPU
    SW --> GPU
    A5 --> BL["Blender 5.3.1 Slotted Action 导入 · 驱动保护 · 时间轴 GPU 红橙提示条"]
    B9 --> BL
```

### 路线 A · GitHub 公开 CPU 版核心算法（`worker.py` + `core.py`）
1. **双模式检测与重叠裁切补检**：主路使用 MediaPipe `RunningMode.VIDEO`；当 `num_poses > 1` 且检出人数不足时，在 `[0, 0.65W]` 与 `[0.35W, W]` 两条重叠竖条上用低阈值 `IMAGE` 模式补检，映射回全图后剔除贴边裁切并按躯干间距去重。
2. **全排列轨迹分配 (`assign`)**：基于速度外推 hip 位置、躯干中位 BGR 颜色差与尺度对数比计算代价，枚举 `permutations(range(n), len(det))` 求全局最小代价匹配；当次优间隔 `< 0.15` 或人距过近时自动标记 `Overlap` 复核区间。
3. **平行输运与头部尖峰 SVD 抑制 (`solve`)**：沿四肢骨骼递推正交参考轴（Parallel Transport）防止手臂/腿部经过竖直方向时发生万向节突变；针对头部单独做孤立反向抑制及两帧旋转尖峰 `SVD(R_{t-1} + R_{t+1})` 修复，**有意排除手腕**以保留快速出拳动作。
4. **Blender 5.3.1 事务级写入 (`core.py`)**：使用 Blender 5.x Slotted Action API（`act.slots.new`、`foreach_set` 批量写入），异常时自动回滚并支持恢复前一动作与时间设置。

### 路线 B · 本地 GPU 完整研究版核心算法（`R155 Full engine/`）
1. **检测、全身关键点与多源硬件调度**：`YOLOX-s`（640×640）+ `RTMW-x`（133 COCO-WholeBody 关键点：17 躯干 + 6 足部 + 68 面部 + 42 手部），默认走 DirectML GPU，若检出率偏低自动回退 CPU 校验对比。
2. **身份锁定、实例分割与双向归属**：结合 OpenVINO `person-reidentification-retail-0286`（全身 `0.62` + 上身内框 `0.38` 双特征）、4 段 CIE-Lab 色彩与切镜检测；人群重叠 (`crowd_iou > 0.08`) 时**严格冻结图库**防止特征污染。配合 PyTorch `Mask R-CNN` 生成 4-bit 实例掩码，前/后向独立投票剔除跨人肢体；2 人和 3–4 人分别做全排列 2 状态与 $N!$-状态 Viterbi 解码。
3. **单目摄像机运动解耦 (`camera_decouple.py`)**：遮罩人物区域后，用 Shi-Tomasi 角点 + 前后向 PyrLK 光流（低纹理场景回退 CLAHE / 稠密 Farneback）+ RANSAC 局部仿射估计背景帧间运动，经高斯平滑与 Rodrigues 变换生成独立可导出的动画 `MS50_Camera` 与镜头偏移 `shift_x / shift_y`。
4. **GVHMR 3D 世界姿态抬升（运行时无 SMPL `.pkl` 依赖）**：`HMR2.0b ViT-Huge`（FP16）提取图像特征并在遮挡帧做特征插值，输入 `GVHMR NetworkEncoderRoPE`（CUDA FP32），按 **480 帧步长 + 90 帧上下文 + 60 帧线性淡入淡出** 处理长视频；经 SVD 正交投影至 $SO(3)$、纯 NumPy 重力朝上世界展开与静态关节漂移消除，直接输出 22 关节标准 FK 骨架。
5. **29 自由度耦合 IK 与爆发力保留滤波 (`solve/next/solver.py` + `adaptive_filter.py`)**：参数化骨盆、脊柱、双锁骨、双上臂/肘铰链与双大腿/膝铰链（**零骨长拉伸**），结合精确 **$O(T)$ 五对角 $LDL^T$ 样条求解器**、闭环腕部加速度保护、测地 Hampel 跳变滤除与零相位双边爆发衰减滤波，保留快速出拳/踢腿峰值速度。
6. **形变网格脚底接地与 30 骨手指卷曲 (`sole65` / `feet90` / `load85` / `retarget_fullbody`)**：直接读取 Blender Depsgraph 实际形变后的脚部网格顶点（脚跟/前掌/脚尖 3 区域），用逻辑回归接触后验 + **5 状态半马尔可夫 Viterbi (`AIR/HEEL/FLAT/TOE/GLIDE`)** 求解带单边地面屏障的根位移与腿部 IK；同时由 `RTMW-133` 的 42 个手部点自动计算 30 根 Auto-Rig Pro 手指骨卷曲角度。
7. **六源头部融合与 R155 `spike155` 防反向跳变 (`refine150.py`)**：综合 `MediaPipe Face`、`OpenVINO ADAS Head Pose`、`RTMW 11 点 EPnP`、`YuNet SQPnP`、`6DRepNet360`、`6DRepNet 6D` 朝向估计；R155 新增相对颈部局部旋转 `R_neck^T R_head` 的孤立反转检测与 SVD 邻帧重建。
8. **双人网格防穿插、局部精修与重开校验**：`joint98`（24 骨双向阻尼 IK）+ `mesh140`（真实形变网格 `BVHTree` 三角形交叠分离，在双人实测中将峰值交叠三角形从 `744` 降至 `674`）；`local130` 支持局部帧区间重提并以 3 帧斜坡融合，**区间外与搭档骨架保持比特级一致**。每次烘焙完成自动保存并重开 `actor.blend` 校验 208 根驱动与 `0.00e+00` 姿态误差。

更多模块路径与缓存机制说明见 [ARCHITECTURE.md](ARCHITECTURE.md)。

---

## 四、完整技术栈、模型权重与许可清单

### 4.1 GitHub 公开 CPU 版依赖（`wheels.json` 全部 18 项 · Blender 内置 Python 3.13）

| 包名 | 锁定版本 | 主要用途 |
|---|---|---|
| `mediapipe` | `0.10.32` | Pose Landmarker 33 关键点推理引擎 |
| `numpy` | `2.2.6` | 矩阵、四元数与轨迹求解 |
| `opencv-contrib-python` | `4.12.0.88` | 视频解码、图像裁切与颜色特征提取 |
| `pillow` | `13.0.0` | MediaPipe / Matplotlib 图像依赖 |
| `matplotlib` | `3.11.2` | MediaPipe 官方 wheel 声明依赖 |
| `flatbuffers` | `25.12.19` | TFLite/MediaPipe 任务图序列化 |
| `absl-py` | `2.5.1` | MediaPipe 日志与基础工具 |
| `sounddevice` | `0.5.6` | MediaPipe 依赖项（本插件不采集音频） |
| `cffi` / `pycparser` | `2.1.1` / `3.12` | `sounddevice` 底层 C 绑定 |
| `contourpy` / `cycler` / `fonttools` / `kiwisolver` / `pyparsing` / `python-dateutil` / `tzdata` / `packaging` | 见 `wheels.json` | Matplotlib 运行时与版本解析依赖 |

### 4.2 本地 GPU 完整研究版全部模型权重与许可（不在本仓库分发）

| 组件 | 权重文件 | 体积 | 运行后端 | 上游来源 / 许可条款 |
|---|---|---:|---|---|
| 目标检测 | `detector/yolox.onnx` | 34.2 MB | ONNX DML/CPU | Megvii YOLOX-s · **Apache-2.0** |
| 全身 133 点姿态 | `vision/model.onnx` | 218.7 MB | ONNX DML/CPU | OpenMMLab RTMW-x (`rtmlib`) · **Apache-2.0** |
| 行人重识别 | `reid/reid.{xml,bin}` | 2.9 MB | OpenVINO CPU | `person-reidentification-retail-0286` · **Apache-2.0** |
| 实例分割 | `app/masks.pth` | 169.8 MB | PyTorch CUDA | TorchVision `maskrcnn_resnet50_fpn` · **BSD-3-Clause** |
| 3D 运动抬升 | `motion/gv.ckpt` | 155.9 MB | PyTorch CUDA FP32 | ZJU3DV GVHMR · **PRL v1.0（需登记，限制商业通用动捕）** |
| 图像骨干 | `motion/vision16.ckpt` | 1,278.6 MB | PyTorch CUDA FP16 | HMR2.0b ViT-Huge · **研究/非商业条款** |
| 面部网格 | `face/face.task` | 3.6 MB | MediaPipe CPU | MediaPipe Face Landmarker · **Apache-2.0** |
| 头部姿态 (ADAS) | `face/pose.{xml,bin}` | 3.7 MB | OpenVINO CPU | `head-pose-estimation-adas-0001` · **Apache-2.0** |
| 人脸检测 | `face/yunet.onnx` | 0.22 MB | OpenCV CPU | OpenCV Zoo YuNet · **MIT** |
| 360° 头部姿态 | `face/sixdrepnet360_1x3x224x224.onnx` | 89.7 MB | OpenVINO CPU | 6DRepNet360 · **研究评估（需核对训练数据条款）** |
| 6D 头部姿态（实验） | `face/head146.onnx` | 150.1 MB | OpenVINO CPU | 6DRepNet ONNX · **仅限个人评估** |
| 接触先验 / 角色模板 | `stance80.npz` / `MotionSync_R15.blend` | < 8 MB | 项目内部 | 项目自拟先验 / 第三方模板（**不再分发**） |

详细合规说明见 [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)。

---

## 五、快速安装与上手指南

1. 前往 Releases 下载 **`MotionSync_R155.zip`**（若直接克隆源码，请运行 `python build.py` 生成 ZIP）。
2. 打开 **Blender 5.3.1 (Windows x64)** → `编辑` → `首选项` → `插件` → `从磁盘安装`，选中 `MotionSync_R155.zip` 并启用。
3. 在 3D 视图按 `N` 打开 **`MotionSync R155`** 侧边栏。
4. 建议先点击 **`原创骨架演示 / Load sample`**，在完全离线的情况下体验 144 帧 22 骨骨架导入、时间轴红橙提示条跳转与恢复功能。
5. 在 **`动作模型版本`** 下拉框中选择 `Lite` / `Full` / `Heavy`，点击 **`一键安装（依赖 + 模型）`**，阅读条款并勾选确认后等待完成（之后切换其他模型版本只需补下对应 `.task` 文件，秒级复用已装依赖）。
6. 选择一段**本地、恒定帧率、全身完整入镜**的短视频，设置 `最多人数 (1–4)`，点击 **`提取动作`**，完成后点击 **`人物 1 → 新骨架`** 即可导入。
7. 选中骨架后在「动作质量」区域点击异常区间，核对 `Missing` / `Overlap` / `Head turn` 等提示。

---

## 六、目录隔离、隐私与复现测试

- **纯本地推理**：视频帧仅在本机子进程内处理，不会上传至任何服务器。
- **完全隔离**：依赖与模型统一安装在 `<Blender 用户配置目录>/MotionSync155/`（`downloads/` 缓存 + `env-*/lib/` 隔离环境 + `active` 原子切换指针），不修改 Blender 自带 `site-packages`。
- **可复现冒烟测试**（需在空白临时配置目录中执行，不影响日常 Blender 设置）：

```powershell
python build.py
$env:BLENDER_USER_SCRIPTS = "$env:TEMP\ms155_scripts"
$env:BLENDER_USER_CONFIG  = "$env:TEMP\ms155_config"
blender --background --factory-startup --python-exit-code 1 -P smoke.py
```

如需验证真实视频在线 CPU 提取，可在阅读并接受适用条款后追加：

```powershell
blender --background --factory-startup --python-exit-code 1 -P smoke.py -- --variant heavy --accept-personal-evaluation "C:\path\to\clip.mp4"
```

---

## 七、诚实的能力边界与后续计划（R156–R160）

目前 R155 仍处于**个人研发测试阶段**，以下已知限制需要坦诚说明：

- **公开 CPU 版局限**：无绝对世界纵深与摄像机运镜解耦，多人不保证物理接触，长遮挡、切镜、远景、相似衣着及倒地动作仍可能发生错认或脚底漂移；暂未充分验证长视频与变帧率音画同步。
- **完整 GPU 版已知边界**：
  - `spike155` 虽已集成，但在 `6005326` 单人 187 帧基准片上触发 0 次，仍需更多真实高速甩头样本验证。
  - 极端转身时的「主动转脚 vs 异常滑步」区分、骨盆重心物理感、>1 秒长遮挡恢复仍有优化空间。
  - 多段动作追加目前仍使用 **Blender 原生 NLA 编辑器**完成，尚未封装成面板内的一键追加按钮。
  - `tracking use CPU` 兼容开关仅影响检测/追踪/掩码阶段，GVHMR 3D 推理目前仍强制依赖 NVIDIA CUDA。
- **R156–R160 规划**：
  1. 将一键动画追加（自动帧率对齐、根骨与朝向衔接、过渡帧混合）集成到插件面板。
  2. 将摄像机反追踪与独立 `CameraOnly.blend` 导出集成至统一工作流。
  3. 完善完整引擎的一键部署引导与合法合规的模型自动校验机制。
  4. 持续扩充带真值的快动作、多人交叉与长视频回归测试集。

---

## English Summary

**MotionSync R155** is a Windows x64 **Blender 5.3.1** motion-capture add-on preview (personal non-commercial evaluation).  
- **Zero bundled weights**: The add-on ZIP (~24 KB) contains only code, license notices, and `wheels.json`.
- **User-selectable 3-tier MediaPipe CPU models**: Choose directly inside the N-panel between **Lite (5.78 MB)**, **Full (9.40 MB, default)**, and **Heavy (30.66 MB)**. Switching variants automatically reuses the 18 already-installed pinned Python 3.13 wheels (`mediapipe 0.10.32`, `numpy 2.2.6`, `opencv-contrib-python 4.12.0.88`, etc.) and only fetches + SHA-256-verifies the selected `.task` file into an isolated folder under Blender's user config directory.
- **Optional external research backend (`R155 Full`)**: Keeps an opt-in path hook for a separately installed local GPU engine (YOLOX-s, RTMW-x 133 kp, OpenVINO ReID, Mask R-CNN, KLT/Farneback camera decoupling, HMR2.0 + GVHMR without SMPL `.pkl` meshes, 29-DOF $O(T)$ coupled LM-IK, deformed-mesh 5-state foot grounding, 30-bone finger curl, 6-source head fusion + `spike155`, and two-body `BVHTree` mesh-overlap separation). No GVHMR/HMR2/SMPL weights or downloaders are bundled in this repo.
- **See also**: [ARCHITECTURE.md](ARCHITECTURE.md) · [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) · [GITHUB_RELEASE_DRAFT.md](GITHUB_RELEASE_DRAFT.md)
