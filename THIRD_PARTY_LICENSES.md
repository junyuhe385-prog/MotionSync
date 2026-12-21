# 第三方组件与许可合规说明（THIRD_PARTY_LICENSES）

MotionSync R155 当前以**个人非商业评估预览版**形式发布。本仓库与发布包 `MotionSync_R155.zip` **不包含任何第三方模型权重、依赖二进制文件、测试视频或绑定角色资产**，也不授予任何第三方资产的再分发许可。

请在下载依赖、模型或运行本地研究引擎前，自行阅读并确认各方条款。如无法确认适用范围，请仅使用完全离线的「原创骨架演示」功能。

---

## 一、GitHub 公开 CPU 版按需下载项

| 组件 | 版本 / 变体 | 获取来源 | 主要许可 | 说明 |
|---|---|---|---|---|
| **MediaPipe Pose Landmarker** (`lite` / `full` / `heavy`) | `float16/1` | Google AI Edge (`storage.googleapis.com`) | **Apache-2.0** | 模型卡：[ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker) |
| **MediaPipe Python** | `0.10.32` | PyPI (`wheels.json`) | **Apache-2.0** | 安装后可在 `env-*/lib/*.dist-info` 查看完整 LICENSE |
| **NumPy / OpenCV / Pillow / Matplotlib 等 17 个依赖** | 见 `wheels.json` | PyPI (`wheels.json`) | BSD / Apache-2.0 / MIT / HPND 等 | 安装后可在各自 `dist-info/` 目录核对 |

---

## 二、可选本地 GPU 完整研究引擎（本仓库不含任何文件或下载器）

以下组件仅在用户**自行合法获取并配置独立本地引擎**时适用：

| 组件 | 许可 / 条款 | 商用与限制说明 |
|---|---|---|
| **YOLOX-s** (`yolox.onnx`) | Apache-2.0 | 允许修改与使用，须保留版权声明 |
| **RTMW-x / rtmlib** (`model.onnx`) | Apache-2.0 | 同上（注意另行核查训练数据集条款） |
| **OpenVINO ReID** (`person-reidentification-retail-0286`) | Apache-2.0 | Intel Open Model Zoo |
| **OpenVINO Head Pose** (`head-pose-estimation-adas-0001`) | Apache-2.0 | Intel Open Model Zoo |
| **MediaPipe Face Landmarker** (`face.task`) | Apache-2.0 | Google AI Edge |
| **TorchVision Mask R-CNN** (`masks.pth`) | BSD-3-Clause | 另需注意 COCO 预训练数据条款 |
| **OpenCV Zoo YuNet** (`yunet.onnx`) | **MIT** | Copyright 2020 Shiqi Yu |
| **GVHMR** (`gv.ckpt` + `relative_transformer.py`) | **PRL v1.0** | [zju3dv/GVHMR LICENSE](https://github.com/zju3dv/GVHMR/blob/main/LICENSE)：个人/学术/非商业免费；**组织及商业使用（含通用动捕与娱乐动画）须申请授权** |
| **HMR2.0b / 4DHumans** (`vision16.ckpt`) | 研究 / 非商业条款 | 须遵循上游条款，仅限本地评估 |
| **SMPL / SMPL-X** | [smpl.is.tue.mpg.de](https://smpl.is.tue.mpg.de/) | 本项目运行时通过纯 NumPy 22 关节标准 FK 绕开 SMPL `.pkl` 网格；如涉及上游代码/参数或衍生使用，须自行核对登记要求 |
| **6DRepNet360 / 6DRepNet** | 研究评估条款 | 另须核对 300W-LP / CMU Panoptic 等训练数据条款；`head146.onnx` 仅限本地个人评估 |
| **角色绑定模板** (`MotionSync_R15.blend`) | 第三方模板条款 | **禁止随开源仓库或 Release 再分发** |

---

## 三、演示视频与公开素材说明

- 公开宣传/对照视频**不包含** `LAFAN1`（`CC BY-NC-ND`）等限制改编或分发的动捕数据片段。
- 实机测试使用本地视频及公开研究基准切片（如 PETS09 等），并保留原片对照与 AI 配音说明。
