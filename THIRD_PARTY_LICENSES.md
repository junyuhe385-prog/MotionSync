# 第三方组件、资产与许可合规说明（THIRD_PARTY_LICENSES）

MotionSync 当前以**个人非商业评估与研究学习**口径发布。本仓库包含：
- **Blender 前端插件源码**（`motionsync_full160/`，及保留的轻量 CPU 版 `motionsync_r155/`）
- **随插件分发的角色白模资产**（`motionsync_full160/cd29_assets/nan.blend`、`nv.blend`）
- **开放协议动物与鸟类示例绑定模型**（`assets/animals/`）

**本仓库不包含任何神经网络权重文件、本地 GPU 推理引擎源码、受版权保护的影视视频片段或用户个人资产**。使用或再分发前，请自行核对以下各方许可条款。

---

## 一、本仓库包含的示例资产

| 目录 / 文件 | 来源与许可说明 |
|---|---|
| `motionsync_full160/cd29_assets/nan.blend`、`nv.blend` | `CD29` 男/女控制白模（基于 Genesis 3 形态衍生的本地测试白模，随仓仅作插件功能自测与个人评估用途；**商业再分发前请自行确认上游 Daz / Genesis 授权条款**） |
| `assets/animals/quadruped/khronos_fox.glb` | Khronos `glTF-Sample-Assets` Fox（CC0 / CC-BY 4.0） |
| `assets/animals/quadruped/quaternius_*.glb`（`deer` / `horse` / `husky` / `wolf`） | Quaternius 开放协议动物资产（CC0） |
| `assets/animals/quadruped/mesh2motion_*.blend`、`assets/animals/avian/mesh2motion_bird.blend` | Mesh2Motion 社区开放绑定模型（请按上游项目标注协议遵循） |
| `assets/animals/quadruped/rigify_*.blend`、`assets/animals/avian/rigify_bird.blend` | Blender Rigify 衍生绑定示例模型 |

---

## 二、不含于本仓库的外部推理引擎与模型权重

以下组件仅在用户**自行合法获取并配置独立本地引擎**时按需调用，本仓库不提供任何文件或权重下载链接：

| 组件 | 说明与主要条款 |
|---|---|
| **YOLOX-s / RTMW-x (`rtmlib`) / OpenVINO ReID & Head Pose** | Apache-2.0（须同时核查各预训练数据集条款） |
| **SAM 2.1 (`sam2.1_hiera_tiny.pt`)** | Apache-2.0（Meta） |
| **CoTracker3 (`scaled_online.pth`)** | CC-BY-NC 4.0 / Meta 研究许可（请以 Meta 官方仓库最新条款为准） |
| **GVHMR** | **PRL v1.0**：个人/学术/非商业免费，组织及商业使用须申请授权 |
| **HMR2.0b / 4DHumans** | 研究/非商业条款 |
| **SuperAnimal（Quadruped / Bird）** | DeepLabCut / 上游开放研究许可，权重须由用户本地自备 |
| **MediaPipe Pose / Face Landmarker** | Apache-2.0（Google AI Edge，`motionsync_r155/` 按需下载） |
| **Auto-Rig Pro / 标准参考骨架模板** | 第三方商业模板**不包含**于本仓库，禁止随开源仓库再分发 |

---

## 三、封面与宣传总览图素材来源说明

`docs/cover.jpg` 与 `docs/showcase_grid.jpg` 截取自本地实机演示成片，所涉公开演示视频原始署名：
- 郊狼：Jim Kennedy（Wikimedia Commons, CC BY 2.0）
- 狮子：Bernard DUPONT（Wikimedia Commons, CC BY-SA 2.0）
- 翠鸟：Phonon.b（Wikimedia Commons, CC BY-SA 4.0）
- 直升机：DVIDS 885529（U.S. DoD Public Domain）
