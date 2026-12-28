# MotionSync R187.1 · Blender 视频动捕与动作精修插件

![Blender 5.3.1](https://img.shields.io/badge/Blender-5.3.1-orange)
![Version v0.187.1](https://img.shields.io/badge/Version-v0.187.1-blue)
![Platform Windows x64](https://img.shields.io/badge/Platform-Windows%20x64-lightgrey)
![Engine Weights Zero Bundled](https://img.shields.io/badge/Engine%20%26%20Weights-Not%20Bundled-yellow)
![Modes Human | Animal | Firearm | Rigid](https://img.shields.io/badge/Modes-Human%20%7C%20Animal%20%7C%20Firearm%20%7C%20Rigid-brightgreen)

![MotionSync R187.1 Cover](docs/cover.jpg)

> **本仓库上传内容**：完整的 **MotionSync R187.1** Blender 5.3.1 前端插件源码（`motionsync_full160/`，含 `CD29` 角色白模资产及四足/鸟类配置）、**11 套开放协议四足与鸟类示例绑定模型**（`assets/animals/`），以及保留的早期轻量纯 CPU 独立版（`motionsync_r155/`）。
>
> **严正声明**：本仓库遵循**零推理引擎、零模型权重策略**——**不包含**任何本地 GPU 推理引擎代码（`R174_6`）或神经网络权重文件（`.pt` / `.pth` / `.onnx` / `.ckpt` / `.task` / `.safetensors` / `.pkl`）。使用完整视频提取管线时，请用户自行合法配置本地推理引擎目录。

![MotionSync R187.1 实机对照总览](docs/showcase_grid.jpg)

---

## 一、仓库结构

```text
MotionSync/
├── motionsync_full160/        # R187.1 主力完整前端插件（74 个文件，Blender 5.3.1）
│   ├── cd29_assets/           # CD29 男 / 女白模绑定资产（nan.blend / nv.blend）
│   ├── species181/            # 四足动物（39 点）与鸟类（42 点）提取/求解配置
│   ├── library187.py          # 本地持久化自定义角色库 & 重定向入口
│   ├── autobind187.py         # 无骨架 T/A-Pose 自动识别、切片拟骨 & 双腿隔离热力权重
│   ├── weights187.py          # 多网格权重体检、引用组保护 & 可逆一键修复
│   ├── rigid180.py / ...187.py# 1–4 刚体追踪、SAM+CoTracker 遮挡恢复、背景补偿与 NLA 图层
│   └── firearm186.py / ...    # 现代枪械双手抵肩、六态手势、局部快修与干净 FBX/GLB 导出
├── assets/animals/            # 11 套开放协议四足与鸟类示例绑定模型（4.31 MB）
│   ├── avian/                 # mesh2motion_bird.blend、rigify_bird.blend
│   └── quadruped/             # Fox / Wolf / Horse / Deer / Husky（Mesh2Motion / Rigify / Quaternius / Khronos）
├── motionsync_r155/           # 保留的轻量纯 CPU 独立版（无需 GPU / 外接引擎）
├── docs/
│   ├── cover.jpg              # V2 封面图
│   ├── showcase_grid.jpg      # V2 实机演示总览帧
│   └── releases/              # R185 / R186 / R187 / R187.1 版本说明
├── build.py                   # 确定性打包脚本（默认生成 MotionSync_R187_1.zip）
├── smoke.py                   # 离线合规与语法冒烟校验脚本
├── ARCHITECTURE.md            # 模块架构说明
├── THIRD_PARTY_LICENSES.md    # 资产、许可与外部依赖声明
└── SHA256.txt                 # 仓库文件校验清单
```

---

## 二、从 R155 到 R187.1 的核心进化

### 1. 多人人体动捕与通用骨架重定向
- **1–4 人统一提取与跨镜隔离**：硬切镜独立求解、逐镜地面/骨盆原点重建、`NEW / WRITE / APPEND / RANGE` 四种非破坏性写入模式及跨帧率保持时长。
- **通用骨架重定向（`mapping180` + `retarget180`）**：支持 `Auto-Rig Pro`、`CD29`、`Rigify`、`DAZ Genesis`、`Mixamo`、`CloudRig`、`UE5` 及自定义 FBX 骨架自动识别与手动槽位映射；R187.1 对 `_Spo` / `Kdi` / `_Phy` / `Twist` 等辅助/物理后缀增加罚分排雷（实测 `Tifa 4K` 806 骨自动避开辅助骨）。
- **稀疏贝塞尔曲线（`curves180`）**：在容差范围内大幅减少冗余关键帧，方便动画师二次精修。

### 2. 四足动物与鸟类跨物种动捕（`species181/`）
- 支持 **39 点四足动物**（猫/犬/狼/狐/马/鹿）与 **42 点鸟类**（展翅、尾羽收展、落脚）动作提取与跨物种比例适配。
- 随仓附带 `assets/animals/` 下 11 套开放协议绑定模型（`Rigify` / `Mesh2Motion` / `Quaternius` / `Khronos`），支持局部旋转/位移快修、缺失帧导航与多目标纵深避让。

### 3. 现代枪械、冷兵器、手势与局部快修
- **智能握持与六态手势（`gesture185`）**：支持 `RELAX / OPEN / FIST / POINT / GRIP / TRIGGER` 独立 NLA 手势层与双手握杆/换手过渡。
- **现代枪械动捕（`firearm186`）**：内置手枪/步枪代理与自定义四槽位 Socket 替换，支持抵肩/低位/腰部/单手四态、双臂 IK 与锁骨联动、瞄准目标球、副手区间释放、程序化后坐。
- **统一局部快修面板（`quick176`）**：左手/右手/左脚/右脚/头部/骨盆/兵器尖端/双兵交锋统一交互，支持切镜截断与撤回。

### 4. 独立刚体追踪升级（R187 / R187.1）
- 支持 **1–4 个刚体目标**批量框选，交互窗口支持 `A/D` 切帧、`M` 补锚、`R` 重置。
- 接入外部 `SAM 2.1 + CoTracker3`（沿用本地引擎，零新增权重），具备运动预测 + 局部光流 + 前景颜色一致性遮挡恢复（`rescue187.py`）。
- 2.5D 平面默认**自动保护背景补偿**（低纹理关补偿、抖动突变切高通），亦支持**相机透视 3D** 与水平地面轨迹跟随。
- 烘焙写入独立受管 NLA 轨道（含静置基线保护），支持区间失追跳转、余弦羽化快修、`curves180` 抽稀与一键还原。

### 5. 自定义角色库与多网格蒙皮体检（R187 / R187.1）
- **本地持久化角色库（`library187.py`）**：上传 `.blend / .fbx / .glb / .gltf` 或一键收录场景选中角色，动态加入 `人物 A–D` 下拉列表（模块级缓存防 Blender RNA 回收乱码）。
- **无骨架白模自动绑定（`autobind187.py`）**：自动识别 **T-Pose / A-Pose**，侧向切片拟合肩/肘/腕，临时封闭体素代理扩散权重并三线性插值回传原拓扑，同时在裆线以下隔离左右腿骨防跨腿粘连。
- **多网格权重体检与安全修复（`weights187.py` + `skinreview.py`）**：汇总并分网格统计未绑定、未归一、非法权重、**超 4 骨顶点**、孤儿组与断联骨；修复前自动保护修改器（`CLOTH`、`MASK` 等）、粒子系统、形态键与几何节点引用的顶点组，并支持 `Ctrl+Z` 撤销。

### 6. 干净 FBX / GLB 导出（`export185`）
- 隔离烘焙纯净变形骨架与动画，支持角色、兵器、刚体与动物的 FBX / GLB 回读验证。

---

## 三、打包、安装与使用

### 1. 从本仓库打包（或从 Releases 下载）
```bash
python smoke.py          # 检查零权重合规、语法编译与版本
python build.py          # 默认生成 MotionSync_R187_1.zip（或加 --r155 构建轻量版）
```

### 2. 在 Blender 5.3.1 中安装
1. 打开 Blender 5.3.1，进入 `编辑 (Edit) → 偏好设置 (Preferences) → 插件 (Add-ons)`。
2. 点击 **从磁盘安装 (Install from Disk...)**，选择 `MotionSync_R187_1.zip` 并勾选启用 **MotionSync R187.1 · 视频动捕**。
3. 在 3D 视口按 **`N`** 键打开侧边栏 → **`MotionSync`**。
4. 如需执行视频推理，请在主面板指定你本机已合法配置的推理引擎目录；仅使用角色库、权重检查、骨骼重定向、局部快修与示例动物模型则无需推理引擎。

---

## 四、诚实的能力边界与注意事项

- **外部推理引擎不随仓提供**：视频人体/动物/SAM 追踪功能依赖本机独立 CUDA 推理引擎与第三方权重，使用前请核查各自许可条款（详见 [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)）。
- **刚体追踪边界**：不保证对称物体完整 3D 自转圈数与绝对单目深度的精确复刻；极端多细缆遮挡可能出现轻微缩框，建议使用 `M` 键在遮挡后补打锚框。
- **角色自动绑定与蒙皮**：自动绑定要求角色大致直立且双臂与躯干分离；权重归一化不等同于美术修权，非标准低模或复杂饰件在成片前仍建议结合「逐帧检查动作蒙皮」复核。
- **动物示例模型授权**：`assets/animals/` 下模型来自开放协议社区资产，具体出处与再分发要求见 [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)。

更多版本细节见 [docs/releases/R187.1.md](docs/releases/R187.1.md)、[docs/releases/R187.md](docs/releases/R187.md)、[docs/releases/R186.md](docs/releases/R186.md)、[docs/releases/R185.md](docs/releases/R185.md)。

---

## English Summary

**MotionSync R187.1 (`v0.187.1`)** is a Blender **5.3.1** add-on for video-to-3D motion capture, retargeting, rigid-body tracking, and multi-mesh character rig QA.

- **Included**: Full R187.1 add-on frontend (`motionsync_full160/`, including `CD29` starter meshes and quadruped/avian profiles), **11 open-license quadruped & bird rigged sample models** (`assets/animals/`), and the legacy standalone CPU-only add-on (`motionsync_r155/`).
- **Strictly Excluded**: Zero local GPU inference engine code and zero neural network weights (`.pt`, `.pth`, `.onnx`, `.ckpt`, `.task`, `.safetensors`, `.pkl`).
- **Build & Verify**: Run `python smoke.py` then `python build.py` to generate `MotionSync_R187_1.zip` (pass `--r155` for the legacy CPU package).
