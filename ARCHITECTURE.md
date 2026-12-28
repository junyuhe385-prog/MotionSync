# MotionSync R187.1 技术架构说明（ARCHITECTURE）

本仓库包含主力完整前端插件 **`motionsync_full160/`（R187.1，`v0.187.1`）**、开放协议示例动物模型 **`assets/animals/`** 以及早期轻量纯 CPU 独立版 **`motionsync_r155/`**。**本地 GPU 推理引擎与所有神经网络权重不在本仓库内分发**，插件仅通过受控子进程与缓存目录接口对接用户本机引擎。

---

## 一、主力前端插件模块地图（`motionsync_full160/`）

### 1.1 入口、会话与场景导入
| 模块 | 职责 |
|---|---|
| `__init__.py` | 插件注册入口（`bl_info` 目标 Blender 5.3.1、`v0.187.1`）、主面板、模式切换（`HUMAN / QUADRUPED / AVIAN`）与时间轴异常提示绘制 |
| `workspace.py` / `bootstrap.py` / `core.py` | 引擎目录定位、会话隔离、Slotted Action 事务写入与安全回滚核心 |
| `assembly174.py` / `clock174.py` / `continuity174.py` | `NEW / WRITE / APPEND / RANGE` 多模式导入、跨帧率时长保持、切镜边界与动作连续性复核 |
| `transfer174.py` / `shots176.py` / `shot_scan176.py` | 动作层转写、分镜标记与时间轴切机管理 |
| `alerts.py` / `issues176.py` / `review.py` / `demo.py` | 异常区间导航、预检界面与离线演示骨架 |

### 1.2 通用骨架重定向、角色库与蒙皮体检（R187 / R187.1）
| 模块 | 职责 |
|---|---|
| `mapping180.py` | 17 核心槽位家族识别（ARP / Rigify / Mixamo / CloudRig / UE5 / DAZ / 自定义）与模糊评分；R187.1 对 `_Spo`、`Kdi`、`_Phy`、`Twist` 等辅助/物理后缀罚分排雷 |
| `retarget180.py` / `shoulder187.py` | 基于解剖正交基的跨骨架动作重定向、简化骨架躯干俯仰校准与可选肩部权重突变柔化 |
| `cd29.py` + `cd29_assets/` | 内置 `CD29 男/女` 白模资产加载、68 骨约束断联校验与角色动作编辑器面板 |
| `library187.py` | 本地持久化自定义角色库（`~/.motionsync/custom_characters/` 或 `MS187_LIBRARY`），支持上传 `.blend/.fbx/.glb/.gltf` 与收录选中角色；模块级 `_ENUM_CACHE` / `_RETAINED` 防止 Blender RNA GC 乱码 |
| `autobind187.py` | 无骨架白模 **T-Pose / A-Pose** 自动识别、侧向轮廓切片拟合肩/肘/腕、封闭体素代理热力权重扩散、三线性插值回传与裆线以下左右腿权重隔离 |
| `weights187.py` | 多网格权重体检（未绑定/未归一/非法权重/超 4 骨/孤儿组/失效修改器/断联骨），扫描修改器、粒子、形态键与几何节点顶点组引用白名单并执行可撤销安全清理 |
| `skinreview.py` / `strain174.py` | 遍历全部有效蒙皮网格执行逐帧边长拉伸扫描（`peak / p99 / risk` 区间定位），非破坏性定位高风险网格与权重组 |

### 1.3 武器、手势、局部快修与曲线导出
| 模块 | 职责 |
|---|---|
| `firearm186.py` / `arms186.py` / `poses186.py` | 现代枪械代理、四槽位 Socket、抵肩/低位/腰部/单手四态、双臂 IK、瞄准目标球、副手释放与程序化后坐 |
| `aim175.py` / `grip176.py` / `hands177.py` / `hold175.py` / `auto177.py` / `vision177.py` / `tools175.py` / `socket185.py` | 冷兵器长度适配、五态握持识别、副手握杆与自定义道具 Socket 对齐 |
| `gesture185.py` / `gesture185_obs.py` | 六态智能手势 NLA 层（`RELAX / OPEN / FIST / POINT / GRIP / TRIGGER`）与手指映射 |
| `quick176.py` / `body176.py` / `layers176.py` / `local180.py` / `refine150.py` / `curves180.py` | 统一局部快修面板（±羽化、切镜截断、撤回）与稀疏贝塞尔曲线简化 |
| `export185.py` / `export185_worker.py` | 隔离烘焙纯净变形骨架与动画导出 FBX / GLB |

### 1.4 独立刚体追踪（R187 / R187.1）
| 模块 | 职责 |
|---|---|
| `rigid180.py` | 面板 UI、1–4 目标批量管理、`2.5D 平面 / 相机透视 3D` 模式、补偿模式选择（`AUTO / HIGHPASS / FULL`）及子进程调度 |
| `rigid_worker180.py` / `roi187.py` | 隔离视觉工作进程；交互式多锚点选框（`A/D` 切帧、`1–4` 切换目标、`M` 补锚、`R` 重置）与光流/模板离线回退 |
| `points187.py` / `track187.py` / `rescue187.py` | 复用本地引擎 `SAM 2.1 + CoTracker3` 前景分割与点追踪；运动预测 + 局部去背景光流 + Lab 色彩一致性遮挡恢复；低纹理熔断与高通去抖背景补偿 |
| `projection187.py` | 读取活动透视相机反投影射线与水平地面轨迹跟随估算 |
| `layer187.py` | 受管 NLA 刚体层、静置基线轨防复位、失追区间跳转、余弦羽化微调、`curves180` 抽稀与无损还原 |

### 1.5 四足动物与鸟类模块（`species181/`）
- 包含 `QUADRUPED.json` / `AVIAN.json` 骨链与关键点映射配置，以及跨物种比例适配、蹄行/肉垫/展翅/尾羽求解、多目标纵深避让与动物编辑/导出工具。
- 配套开放协议示例绑定模型位于仓库根目录 `assets/animals/`（共 11 个文件，约 `4.31 MB`）。

---

## 二、外部推理引擎边界（不含于本仓库）

- 插件通过 `window_manager.msfull160_engine` 指向用户本机合法配置的引擎目录：
  - 轻量刚体光流/模板模式调用 `vision/env`；
  - `SAM 2.1 + CoTracker3` 刚体遮挡恢复模式调用 `motion/env`；
  - 完整视频人体/动物推理仅在检测到对应引擎与模型权重时启用，本仓库不打包任何模型权重或引擎源码。

---

## 三、保留的轻量 CPU 版（`motionsync_r155/`）

- 原 `v0.155.0` 纯 CPU 独立插件保持原样留在 `motionsync_r155/` 中，如需无需 GPU 的 MediaPipe 轻量版可通过 `python build.py --r155` 构建。
