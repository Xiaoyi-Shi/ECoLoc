# ECoLoc

本地离线运行的术中/术后 ECoG 电极定位、多模态 MRI 预处理与空间电生理分析工作台。全部影像、模型权重、计算与导出均保留在本机，Web 服务绑定 `127.0.0.1`。

## 核心能力

- **两阶段 MRI 预处理与批量流水线（`/preprocess`）**：支持 DICOM/NIfTI 盘点、通配符批量患者扫描、ECLARE 厚扫超分、SuperSynth 缺失模态补齐、M2FTrans 肿瘤三分区与脑提取、多算法脑血管提取（6 种 RVX CPU + GPU vesselFM）、FreeSurfer `recon-all-clinical` 皮层重建与 ASEG 贴合面生成，以及可选 MNI 1 mm 预览。
- **三维电极定位与多窗口联动（`/localize` → Trame 工作台）**：支持在皮层包络面上点选放置与拖拽/旋转三维硅胶电极阵列、5 套 FreeSurfer `.annot` 脑区着色与触点归属查询、6 窗格多窗口联动预览（`/?ui=multiview`）、术野照片叠加与校准 PnP 配准、病灶/血管有符号距离与皮层测地距离、Welch 频谱分析（EDF/BrainVision/NWB），以及 BIDS iEEG 3D/2D 导出与重导入。

## 环境准备与部署

### 1. 安装宿主 Python 环境（Pixi · Windows x64）

安装 [Pixi](https://pixi.sh/) 后在仓库根目录运行：

```powershell
# 常规环境（导入页与三维定位工作台）
pixi install --locked

# 含 MNE / PyNWB 原始 ECoG 录制与频谱分析支持
pixi install --locked -e recording
```

### 2. 构建预处理容器镜像（可选，仅 MRI 预处理需要）

ECoLoc 将预处理拆分为两张精简隔离镜像（`--rm --network none`、只读挂载输入与模型），详细构建参数、模型来源与许可证条款见 [docker/README.md](docker/README.md)：

```powershell
# CPU 工具镜像（DICOM / SimpleITK 配准 / 6×RVX 血管 / 内置 Apptainer 1.5.5）
docker compose build tools

# GPU 推理镜像（CUDA 12.4 / cuDNN 9 / PyTorch 2.5.1：M2FTrans / vesselFM / ECLARE）
docker compose --profile gpu build infer-gpu
```

### 3. 准备外部模型权重与 FreeSurfer（可选）

模型权重不打入镜像，默认存放于仓库根目录 `ecoloc-models/`（可通过 `ECOLOC_MODELS_DIR` 或网页「环境配置」修改）并按 64 位 SHA-256 离线校验：

```powershell
pixi run --locked --no-install python -m ecoloc.backend.model_registry status
```

如需运行 `SuperSynth` 与 `recon-all-clinical`，请准备个人 FreeSurfer `license.txt` 及本地 FreeSurfer `.simg`/`.sif`（或拉取 `freesurfer/freesurfer:8.2.0`）。可在启动后打开网页 `/preprocess` → 点击右上角「**环境配置**」直接填入并持久化至 `.ecoloc/runtime.json`，或在启动会话中设置环境变量：

```powershell
$env:FS_LICENSE = 'D:\freesurfer\license.txt'
$env:ECOLOC_FREESURFER_SIF = 'D:\containers\freesurfer-8.2.0.simg'
$env:ECOLOC_SIF_FREESURFER_HOME = '/opt/freesurfer-8.2.0'
# 可选：本地 MNI152NLin2009cAsym 1 mm 模板路径
$env:ECOLOC_MNI_TEMPLATE = 'D:\templates\tpl-MNI152NLin2009cAsym_res-01_T1w.nii.gz'
```

## 启动运行

```powershell
# 启动网页控制台（http://127.0.0.1:8080/preprocess 与 /localize）
pixi run --locked --no-install import-case --port 8080

# 或启用原始 ECoG 录制环境
pixi run --locked --no-install -e recording import-case --port 8080

# Windows 也可直接双击启动脚本
.\start-ecoloc.cmd
```

常用独立命令行入口：

```powershell
# 合成演示场景
pixi run --locked --no-install demo

# 直接打开已有病例清单
pixi run --locked --no-install serve --case-manifest "D:\cases\sub-001\ecoloc\case.json"

# 附加术野照片、相机标定或 ECoG 录制（需 -e recording）
pixi run --locked --no-install -e recording serve --case-manifest "D:\cases\sub-001\ecoloc\case.json" --photo .\photo.png --recording .\rec.vhdr --channels .\channels.tsv
```

## 仓库结构

```text
.
├── ecoloc/
│   ├── frontend/          # aiohttp 预处理/病例管理页、Trame 三维工作台与 6 窗格多窗口预览
│   └── backend/           # 影像/包络面/脑区/配准/空间频谱计算、容器 Provider 路由与模型注册表
├── docker/                # ecoloc-tools 与 ecoloc-infer 容器构建文件及 worker 脚本
├── docker-compose.yml     # 镜像构建与手动调试编排
├── pixi.toml / pixi.lock  # Windows 锁定 Python 依赖与任务入口
└── start-ecoloc.cmd       # Windows 一键启动脚本
```

本机运行产生的病例工作区（`.ecoloc/`）、模型缓存（`ecoloc-models/`）、原始影像样本（`samples/`）及许可证文件（`license.txt`）均已在 `.gitignore` 中排除，不会随仓库提交。
