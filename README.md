<div align="center">

# ECoLoc

**本地离线运行的术中 / 术后 ECoG 电极定位、两阶段 MRI 预处理与空间电生理分析工作台**

[![Platform](https://img.shields.io/badge/Platform-Windows%20x64-0078D6?logo=windows&logoColor=white)](pixi.toml)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](pixi.toml)
[![Pixi](https://img.shields.io/badge/Env-Pixi%20Locked-F59E0B)](https://pixi.sh/)
[![Docker](https://img.shields.io/badge/Containers-GHCR%20%2F%20Compose-2496ED?logo=docker&logoColor=white)](docker/README.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-10B981)](LICENSE)

*全部影像、模型权重、计算与导出均保留在本机 · 服务仅绑定 `127.0.0.1` · 零云端上传*

[核心特性](#核心特性) · [系统全景](#系统全景) · [快速开始](#快速开始) · [完整预处理部署](#完整两阶段-mri-预处理部署) · [命令速查](#常用命令速查) · [许可证](#许可证与第三方声明)

</div>

---

## 核心特性

### 1. 两阶段脑肿瘤 MRI 预处理控制台（`/preprocess`）
- **多患者通配符批量扫描**：按患者文件夹与通配符一键盘点 DICOM / NIfTI，自动识别 >2 mm 厚扫与缺失模态，支持批次级启动、暂停、恢复与重试。
- **两阶段质控流水线**：
  - **第一步（患者空间定稿）**：`dcm2niix` 转换 → `ECLARE` 厚扫自监督超分 → 按需 `SuperSynth` 缺失模态补齐 → 跨模态配准至患者工作网格（可选定稿后暂停人工质控）。
  - **第二步（工作台资产生成）**：`M2FTrans` 肿瘤三分区与脑提取、`7+` 算法脑血管提取（6 种 RVX CPU + GPU `vesselFM`，保留脑外 5 mm 连续响应）、`recon-all-clinical` 双侧皮层 `pial`/`white` 与 5 套 `.annot` 脑区图谱重建、基于 `aseg.mgz` 的默认标准平滑电极贴合面，以及可选 `MNI 1 mm` 独立只读预览。
- **精简双镜像隔离执行**：仅需 `ecoloc-tools`（CPU，内置 Apptainer 1.5.5 统一托管本地 FreeSurfer `.simg`/`.sif`）与 `ecoloc-infer`（CUDA 12.4）两张一次性无网络隔离容器（`--rm --network none`），模型权重外置并按 64 位 SHA-256 离线校验。

### 2. 三维交互定位与多窗口联动工作台（`/localize` → Trame）
- **三维硅胶电极阵列交互**：支持多种预设及自定义网格/条带，单击脑面放置后自动沿包络面松弛；支持直接拖拽中心绿球平移、黄色环形箭头旋转、±1 mm / ±5° 步进微调及锁点/坏道/复核管理。
- **6 窗格多窗口联动预览与 2D/3D 病灶画笔（`/?ui=multiview`）**：默认 2×3 布局（上排 3 个相机联动 3D 视口，支持逐窗格独立图层与线框开关；下排矢/冠/轴向全窗格等比例 2D 切片与实时同步十字光标）；内置 2D 切片 / 3D 球形病灶掩膜画笔与橡皮擦，支持脑内裁剪、孔洞填充、仅保留最大连通域、撤销/重做、实时 3D 网格联动与自动备份无损保存。
- **皮层脑区与多模态复核**：支持 5 套 FreeSurfer `.annot` 图谱三维着色与触点所属脑区实时查询；支持 T1 / T1ce / T2 / FLAIR 切片与窗宽窗位切换、7 类掩膜叠加及三维血管算法无重算切换。
- **术野照片配准、空间距离与电生理导出**：支持手动虚拟相机叠加与校准内参 RANSAC PnP 配准；计算肿瘤/血管有符号 EDT 与皮层近似测地距离；支持 `EDF` / `BrainVision` / `NWB` 跨摆位时间窗 Welch 频谱分析，以及符合 **BIDS iEEG** 约定的 3D/2D 无损导出重导入与触点汇总 TSV。

---

## 系统全景

```mermaid
flowchart LR
    A["原始 MRI<br/>DICOM / NIfTI / 批量队列"] --> B["预处理控制台 /preprocess<br/>ecoloc-tools (CPU + Apptainer)<br/>ecoloc-infer (CUDA 12.4)<br/>FreeSurfer 8.2.0"]
    B -->|"校验 & 原子发布"| C["标准化病例包<br/>case.json + native_space/<br/>vascular/ + envelope/ + .annot"]
    C --> D["三维定位工作台 /localize<br/>硅胶阵列摆位 · 脑区查询<br/>6 窗格多窗口预览 (?ui=multiview)"]
    D --> E["研究归档与导出<br/>原子 project.json · BIDS 3D/2D<br/>距离与 Welch 频谱 TSV"]
```

---

## 环境要求

| 部署档位 | 适用场景 | 系统与硬件要求 | 预计准备耗时 |
| --- | --- | --- | --- |
| **轻量定位版** | 已有 `case.json`，进行三维摆位、照片配准与电生理分析 | Windows 10/11 x64 · [Pixi](https://pixi.sh/)（无需 Docker / GPU） | 约 3 分钟 |
| **完整预处理版** | 从原始 DICOM / NIfTI 端到端生成肿瘤、血管、皮层与病例包 | 以上要求 + [Docker Desktop](https://docs.docker.com/desktop/setup/install/windows-install/) (WSL 2) + 支持 CUDA 12.4 的 NVIDIA GPU | 约 15–30 分钟 |

---

## 快速开始

### 1. 安装宿主环境并试跑合成演示（轻量定位版）

在 Windows PowerShell 中执行：

```powershell
git clone https://github.com/Xiaoyi-Shi/ECoLoc.git
cd ECoLoc
pixi install --locked
pixi run --locked --no-install demo
```

浏览器打开 **http://127.0.0.1:8080/** 即可立即体验三维电极摆位与合成术野照片联动。

### 2. 启动本机控制台管理自有病例

按 `Ctrl+C` 停止演示后启动 Web 控制台（或直接双击仓库根目录的 [start-ecoloc.cmd](start-ecoloc.cmd)）：

```powershell
# 基础定位与预处理控制台
pixi run --locked --no-install import-case --port 8080

# 如需读取 EDF / BrainVision / NWB 原始录制并计算 Welch 功率谱
pixi install --locked -e recording
pixi run --locked --no-install -e recording import-case --port 8080
```

- 打开 **http://127.0.0.1:8080/localize**：选择已有病例，或输入已有 `case.json` 的本机绝对路径点击「**登记并打开定位**」（零复制外部引用）。
- 在工作台顶栏点击「**多窗口预览 ↗**」（`/?ui=multiview`）或「**实时功率分析 ↗**」（`/?ui=power`）可打开独立联动标签页。

---

## 完整两阶段 MRI 预处理部署

在完成上述 Pixi 安装后，按以下 4 步启用全部容器化预处理能力（前提：Docker Desktop 已启用 WSL 2 与 [NVIDIA GPU 支持](https://docs.docker.com/desktop/features/gpu/)）。

### 第 1 步 · 获取两张容器镜像（二选一）

**方式 A：直接拉取 GHCR 预构建镜像（推荐）**

> 在启动 ECoLoc 的**同一个 PowerShell 会话**中设置镜像标签（或通过 `docker tag` 标记为本地默认名 `ecoloc-tools:latest` / `ecoloc-infer:latest`）：

```powershell
docker pull ghcr.io/xiaoyi-shi/ecoloc-tools:latest
docker pull ghcr.io/xiaoyi-shi/ecoloc-infer:latest

# 方案 1：仅当前会话指定
$env:ECOLOC_TOOLS_IMAGE = 'ghcr.io/xiaoyi-shi/ecoloc-tools:latest'
$env:ECOLOC_INFER_IMAGE = 'ghcr.io/xiaoyi-shi/ecoloc-infer:latest'

# 方案 2（更省心）：打成本地默认标签，之后直接双击 start-ecoloc.cmd 即可自动识别
docker tag ghcr.io/xiaoyi-shi/ecoloc-tools:latest ecoloc-tools:latest
docker tag ghcr.io/xiaoyi-shi/ecoloc-infer:latest ecoloc-infer:latest
```

**方式 B：从源码本地构建**

```powershell
docker compose build tools                     # CPU 工具镜像（~882 MB）
docker compose --profile gpu build infer-gpu   # CUDA 12.4 推理镜像（~7.28 GB）
```

### 第 2 步 · 下载并校验 5 套外部模型权重

模型权重不打入镜像，统一存放在 `ecoloc-models/`（只读挂载进容器）。启动 Web 控制台后，可直接打开 `/preprocess` → 点击右上角「**模型管理**」一键自动下载并执行 64 位 SHA-256 校验（若遇到网络受限或 Google Drive 权重，页面会自动提示官方手动下载链接并支持「**本地导入**」校验安装）；也可按需从下表官方渠道手动下载至 `ecoloc-models/downloads/`（多文件资源各自放入独立子目录）：

| 模型 ID | 对应阶段 | 官方下载渠道 | 所需文件名 |
| --- | --- | --- | --- |
| `m2ftrans-brats2021` | 肿瘤分割 | [M2FTrans 预训练模型目录](https://drive.google.com/drive/folders/10lBPIO_gjuJvVMHJzQqADdi4WhptwdLI?usp=sharing) | `m2ftransv1_brats2021_80.pth` |
| `brainles-hd-bet` | M2FTrans 配套脑提取 | [Zenodo · HD-BET v1 五折参数](https://zenodo.org/records/2540695) | `0.model` ~ `4.model`（共 5 文件） |
| `brainles-atlas` | M2FTrans 配套图谱 | [Zenodo · BrainLes Atlas v2.0.0](https://zenodo.org/records/15927391) | `brats_MNI152lin_T1_1mm.nii.gz`、`brats_sri24.nii`、`brats_sri24_skullstripped.nii`、`mni_icbm152_t1_tal_nlin_sym_09c.nii`、`sri24.nii`、`sri24_skullstripped.nii` |
| `vesselfm` | GPU 脑血管分割 | [Hugging Face · vesselFM](https://huggingface.co/bwittmann/vesselFM/resolve/dd70bbdd2b9de06b1316b4d1105bda9766c24fd7/vesselFM_all.pt) | `vesselFM_all.pt` |
| `supersynth` | 缺失模态补齐 | [FreeSurfer · SuperSynth](https://ftp.nmr.mgh.harvard.edu/pub/dist/lcnpublic/dist/SuperSynth_Iglesias_2025/SuperSynth_August_2025.pth) | `SuperSynth_August_2025.pth` |

在仓库根目录执行导入与 64 位 SHA-256 离线校验（确认 `status` 中 5 项均为 `"ready": true`）：

```powershell
pixi run --locked --no-install python -m ecoloc.backend.model_registry import m2ftrans-brats2021 ./ecoloc-models/downloads/m2ftransv1_brats2021_80.pth
pixi run --locked --no-install python -m ecoloc.backend.model_registry import brainles-hd-bet ./ecoloc-models/downloads/brainles-hd-bet
pixi run --locked --no-install python -m ecoloc.backend.model_registry import brainles-atlas ./ecoloc-models/downloads/brainles-atlas
pixi run --locked --no-install python -m ecoloc.backend.model_registry import vesselfm ./ecoloc-models/downloads/vesselFM_all.pt
pixi run --locked --no-install python -m ecoloc.backend.model_registry import supersynth ./ecoloc-models/downloads/SuperSynth_August_2025.pth
pixi run --locked --no-install python -m ecoloc.backend.model_registry status
```

### 第 3 步 · 准备 FreeSurfer 8.2.0 与可选 MNI 1 mm 模板

1. **FreeSurfer 个人许可证（必需）**：在 [FreeSurfer 官网](https://surfer.nmr.mgh.harvard.edu/registration.html) 免费注册获取 `license.txt`。
2. **FreeSurfer 8.2.0 运行镜像（二选一）**：
   - **官方 Docker 镜像**：执行 `docker pull freesurfer/freesurfer:8.2.0`（网页配置中「FreeSurfer 镜像路径」留空即可）。
   - **本地 `.simg` / `.sif` 镜像**：直接提供现有 Apptainer 镜像路径，ECoLoc 自动通过 `ecoloc-tools` 内置的 Apptainer 1.5.5 在 Docker 中隔离运行并可在 Docker Desktop 观测 CPU/内存与日志（容器内 `FREESURFER_HOME` 默认 `/opt/freesurfer-8.2.0`）。
3. **MNI 1 mm 标准模板（可选，用于独立只读 MNI 预览）**：
   - 从 TemplateFlow 下载 [`tpl-MNI152NLin2009cAsym_res-01_T1w.nii.gz`](https://templateflow.s3.amazonaws.com/tpl-MNI152NLin2009cAsym/tpl-MNI152NLin2009cAsym_res-01_T1w.nii.gz)（或通过 Python `templateflow.api.get("MNI152NLin2009cAsym", resolution=1, suffix="T1w", desc=None)` 获取，使用请遵循 [MNI/McGill 模板许可](https://github.com/templateflow/tpl-MNI152NLin2009cAsym/blob/master/LICENSE)）；
   - 放入 `ecoloc-models/templates/` 即可自动发现，或在网页环境配置中直接指定路径。

### 第 4 步 · 在网页完成一次持久化配置即可开工

1. 启动控制台：`pixi run --locked --no-install import-case --port 8080`（或双击 [start-ecoloc.cmd](start-ecoloc.cmd)）。
2. 打开 **http://127.0.0.1:8080/preprocess** → 点击右上角「**环境配置**」→ 填入 `license.txt` 及可选的 FreeSurfer `.simg` / MNI 模板路径 → 点击「**保存并重新检测**」（持久化至本机 `.ecoloc/runtime.json`，无需每次重设环境变量）。
3. 确认顶部 6 项能力徽章全部变绿后，即可扫描单个或批量患者目录一键开始两阶段处理；完成后在 `/localize` 打开病例进行三维定位。

> 更多高级容器选项（`ECOLOC_PROVIDER_*` 分阶段路由、Docker Compose 手动调试、离线模型缓存目录与完整第三方许可说明）请参阅 [docker/README.md](docker/README.md)。

---

## 常用命令速查

| 用途 | 命令 |
| --- | --- |
| 启动 Web 控制台（`/preprocess` & `/localize`） | `pixi run --locked --no-install import-case --port 8080` |
| 启动带原始 ECoG 录制支持的控制台 | `pixi run --locked --no-install -e recording import-case --port 8080` |
| 启动合成演示场景 | `pixi run --locked --no-install demo` |
| 直接打开指定 `case.json` 工作台 | `pixi run --locked --no-install serve --case-manifest "D:\cases\sub-001\ecoloc\case.json"` |
| 附加术野照片与 ECoG 录制启动 | `pixi run --locked --no-install -e recording serve --case-manifest .\case.json --photo .\op.png --recording .\rec.vhdr --channels .\channels.tsv` |
| 查看外部模型校验状态 | `pixi run --locked --no-install python -m ecoloc.backend.model_registry status` |

---

## 仓库结构

```text
ECoLoc/
├── ecoloc/
│   ├── frontend/          # aiohttp 控制台、Trame 三维定位工作台与 6 窗格多窗口预览
│   └── backend/           # 影像/包络面/脑区/配准/空间频谱计算、容器 Provider 路由与模型注册表
├── docker/                # ecoloc-tools 与 ecoloc-infer 容器构建文件、worker 脚本与授权说明
├── .github/workflows/     # GHCR 容器镜像自动构建与发布工作流
├── docker-compose.yml     # 镜像构建与本地调试编排
├── pixi.toml / pixi.lock  # Windows x64 锁定 Python 依赖与任务入口
└── start-ecoloc.cmd       # Windows 一键启动脚本
```

<details>
<summary>运行期本地目录（已由 <code>.gitignore</code> 自动排除，不会提交到 Git）</summary>

- `.ecoloc/imports/`：本机病例管理工作区与 `.pipeline/jobs.sqlite3` 任务数据库
- `.ecoloc/runtime.json`：网页「环境配置」保存的本机 FreeSurfer / MNI / 模型路径
- `ecoloc-models/`：经 SHA-256 校验的外部模型权重与模板缓存
- `.pixi/`：Pixi 锁定环境目录

</details>

---

## 许可证与第三方声明

- **ECoLoc 本体代码与文档**采用 [MIT License](LICENSE)。
- **第三方容器组件、预训练模型与标准模板**各自受其上游协议约束（包含 GPL-3.0、AGPL-3.0、Open RAIL++-M、FreeSurfer Software License 及 MNI/McGill 模板许可等），详细条款、镜像分发说明与对应源码获取方式请见 [docker/README.md](docker/README.md)。
