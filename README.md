# ECoLoc

ECoLoc 是本地运行的 ECoG 电极定位、多模态 MRI 预处理与空间电生理分析工作台。病例数据和计算保留在本机，Web 服务绑定 `127.0.0.1`。三维工作台支持阵列摆位、脑区标注、术野照片配准、病灶与血管距离、ECoG 频谱分析和 BIDS iEEG 导出。

## 场景 A · 仅做三维电极定位

使用 Windows x64 和 [Pixi](https://pixi.sh/)，无需 Docker、NVIDIA GPU 或模型权重。安装依赖后，约 3 分钟可打开合成演示。在 PowerShell 中运行：

```powershell
git clone https://github.com/Xiaoyi-Shi/ECoLoc.git
cd ECoLoc
pixi install --locked
pixi run --locked --no-install demo
```

打开 [合成演示](http://127.0.0.1:8080/) 即可试用电极摆位。使用自己的病例时，先用 Ctrl+C 停止演示，再启动控制台：

```powershell
pixi run --locked --no-install import-case --port 8080
```

打开 [电极定位](http://127.0.0.1:8080/localize)，选取已登记病例，或填写现有 `case.json` 的绝对路径并点击「登记并打开定位」。Windows 也可双击 [start-ecoloc.cmd](start-ecoloc.cmd) 启动控制台。可用 `pixi run --locked --no-install serve --case-manifest ./case.json` 直接启动本机病例，并在工作台使用 `/?ui=multiview` 切换六窗格视图。

需要读取 EDF、BrainVision 或 NWB 录制并计算频谱时，安装并使用 `recording` 环境：

```powershell
pixi install --locked -e recording
pixi run --locked --no-install -e recording import-case --port 8080
```

## 场景 B · 完整两阶段 MRI 预处理

先完成场景 A 的 Pixi 安装。安装 [Docker Desktop](https://docs.docker.com/desktop/setup/install/windows-install/)，使用 WSL 2 Linux 容器后端和支持 CUDA 12.4 的 NVIDIA 驱动。GPU 推理需要 [Docker Desktop GPU 支持](https://docs.docker.com/desktop/features/gpu/)。

### 1. 获取容器镜像

从 GHCR 拉取 CPU 工具和 GPU 推理镜像，在**同一个 PowerShell 会话**中启动 ECoLoc：

```powershell
docker pull ghcr.io/xiaoyi-shi/ecoloc-tools:latest
docker pull ghcr.io/xiaoyi-shi/ecoloc-infer:latest
$env:ECOLOC_TOOLS_IMAGE = 'ghcr.io/xiaoyi-shi/ecoloc-tools:latest'
$env:ECOLOC_INFER_IMAGE = 'ghcr.io/xiaoyi-shi/ecoloc-infer:latest'
```

也可以在仓库根目录本地构建。新开的 PowerShell 会话默认使用本地标签 `ecoloc-tools:latest` 和 `ecoloc-infer:latest`：

```powershell
docker compose build tools
docker compose --profile gpu build infer-gpu
```

### 2. 下载并导入五组模型资源

权重和图谱由上游单独提供。将下载的文件存到仓库根目录下的 `ecoloc-models/downloads/`，两组多文件资源各放入自己的目录。

| 模型 ID | 官方下载 | 文件名 |
| --- | --- | --- |
| `m2ftrans-brats2021` | [M2FTrans 作者的预训练模型目录](https://drive.google.com/drive/folders/10lBPIO_gjuJvVMHJzQqADdi4WhptwdLI?usp=sharing) | `m2ftransv1_brats2021_80.pth` |
| `brainles-hd-bet` | [Zenodo · HD-BET v1 五折参数](https://zenodo.org/records/2540695) | `0.model`、`1.model`、`2.model`、`3.model`、`4.model` |
| `brainles-atlas` | [Zenodo · BrainLes Atlas v2.0.0](https://zenodo.org/records/15927391) | `brats_MNI152lin_T1_1mm.nii.gz`、`brats_sri24.nii`、`brats_sri24_skullstripped.nii`、`mni_icbm152_t1_tal_nlin_sym_09c.nii`、`sri24.nii`、`sri24_skullstripped.nii` |
| `vesselfm` | [Hugging Face · vesselFM checkpoint](https://huggingface.co/bwittmann/vesselFM/resolve/dd70bbdd2b9de06b1316b4d1105bda9766c24fd7/vesselFM_all.pt) | `vesselFM_all.pt` |
| `supersynth` | [FreeSurfer · SuperSynth August 2025 checkpoint](https://ftp.nmr.mgh.harvard.edu/pub/dist/lcnpublic/dist/SuperSynth_Iglesias_2025/SuperSynth_August_2025.pth) | `SuperSynth_August_2025.pth` |

在仓库根目录导入。注册表会核对 SHA-256 并写入 `ecoloc-models/<模型 ID>/<版本>/`。确认 `status` 输出中上表五项均为 `"ready": true`。

```powershell
pixi run --locked --no-install python -m ecoloc.backend.model_registry import m2ftrans-brats2021 ./ecoloc-models/downloads/m2ftransv1_brats2021_80.pth
pixi run --locked --no-install python -m ecoloc.backend.model_registry import brainles-hd-bet ./ecoloc-models/downloads/brainles-hd-bet
pixi run --locked --no-install python -m ecoloc.backend.model_registry import brainles-atlas ./ecoloc-models/downloads/brainles-atlas
pixi run --locked --no-install python -m ecoloc.backend.model_registry import vesselfm ./ecoloc-models/downloads/vesselFM_all.pt
pixi run --locked --no-install python -m ecoloc.backend.model_registry import supersynth ./ecoloc-models/downloads/SuperSynth_August_2025.pth
pixi run --locked --no-install python -m ecoloc.backend.model_registry status
```

可通过 `ECOLOC_MODELS_DIR` 指定其他缓存目录，CLI 和应用都会读取它。

### 3. 配置 FreeSurfer 8.2.0 和可选 MNI 模板

SuperSynth 和 `recon-all-clinical` 需要 FreeSurfer。先 [注册个人 license.txt](https://surfer.nmr.mgh.harvard.edu/registration.html)，再选一种运行方式：

- **官方 OCI 镜像**。运行 `docker pull freesurfer/freesurfer:8.2.0`。在网页环境配置中填写 `license.txt` 的绝对路径，镜像路径栏留空。
- **本地 Apptainer 镜像**。准备 FreeSurfer 8.2.0 的 `.simg` 或 `.sif`。在网页环境配置中填写镜像和许可证的绝对路径。ECoLoc 通过 `ecoloc-tools` 内置的 Apptainer 运行镜像。容器内 `FREESURFER_HOME` 默认是 `/opt/freesurfer-8.2.0`，按所用镜像调整。

如需标准空间预览，从 TemplateFlow 下载 [`tpl-MNI152NLin2009cAsym_res-01_T1w.nii.gz`](https://templateflow.s3.amazonaws.com/tpl-MNI152NLin2009cAsym/tpl-MNI152NLin2009cAsym_res-01_T1w.nii.gz)，放在 `ecoloc-models/templates/` 供自动发现，或在网页环境配置中填写「MNI 1 mm 模板」的绝对路径。使用 `templateflow` Python 客户端时，可通过 `templateflow.api.get("MNI152NLin2009cAsym", resolution=1, suffix="T1w", desc=None)` 获取同一文件。使用和分发时请遵循 [MNI/McGill 模板许可](https://github.com/templateflow/tpl-MNI152NLin2009cAsym/blob/master/LICENSE)。

### 4. 启动预处理

在已配置镜像变量的 PowerShell 会话中运行 `pixi run --locked --no-install import-case --port 8080`。打开 [MRI 预处理](http://127.0.0.1:8080/preprocess)，在右上角「环境配置」填写上述本地路径，点击「保存并重新检测」。先盘点、配准并定稿输入影像，再运行分割、血管提取和皮层重建。生成的病例可从 [电极定位](http://127.0.0.1:8080/localize) 打开。

## 许可证

ECoLoc 自有代码和文档采用 [MIT License](LICENSE)。第三方组件、模型和模板遵循各自的许可证，例如 GPL-3.0、AGPL-3.0、Open RAIL++-M 和 FreeSurfer License。各组件的条款、镜像用法和对应源码获取方式见 [容器文档](docker/README.md)。
