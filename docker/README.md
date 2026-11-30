# ECoLoc 容器

| 镜像 | 能力 |
| --- | --- |
| `ecoloc-tools` | DICOM 盘点和转换、SimpleITK 刚性和仿射配准、六种 RVX CPU 血管滤波、本地 SIF/SIMG 的 Apptainer 运行环境 |
| `ecoloc-infer` | M2FTrans 与 BrainLes、vesselFM、ECLARE，共用 CUDA 12.4、cuDNN 9 和 Torch 2.5.1 |
| `freesurfer/freesurfer:8.2.0` | 可选的 SuperSynth 和临床皮层重建。需要用户提供 FreeSurfer 许可证 |

ECoLoc 后端启动一次性任务，使用只读 `/input`、`/models` 和可写 `/output`。任务关闭外部网络并固定到已探测的本地镜像 ID。血管 VTP 由宿主从原生网格掩膜生成。两阶段预处理继续经过定稿影像和人工 QC，再生成脑掩膜、肿瘤、血管和皮层资产。

## 构建与 Compose

在仓库根目录运行。GPU profile 需要 Docker 的 NVIDIA GPU 支持，Compose 需要支持 `gpus` 字段。

```powershell
docker compose config --quiet
docker compose --profile gpu --profile freesurfer config --quiet
docker compose build tools
docker compose --profile gpu build infer-gpu
docker compose --profile freesurfer pull freesurfer
```

发布镜像名使用 `ghcr.io/<owner>/ecoloc-tools:<release>` 和 `ghcr.io/<owner>/ecoloc-infer:<release>`。本机构建默认使用 `ecoloc-tools:latest` 和 `ecoloc-infer:latest`。使用已发布镜像时，先拉取选定版本，再用 `ECOLOC_TOOLS_IMAGE` 和 `ECOLOC_INFER_IMAGE` 指向该标签或摘要。构建上下文只包含容器源码与共享的后端 worker 源文件。

Compose 用于准备镜像和手动运行 worker。默认病例目录是 `./input` 和 `./output`，可通过 `ECOLOC_TASK_INPUT` 和 `ECOLOC_TASK_OUTPUT` 覆盖。创建输入目录和模型缓存目录后即可运行 CPU worker。GPU 和 FreeSurfer worker 还需要准备所用模型。

```powershell
New-Item -ItemType Directory -Force input, output, ecoloc-models
docker compose run --rm tools capabilities
docker compose run --rm tools dicom-inventory
docker compose run --rm tools dicom-convert --series dicom:1.2.3
docker compose --profile gpu run --rm infer-gpu probe-cuda
```

工具镜像还提供 `register` 和 `vascular`，推理镜像提供 `m2ftrans`、`vesselfm` 和 `eclare`。通过 `<子命令> --help` 查看参数。样例中的 DICOM UID 应使用盘点返回的实际序列 ID。

## 模型准备与离线校验

`ecoloc-models` 是宿主目录，也是 Compose 的只读绑定卷。CLI、宿主调度器和 Compose 都读取 `ECOLOC_MODELS_DIR`，默认使用仓库根目录下的 `ecoloc-models`。CLI JSON 包含每个模型的文件名、SHA-256、状态、来源、许可证和容器内路径。

```powershell
$env:ECOLOC_MODELS_DIR = 'D:\ECoLoc\ecoloc-models'
pixi run --locked --no-install python -m ecoloc.backend.model_registry status
pixi run --locked --no-install python -m ecoloc.backend.model_registry import m2ftrans-brats2021 D:\staging\m2ftransv1_brats2021_80.pth
pixi run --locked --no-install python -m ecoloc.backend.model_registry import brainles-hd-bet D:\staging\brainles-hd-bet
pixi run --locked --no-install python -m ecoloc.backend.model_registry import brainles-atlas D:\staging\brainles-atlas
pixi run --locked --no-install python -m ecoloc.backend.model_registry import mic-dkfz-hd-bet D:\staging\release_v1.5.0.zip
pixi run --locked --no-install python -m ecoloc.backend.model_registry import vesselfm D:\staging\vesselFM_all.pt
pixi run --locked --no-install python -m ecoloc.backend.model_registry import supersynth D:\staging\SuperSynth_August_2025.pth
pixi run --locked --no-install python -m ecoloc.backend.model_registry verify --capability tumor_m2ftrans
```

先从下表的上游渠道获取文件。多文件模型以包含登记文件的目录导入，单文件模型也可直接传文件。MIC-DKFZ HD-BET 可直接导入官方 ZIP，CLI 会校验压缩包和模型文件。安装原生 HD-BET 后，自动使用已校验的缓存，也可继续指定原有权重目录。可使用 `--root <目录>` 覆盖 CLI 缓存路径。导入和校验可在离线机器执行。单次导入先校验整组文件，再写入 `<id>/<version>/`。缺失或不匹配的模型会让对应新版能力显示原因，自动模式仍可按能力寻找 legacy provider。

## FreeSurfer 和 Apptainer

从 FreeSurfer 注册页面取得自己的 `license.txt`，并设置宿主路径。后端将许可证只读挂载至 `/run/secrets/freesurfer-license`。`recon_all_clinical` 使用 FreeSurfer 镜像内置的 SynthSurf 权重，`supersynth` 还需要按前文导入 SuperSynth checkpoint。 [FreeSurfer 注册](https://surfer.nmr.mgh.harvard.edu/registration.html)

### 在 Docker Desktop 中运行本地 SIF/SIMG

构建 `ecoloc-tools` 后，在启动 ECoLoc 的同一个 PowerShell 会话中设置镜像和许可证路径。Windows 路径可直接由 Docker Desktop 挂载，Apptainer 1.5.5 随 `ecoloc-tools` 提供。

```powershell
docker compose build tools
docker run --rm --pull never --network none ecoloc-tools:latest capabilities
$env:FS_LICENSE = 'D:\private\license.txt'
$env:ECOLOC_FREESURFER_SIF = 'D:\containers\freesurfer-8.2.0.simg'
$env:ECOLOC_SIF_FREESURFER_HOME = '/opt/freesurfer-8.2.0'
# 可选的 FSL 配准适配器
$env:ECOLOC_PROVIDER_REGISTER = 'fsl-sif:D:\containers\fsl.sif'
```

工具镜像通过 contract v1 的 `sif_runtime` 声明支持。后端先在固定到镜像 ID 的 `ecoloc-tools` 中探测实际 SIF，成功后将同一运行环境用于任务。仅 SIF/SIMG 容器附加 `--device /dev/fuse --cap-add SYS_ADMIN --security-opt apparmor=unconfined`。外层 Docker 使用 `--network none`，内层 Apptainer 使用 `exec --cleanenv --containall --net --network none --userns`。SIF、病例输入、模型和许可证均只读挂载，任务结果写入 `/output`。FSL SIF 需将 `flirt` 放在容器的 PATH 上。 [Apptainer 网络选项](https://apptainer.org/docs/user/latest/networking.html)

运行中的 `ecoloc-job-*` 容器可在 Docker Desktop 查看 CPU、内存和日志。也可用 `docker ps --filter label=org.ecoloc.job=true` 找到目标容器，再用 `docker logs --follow` 查看日志。应用取消任务时会按容器名执行 `docker rm -f`。

### 宿主回退与 FreeSurfer OCI 镜像

工具镜像缺少 `sif_runtime` 或 Docker 探测失败时，后端回退至已安装的宿主 Apptainer。Windows 可用 `ECOLOC_WSL_DISTRO` 指定其所在的 WSL 发行版。若给出 WSL 发行版内的绝对 Linux 路径，后端先在该发行版解析路径。宿主 Apptainer 也须支持网络隔离和只读绑定。选择 FreeSurfer OCI 镜像时，可以用 `docker compose --profile freesurfer run --rm freesurfer` 手动检查命令，该 profile 同时只读挂载已导入的 SuperSynth checkpoint。

## Provider 配置与能力接口

各阶段依次检查显式配置、新版镜像或本机 SIF、已有 legacy 容器或镜像。新版工具镜像可独立提供 DICOM 与配准，FreeSurfer 独立提供皮层重建。旧的 `m2ftrans` 和 `neurodesktop` 仍使用各自的运行中容器，`eclare` 和 `vascular-extraction` 仍支持按任务启动。血管算法逐个选择，RORPO 可由 legacy 镜像提供。

- 配置名为 `ECOLOC_PROVIDER_<CAPABILITY>`，也可使用 `PipelineService(..., providers={...}, models=...)`。能力 ID 为 `dicom_inventory`、`dicom_convert`、`register`、`eclare`、`tumor_m2ftrans`、`vascular`、`supersynth`、`recon_all_clinical`。
- 显式值为 `tools[:IMAGE]`、`infer[:IMAGE]`、`freesurfer[:IMAGE]`、`sif[:PATH]`、`fsl-sif[:PATH]` 或 `legacy:名称`。显式 provider 不可用时将返回对应错误。使用 `ECOLOC_FREESURFER_IMAGE`、`ECOLOC_FREESURFER_SIF`、`ECOLOC_FSL_SIF` 可指定自动探测候选。
- `ECOLOC_PROVIDER_VASCULAR=tools,infer` 同时启用新版 CPU 与 GPU 血管方法，能力探测和任务执行均只使用这两张镜像。
- `PipelineService.capabilities()` 新增 `providers`，各能力返回 `available`、`reason` 和 `provider`。血管条目返回 `methods`，现有 `vascular_methods[]` 增加同一份 `provider` 信息。SIF provider 的 `runtime` 为 `docker` 或 `host`。Docker 模式的 `runtime_image` 和 `image_id` 指向工具镜像，`image` 为本地 SIF/SIMG 路径。病例 QC provenance 记录实际 provider 和 SIF 文件的 `image_digest`，血管方法在各自目录记录算法、参数和表面来源。

## 第三方源码和模型授权

| 组件 | 源码或二进制的许可 | 单独取得的模型或资源 |
| --- | --- | --- |
| dcm2niix、pydicom、SimpleITK | BSD-2-Clause、MIT、Apache-2.0 | 无。 [dcm2niix](https://github.com/rordenlab/dcm2niix) · [pydicom](https://github.com/pydicom/pydicom) · [SimpleITK](https://github.com/SimpleITK/SimpleITK) |
| RVX 和 SlicerExecutionModel | RVX BSD-2-Clause，SlicerExecutionModel 按源码许可，OOF 的 FFTW 依赖含 GPL 条款 | 无。 [RVX](https://github.com/R-Vessel-X/SlicerRVXVesselnessFilters) · [SlicerExecutionModel](https://github.com/Slicer/SlicerExecutionModel) · [FFTW](https://www.fftw.org/faq/section1.html) |
| M2FTrans | MIT | 上游发布的 BraTS2021 v1 80³ checkpoint。该 checkpoint 的再分发许可需向权利方确认。 [M2FTrans](https://github.com/Jun-Jie-Shi/M2FTrans) |
| BrainLes | Preprocessing Apache-2.0，BrainLes HD-BET 0.0.11 AGPL-3.0 | 五折参数记录为 CC BY 4.0。Atlas v2 发布记录为 CC BY 4.0，并保留各模板的来源与归属。 [BrainLes](https://github.com/BrainLesion/preprocessing) · [五折参数](https://zenodo.org/records/2540695) · [Atlas v2](https://zenodo.org/records/15927391) |
| MIC-DKFZ HD-BET | Apache-2.0 | Zenodo 的 `release_v1.5.0.zip` 用于上游 HD-BET v2，许可为 CC BY 4.0。 [权重发布](https://zenodo.org/records/14445620) · [HD-BET](https://github.com/MIC-DKFZ/HD-BET) |
| vesselFM | GPL-3.0。镜像以 MONAI 运行该模型的本地推理入口 | `vesselFM_all.pt` 使用 Open RAIL++-M，仅限研究和非商业使用，并受原训练数据条款约束。 [vesselFM](https://github.com/bwittmann/vesselFM#-license) · [模型](https://huggingface.co/bwittmann/vesselFM) |
| ECLARE | GPL-3.0 | 自监督超分，参数按输入病例训练。 [ECLARE](https://github.com/sremedios/ECLARE) |
| FreeSurfer / FSL | 分别按上游许可获取，FreeSurfer 需要个人许可证。FSL 商用须联系许可方 | SuperSynth 权重由用户按维护方条款从官方渠道获取。 [FreeSurfer](https://surfer.nmr.mgh.harvard.edu/fswiki/FreeSurferSoftwareLicense) · [SuperSynth](https://www.freesurfer.net/fswiki/SuperSynth) · [FSL](https://fsl.fmrib.ox.ac.uk/fsl/docs/license.html) |

发布自维护镜像时保留上游许可证、版权和对应版本源码的获取方式。ECLARE、BrainLes HD-BET 和 FFTW 等 GPL/AGPL 组件的对应源码须随分发提供。模型缓存、FreeSurfer 许可证和病例数据独立保存在宿主。
