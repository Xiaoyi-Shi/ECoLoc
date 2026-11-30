# ECoLoc 容器

| 镜像 | 能力 |
| --- | --- |
| `ecoloc-tools` | DICOM 盘点和转换、SimpleITK 刚性和仿射配准、六种 RVX CPU 血管滤波、本地 SIF/SIMG 的 Apptainer 运行环境 |
| `ecoloc-infer` | M2FTrans 与 BrainLes、vesselFM、ECLARE，共用 CUDA 12.4、cuDNN 9 和 Torch 2.5.1 |
| `freesurfer/freesurfer:8.2.0` | 可选的 SuperSynth 和临床皮层重建。需要用户提供 FreeSurfer 许可证 |

ECoLoc 后端启动一次性任务，使用只读 `/input`、`/models` 和可写 `/output`。任务关闭外部网络并固定到已探测的本地镜像 ID。血管 VTP 由宿主从原生网格掩膜生成。两阶段预处理继续经过定稿影像和人工 QC，再生成脑掩膜、肿瘤、血管和皮层资产。

## 拉取或构建镜像

在仓库根目录的 PowerShell 中拉取预构建镜像，并在同一会话启动 ECoLoc。可以将 `latest` 换成发布标签，或将变量设为已拉取的 `镜像名@sha256:摘要`。

```powershell
docker pull ghcr.io/xiaoyi-shi/ecoloc-tools:latest
docker pull ghcr.io/xiaoyi-shi/ecoloc-infer:latest
$env:ECOLOC_TOOLS_IMAGE = 'ghcr.io/xiaoyi-shi/ecoloc-tools:latest'
$env:ECOLOC_INFER_IMAGE = 'ghcr.io/xiaoyi-shi/ecoloc-infer:latest'
```

也可在未设置上述镜像变量的 PowerShell 会话本地构建，默认标签为 `ecoloc-tools:latest` 和 `ecoloc-infer:latest`。GPU profile 需要 Docker 的 NVIDIA GPU 支持和支持 `gpus` 字段的 Compose 版本。

```powershell
docker compose config --quiet
docker compose --profile gpu --profile freesurfer config --quiet
docker compose build tools
docker compose --profile gpu build infer-gpu
```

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

`ecoloc-models` 是宿主目录，也是 Compose 的只读绑定卷。CLI、宿主调度器和 Compose 都读取 `ECOLOC_MODELS_DIR`，默认使用仓库根目录下的 `ecoloc-models`。完整的下载与导入命令见 [项目 README](../README.md)。CLI JSON 包含每个模型的文件名、SHA-256、状态、来源、许可证和容器内路径。

```powershell
pixi run --locked --no-install python -m ecoloc.backend.model_registry status
pixi run --locked --no-install python -m ecoloc.backend.model_registry verify --capability tumor_m2ftrans
pixi run --locked --no-install python -m ecoloc.backend.model_registry import mic-dkfz-hd-bet ./ecoloc-models/downloads/release_v1.5.0.zip
```

原生 MIC-DKFZ HD-BET 快速导入可直接导入官方 ZIP。CLI 校验压缩包和模型文件，安装原生 HD-BET 后会自动使用已校验的缓存。两阶段流程使用项目 README 中的 BrainLes 五折参数。可使用 `--root <目录>` 覆盖 CLI 缓存路径。导入和校验可离线执行，缺失或不匹配的模型会在能力诊断中显示原因。

## FreeSurfer 和 Apptainer

从 FreeSurfer 注册页面取得自己的 `license.txt`，并设置宿主路径。后端将许可证只读挂载至 `/run/secrets/freesurfer-license`。`recon_all_clinical` 使用 FreeSurfer 镜像内置的 SynthSurf 权重，`supersynth` 还需要按前文导入 SuperSynth checkpoint。 [FreeSurfer 注册](https://surfer.nmr.mgh.harvard.edu/registration.html)

### 在 Docker Desktop 中运行本地 SIF/SIMG

拉取或构建 `ecoloc-tools` 后，在 `/preprocess` →「环境配置」中填写本地镜像和许可证的绝对路径。也可在启动 ECoLoc 的 PowerShell 会话中设置 `ECOLOC_FREESURFER_SIF`、`FS_LICENSE` 和 `ECOLOC_SIF_FREESURFER_HOME`。Windows 路径可由 Docker Desktop 挂载，Apptainer 1.5.5 随 `ecoloc-tools` 提供。

工具镜像通过 contract v1 的 `sif_runtime` 声明支持。后端先在固定到镜像 ID 的 `ecoloc-tools` 中探测实际 SIF，成功后将同一运行环境用于任务。仅 SIF/SIMG 容器附加 `--device /dev/fuse --cap-add SYS_ADMIN --security-opt apparmor=unconfined`。外层 Docker 使用 `--network none`，内层 Apptainer 使用 `exec --cleanenv --containall --net --network none --userns`。SIF、病例输入、模型和许可证均只读挂载，任务结果写入 `/output`。FSL SIF 需将 `flirt` 放在容器的 PATH 上。 [Apptainer 网络选项](https://apptainer.org/docs/user/latest/networking.html)

运行中的 `ecoloc-job-*` 容器可在 Docker Desktop 查看 CPU、内存和日志。也可用 `docker ps --filter label=org.ecoloc.job=true` 找到目标容器，再用 `docker logs --follow` 查看日志。应用取消任务时会按容器名执行 `docker rm -f`。

### 宿主回退与 FreeSurfer OCI 镜像

工具镜像缺少 `sif_runtime` 或 Docker 探测失败时，后端回退至已安装的宿主 Apptainer。Windows 可用 `ECOLOC_WSL_DISTRO` 指定其所在的 WSL 发行版。若给出 WSL 发行版内的绝对 Linux 路径，后端先在该发行版解析路径。宿主 Apptainer 也须支持网络隔离和只读绑定。选择 FreeSurfer OCI 镜像时，用 `docker compose --profile freesurfer pull freesurfer` 拉取。设置 `FS_LICENSE` 并准备输入目录和 SuperSynth checkpoint 后，可用 `docker compose --profile freesurfer run --rm freesurfer` 手动检查。

## Provider 配置与能力接口

各阶段依次检查显式配置、新版镜像或本机 SIF、已有 legacy 容器或镜像。新版工具镜像可独立提供 DICOM 与配准，FreeSurfer 独立提供皮层重建。旧的 `m2ftrans` 和 `neurodesktop` 仍使用各自的运行中容器，`eclare` 和 `vascular-extraction` 仍支持按任务启动。血管算法逐个选择，RORPO 可由 legacy 镜像提供。

- 配置名为 `ECOLOC_PROVIDER_<CAPABILITY>`，也可使用 `PipelineService(..., providers={...}, models=...)`。能力 ID 为 `dicom_inventory`、`dicom_convert`、`register`、`eclare`、`tumor_m2ftrans`、`vascular`、`supersynth`、`recon_all_clinical`。
- 显式值为 `tools[:IMAGE]`、`infer[:IMAGE]`、`freesurfer[:IMAGE]`、`sif[:PATH]`、`fsl-sif[:PATH]` 或 `legacy:名称`。显式 provider 不可用时将返回对应错误。使用 `ECOLOC_FREESURFER_IMAGE`、`ECOLOC_FREESURFER_SIF`、`ECOLOC_FSL_SIF` 可指定自动探测候选。
- `ECOLOC_PROVIDER_VASCULAR=tools,infer` 同时启用新版 CPU 与 GPU 血管方法，能力探测和任务执行均只使用这两张镜像。
- `PipelineService.capabilities()` 新增 `providers`，各能力返回 `available`、`reason` 和 `provider`。血管条目返回 `methods`，现有 `vascular_methods[]` 增加同一份 `provider` 信息。SIF provider 的 `runtime` 为 `docker` 或 `host`。Docker 模式的 `runtime_image` 和 `image_id` 指向工具镜像，`image` 为本地 SIF/SIMG 路径。病例 QC provenance 记录实际 provider 和 SIF 文件的 `image_digest`，血管方法在各自目录记录算法、参数和表面来源。

## GHCR 发布

在 GitHub Actions 的 **Publish containers** 工作流里手动选择 `all`、`tools` 或 `infer`，标签默认 `latest`。推送 `v*` Git 标签时同时发布两张镜像，镜像标签与 Git 标签相同。`latest` 由手动发布更新。两种触发方式都使用工作流自带的 `GITHUB_TOKEN`。 [发布工作流](../.github/workflows/publish-containers.yml)

GHCR 首次发布的包默认为私有。要启用匿名拉取，仓库维护者需在每个包的 **Package settings → Change visibility** 中设为 **Public**。OCI 源码标签将包关联到仓库，镜像描述和提交 SHA 可通过 `docker image inspect` 查看。 [GitHub Container Registry](https://docs.github.com/en/packages/working-with-a-github-packages-registry/working-with-the-container-registry)

## 第三方源码和模型授权

ECoLoc 自有代码与文档采用 [MIT License](../LICENSE)。镜像中的组件和须单独下载的模型分别适用下列条款。

| 组件 | 源码或二进制的许可 | 单独取得的模型或资源 |
| --- | --- | --- |
| dcm2niix、pydicom、SimpleITK | BSD-2-Clause、MIT、Apache-2.0 | 无。 [dcm2niix](https://github.com/rordenlab/dcm2niix) · [pydicom](https://github.com/pydicom/pydicom) · [SimpleITK](https://github.com/SimpleITK/SimpleITK) |
| RVX 和 SlicerExecutionModel | RVX BSD-2-Clause，SlicerExecutionModel 按源码许可，OOF 的 FFTW 依赖含 GPL 条款 | 无。 [RVX](https://github.com/R-Vessel-X/SlicerRVXVesselnessFilters) · [SlicerExecutionModel](https://github.com/Slicer/SlicerExecutionModel) · [FFTW](https://www.fftw.org/faq/section1.html) |
| M2FTrans | MIT | 上游发布的 BraTS2021 v1 80³ checkpoint。该 checkpoint 的再分发许可需向权利方确认。 [M2FTrans](https://github.com/Jun-Jie-Shi/M2FTrans) |
| BrainLes | Preprocessing Apache-2.0，BrainLes HD-BET 0.0.11 AGPL-3.0 | 五折参数记录为 CC BY 4.0。Atlas v2 发布记录为 CC BY 4.0，并保留各模板的来源与归属。 [BrainLes](https://github.com/BrainLesion/preprocessing) · [五折参数](https://zenodo.org/records/2540695) · [Atlas v2](https://zenodo.org/records/15927391) |
| MIC-DKFZ HD-BET | Apache-2.0 | Zenodo 的 `release_v1.5.0.zip` 用于上游 HD-BET v2，许可为 CC BY 4.0。 [权重发布](https://zenodo.org/records/14445620) · [HD-BET](https://github.com/MIC-DKFZ/HD-BET) |
| vesselFM | GPL-3.0。镜像以 MONAI 运行该模型的本地推理入口 | `vesselFM_all.pt` 使用 Open RAIL++-M，仅限研究和非商业使用，并受原训练数据条款约束。 [vesselFM](https://github.com/bwittmann/vesselFM#-license) · [模型](https://huggingface.co/bwittmann/vesselFM) |
| ECLARE | GPL-3.0 | 自监督超分，参数按输入病例训练。 [ECLARE](https://github.com/sremedios/ECLARE) |
| Apptainer | BSD-3-Clause、LBNL-BSD，组件另有各自条款 | 无。 [Apptainer](https://github.com/apptainer/apptainer) |
| FreeSurfer / FSL | 分别按上游许可获取，FreeSurfer 需要个人许可证。FSL 商用须联系许可方 | SuperSynth 权重由用户按维护方条款从官方渠道获取。 [FreeSurfer](https://surfer.nmr.mgh.harvard.edu/fswiki/FreeSurferSoftwareLicense) · [SuperSynth](https://www.freesurfer.net/fswiki/SuperSynth) · [FSL](https://fsl.fmrib.ox.ac.uk/fsl/docs/license.html) |

### 获取镜像的对应源码

GHCR 镜像将下列对应源码随镜像分发。源码、构建文件和许可证随镜像摘要固定，`org.opencontainers.image.revision` 对应本仓库的构建提交。

| 镜像 | 随镜像提供的源码 |
| --- | --- |
| `ecoloc-tools` | `/opt/sources/fftw3/` 含与安装的 Ubuntu FFTW 二进制版本一致的 `.dsc`、原始源码及 Debian/Ubuntu 打包文件。`/opt/sources/rvx/` 和 `/opt/sources/slicer-execution-model/` 含构建 RVX 所用的固定版本源码。 |
| `ecoloc-infer` | `/opt/third-party/eclare/` 含运行中的 ECLARE 版本和许可证。`/opt/sources/` 含 BrainLes HD-BET 0.0.11 的原始源码分发包和用于本地推理适配的固定版本 vesselFM 源码。`/opt/M2FTrans/` 含 M2FTrans 源码。 |
| 两张镜像 | `/opt/sources/ecoloc/` 含对应的 Dockerfile 和构建输入，`/opt/ecoloc/` 含 worker 源码，`/opt/licenses/` 含 ECoLoc MIT 声明与随构建复制的上游许可证。 |

拉取所用标签或摘要后，可从容器复制源码，无需启动容器。下面以工具镜像为例：

```powershell
$image = 'ghcr.io/xiaoyi-shi/ecoloc-tools:latest'
$container = docker create $image
docker cp "${container}:/opt/sources" ./ecoloc-tools-sources
docker cp "${container}:/opt/licenses" ./ecoloc-tools-licenses
docker rm $container
```

提取推理镜像的 ECLARE 源码时，从对应容器复制 `/opt/third-party/eclare`。Ubuntu 软件包的版权和许可证位于镜像的 `/usr/share/doc/<包名>/copyright`。用 `docker run --rm --entrypoint dpkg-query $image -W '-f=${binary:Package}\t${source:Package}\t${source:Version}\n'` 查到准确的源包名称及版本，再从 Ubuntu 或包所属的 PPA 下载对应版本的 `.dsc` 和源码归档。 [Ubuntu 源包获取方法](https://documentation.ubuntu.com/project/contributors/setup/get-the-source-of-a-package/)

推理镜像继承的 Conda 包在 `/opt/conda/conda-meta/` 保留渠道、版本及构建号。可用这些信息在原渠道获取同一构建的包和其中的 `info/recipe/`，按配方的源码地址和哈希取得对应源码及补丁。维护者重新发布时需继续保留对应源码及版权声明，并确保可从这些渠道获取镜像所用版本。模型缓存、FreeSurfer 许可证和病例数据保留在宿主。
