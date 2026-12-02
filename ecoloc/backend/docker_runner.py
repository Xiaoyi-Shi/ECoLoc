"""Discover local Docker tools and prepare isolated processing commands."""

from contextlib import suppress
from functools import lru_cache
import json
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
from tempfile import TemporaryDirectory
from uuid import uuid4

from . import container_providers as providers
from .runtime_config import ENV_FIELDS, RuntimeConfig


EXECUTABLE = "/opt/conda/bin/python3"
M2FTRANS_IMAGE = "m2ftrans:brats2021-v1"
VASCULAR_IMAGE = "vascular-extraction:latest"
ECLARE_IMAGE = "eclare:1.0.1-cu124"
M2FTRANS_CHECKPOINT = "/weights/m2ftransv1_brats2021_80.pth"
M2FTRANS_PROBE = """
from pathlib import Path
import torch
from brainles_preprocessing.preprocessor import AtlasCentricPreprocessor
assert torch.cuda.is_available(), 'CUDA is unavailable'
assert 'brain_mask_native.nii.gz' in Path('/app/run.py').read_text(), 'Updated M2FTrans runner is missing'
assert Path('/weights/m2ftransv1_brats2021_80.pth').is_file(), 'Model checkpoint is missing'
assert Path('/tmp').is_dir()
print(torch.cuda.get_device_name(0))
"""
CONTAINER_ID = re.compile(r"[0-9a-f]{12,64}")
ISOLATED_JOB = re.compile(r"ecoloc-job-[0-9a-f]{12}-[0-9a-f]{32}")
ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
PROBE = "import pydicom, numpy, nibabel; print(pydicom.__version__)"
FSL_IMAGE = "/neurodesktop-storage/containers/fsl_6.0.7.23_20261013/fsl_6.0.7.23_20261013.simg"
FSL_COMMAND = ["/usr/local/bin/apptainer", "exec", "--cleanenv", FSL_IMAGE]
SUPERSYNTH_IMAGE = "/neurodesktop-storage/containers/freesurfer_8.2.0_20261019/freesurfer_8.2.0_20261019.simg"
SUPERSYNTH_MODELS = "/neurodesktop-storage/models/supersynth"
SUPERSYNTH_WEIGHT = "SuperSynth_August_2025.pth"
SYNTHSURF_WEIGHT = "synthsurf_v10_230420.h5"
DOCKER_SIF_PATH = "/run/ecoloc/image.sif"
SUPERSYNTH_COMMAND = ["/usr/local/bin/apptainer", "exec", "--cleanenv",
                      "--bind", f"{SUPERSYNTH_MODELS}:/opt/freesurfer-8.2.0/models:ro",
                      SUPERSYNTH_IMAGE, "mri_super_synth"]
RECON_CLINICAL_COMMAND = ["/usr/local/bin/apptainer", "exec", "--cleanenv", SUPERSYNTH_IMAGE, "recon-all-clinical.sh"]
CONTROL = """
import os, signal, subprocess, sys, threading

if os.read(0, 1) != b'1':
    sys.exit(130)
new_group = (dict(creationflags=subprocess.CREATE_NEW_PROCESS_GROUP) if os.name == 'nt'
             else dict(start_new_session=True))
with subprocess.Popen(sys.argv[1:], stdin=subprocess.DEVNULL, **new_group) as child:
    def watch():
        while os.read(0, 1024):
            pass
        if child.poll() is not None:
            return
        if os.name == 'nt':
            subprocess.run(['taskkill', '/PID', str(child.pid), '/T', '/F'], capture_output=True, timeout=5)
            return
        try:
            os.killpg(child.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    threading.Thread(target=watch, daemon=True).start()
    exit_code = child.wait()
    sys.exit(exit_code if exit_code >= 0 else 128 - exit_code)
"""
SHELL_CONTROL = r"""
test "$(dd bs=1 count=1 status=none)" = 1 || exit 130
setsid "$@" </dev/null &
child=$!
(cat >/dev/null; kill -KILL -- "-$child" 2>/dev/null) <&3 &
watcher=$!
wait "$child"
status=$?
kill "$watcher" 2>/dev/null
exit "$status"
"""
FS_SETUP = '. "$FREESURFER_HOME/SetUpFreeSurfer.sh" >/dev/null && exec "$@"'
REMOVE_STALE_DIRECTORIES = """
from pathlib import Path
import shutil, stat, sys, time

root, prefix, age, *job_ids = sys.argv[1:]
cutoff = time.time() - float(age)
interrupted = tuple(f'{prefix}{job_id}-' for job_id in job_ids)
for path in Path(root).iterdir():
    if not path.name.startswith(prefix):
        continue
    try:
        info = path.lstat()
        if stat.S_ISDIR(info.st_mode) and (path.name.startswith(interrupted) or info.st_mtime < cutoff):
            shutil.rmtree(path)
    except OSError:
        pass
"""


class DockerRunner:
    def __init__(self):
        self.clear_probe_cache()

    def clear_probe_cache(self):
        # Replace the cache so in-flight probes cannot repopulate it after refresh.
        self._cached_probe = lru_cache(maxsize=32)(lambda probe, *args: probe(*args))

    def _query(self, args, *, timeout=8):
        return self._query_command(["docker", *args], timeout=timeout)

    @staticmethod
    def _query_command(command, *, timeout=8):
        try:
            return subprocess.run(command, capture_output=True, check=True, text=True, encoding="utf-8",
                                  errors="replace", timeout=timeout).stdout.strip()
        except (OSError, subprocess.SubprocessError) as exc:
            if isinstance(exc, subprocess.CalledProcessError) and exc.stderr:
                raise ValueError(exc.stderr.strip()[-1000:]) from exc
            raise ValueError(f"无法访问 {command[0]}（{type(exc).__name__}）。") from exc

    def unified_provider(self, capability, kind, value, registry, *, runtime=None):
        supported = {"tools": providers.TOOLS_CAPABILITIES, "infer": providers.INFER_CAPABILITIES,
                     "freesurfer": providers.FS_CAPABILITIES, "sif": providers.FS_CAPABILITIES,
                     "fsl-sif": {"register"}}
        if capability not in supported.get(kind, ()):
            raise ValueError(f"{kind} does not provide {capability}.")
        provider = {"kind": kind, "device": "cuda" if kind == "infer" else "cpu"}
        if runtime is None:
            runtime = RuntimeConfig(models=registry.root)
        if kind in providers.SIF_KINDS:
            if not value:
                field = "freesurfer_sif" if kind == "sif" else "fsl_sif"
                value = runtime.value(field)
                if not value:
                    raise ValueError(f"请在运行环境设置或 {ENV_FIELDS[field]} 中指定本机 .sif/.simg 文件。")
            provider.update(wsl=runtime.value("wsl_distro"), fs_home=runtime.value("sif_freesurfer_home"))
            if value.startswith("/") and (prefix := self._wsl_prefix(provider)):
                provider["sif_path"] = value
                value = self._query_command([*prefix, "wslpath", "-w", value])
            provider["image"] = str(Path(value).expanduser().resolve())
            if not Path(provider["image"]).is_file():
                raise ValueError(f"Local Apptainer image is missing: {provider['image']}")
        else:
            defaults = {"tools": providers.TOOLS_IMAGE, "infer": providers.INFER_IMAGE, "freesurfer": providers.FS_IMAGE}
            provider["image"] = value or os.getenv(f"ECOLOC_{kind.upper()}_IMAGE", defaults[kind])
            provider["image_id"] = self._image_id(provider["image"])
        if capability in providers.FS_CAPABILITIES:
            provider["license"] = str(providers.required_license(runtime))
        if kind in providers.SIF_KINDS:
            bundled = self._probe_sif_provider(provider, capability)
        elif capability in providers.FS_CAPABILITIES:
            bundled = self._probe_freesurfer(provider, capability)
        else:
            bundled = {}
            report = self._cached_probe(self._unified_capabilities, provider["image_id"])
            if capability not in report["capabilities"]:
                raise ValueError(f"{provider['image']} does not advertise {capability}.")

        model_capability = "vesselfm" if capability == "vascular" and kind == "infer" else capability
        model_env, hashes = registry.bindings(model_capability)
        provider.update(model_env=model_env, model_sha256={**bundled, **hashes}, models_dir=str(registry.root))
        if kind == "infer":
            provider["device"] = self._cached_probe(self._cuda_device, provider["image_id"])
        if capability == "register":
            provider["algorithm"] = "FSL FLIRT" if kind == "fsl-sif" else "SimpleITK Mattes MI"
        if capability == "vascular":
            return {method: {**provider, "label": label, "available": True, "reason": ""}
                    for method, label in report["vascular_methods"].items()}
        return provider

    def _unified_capabilities(self, image_id):
        report = json.loads(self._query(
            ["run", "--rm", "--pull", "never", "--network", "none", image_id, "capabilities"], timeout=20,
        ))
        methods = report.get("vascular_methods", {}) if isinstance(report, dict) else {}
        if (not isinstance(report, dict) or report.get("contract_version") != 1
                or not isinstance(report.get("capabilities"), list)
                or not all(isinstance(value, str) for value in report["capabilities"])
                or not isinstance(methods, dict)
                or any(not re.fullmatch(r"[a-z][a-z0-9_-]*", method) or not isinstance(label, str)
                       for method, label in methods.items())):
            raise ValueError("Image does not implement ECoLoc container contract version 1.")
        return {**report, "vascular_methods": methods}

    def _cuda_device(self, image_id):
        return self._query(["run", "--rm", "--pull", "never", "--network", "none", "--gpus", "all",
                            image_id, "probe-cuda"], timeout=30)

    def _probe_sif_provider(self, provider, capability):
        def probe(candidate):
            if candidate["kind"] == "sif":
                return self._probe_freesurfer(candidate, capability)
            self._probe_sif(candidate, ["flirt", "-version"])
            return {}

        runtime_image = os.getenv("ECOLOC_TOOLS_IMAGE", providers.TOOLS_IMAGE)
        try:
            image_id = self._image_id(runtime_image)
            if providers.SIF_RUNTIME_CAPABILITY not in self._cached_probe(self._unified_capabilities, image_id)["capabilities"]:
                raise ValueError(f"{runtime_image} does not advertise {providers.SIF_RUNTIME_CAPABILITY}.")
            docker = {**provider, "runtime": "docker", "runtime_image": runtime_image, "image_id": image_id}
            bundled = probe(docker)
        except (ValueError, OSError) as docker_error:
            try:
                provider["runtime"] = "host"
                provider["sif_path"] = provider.get("sif_path") or self._sif_host_path(provider, provider["image"])
                return probe(provider)
            except (ValueError, OSError) as host_error:
                raise ValueError(f"Docker Apptainer: {docker_error}\nHost Apptainer: {host_error}") from host_error
        provider.update(docker)
        return bundled

    def _probe_sif(self, provider, args):
        mounts, env = [], {}
        if license_path := provider.get("license"):
            mounts.append((license_path, providers.FS_LICENSE_PATH, True))
            env["FS_LICENSE"] = providers.FS_LICENSE_PATH
        name = f"ecoloc-job-{uuid4().hex[:12]}-{uuid4().hex}"
        command = self._sif_command(provider, name, mounts, env, args)
        try:
            return self._query_command(command, timeout=30)
        except ValueError:
            if provider["runtime"] == "docker":
                with suppress(ValueError):
                    self.remove_isolated_job(name)
            raise

    def _probe_freesurfer(self, provider, capability):
        command = providers.FS_COMMANDS[capability]
        if capability == "recon_all_clinical":
            script = ('. "$FREESURFER_HOME/SetUpFreeSurfer.sh" >/dev/null && command -v "$1" >/dev/null '
                      f'&& sha256sum "$FREESURFER_HOME/models/{SYNTHSURF_WEIGHT}"')
            probe = ("-c", script, "ecoloc", command)
        else:
            probe = ("-c", FS_SETUP, "ecoloc", "which", command)
        if provider["kind"] == "sif":
            info = self._probe_sif(provider, ["bash", probe[0], 'test -s "$FS_LICENSE" && ' + probe[1], *probe[2:]])
        else:
            info = self._cached_probe(self._docker_freesurfer_probe, provider["image_id"], probe)
        if capability != "recon_all_clinical":
            return {}
        digest = info.split()[0] if info else ""
        if not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError(f"无法读取 FreeSurfer {SYNTHSURF_WEIGHT} 的 SHA-256。")
        return {"synthsurf": {SYNTHSURF_WEIGHT: digest}}

    def _docker_freesurfer_probe(self, image_id, probe):
        return self._query(["run", "--rm", "--pull", "never", "--network", "none", "--entrypoint", "bash",
                            image_id, *probe], timeout=30)

    @staticmethod
    def _wsl_prefix(provider):
        if os.name != "nt":
            return []
        return ["wsl.exe", *(["--distribution", provider["wsl"]] if provider.get("wsl") else []), "--exec"]

    def _sif_host_path(self, provider, path):
        path = str(Path(path).resolve())
        if prefix := self._wsl_prefix(provider):
            path = self._query_command([*prefix, "wslpath", "-a", "-u", path])
        if any(character in path for character in ",:\n\r"):
            raise ValueError(f"Path cannot be bound by Apptainer: {path}")
        return path

    def _sif_command(self, provider, name, mounts, env, args, *, controlled=False):
        nested = provider.get("runtime") == "docker"
        inner = ["exec", "--cleanenv", "--containall", "--net", "--network", "none"]
        if nested:
            # Force FUSE instead of a loop device. The tools base has no /etc/localtime.
            inner.extend(["--userns", "--no-mount", "/etc/localtime"])
            if home := env.get("HOME"):
                inner.extend(["--home", f"{home}:{home}", "--pwd", "/output"])
                env = {key: value for key, value in env.items() if key != "HOME"}
        if provider["kind"] == "sif":
            inner.extend(["--env", f"FREESURFER_HOME={provider['fs_home']}"])
        for source, target, readonly in mounts:
            path = target if nested else self._sif_host_path(provider, source)
            inner.extend(["--bind", f"{path}:{target}:{'ro' if readonly else 'rw'}"])
        for key, value in env.items():
            inner.extend(["--env", f"{key}={value}"])
        if not nested:
            if controlled:
                args = ["bash", "-c", "exec 3<&0\n" + SHELL_CONTROL, "ecoloc", *args]
            path = provider.get("sif_path") or self._sif_host_path(provider, provider["image"])
            return [*self._wsl_prefix(provider), "apptainer", *inner, path, *args]

        command = self._isolated_docker_prefix(name, controlled)
        command.extend(["--device", "/dev/fuse", "--cap-add", "SYS_ADMIN", "--security-opt", "apparmor=unconfined"])
        command.extend(self._bind(provider["image"], DOCKER_SIF_PATH, True))
        for source, target, readonly in mounts:
            command.extend(self._bind(source, target, readonly))
        if any(target == "/output" for _, target, _ in mounts):
            command.extend(["--workdir", "/output"])
        identity = "0:0" if os.name == "nt" else f"{os.getuid()}:{os.getgid()}"
        return [*command, provider["image_id"], *(["--controlled"] if controlled else []),
                "sif-exec", identity, *inner, DOCKER_SIF_PATH, *args]

    @staticmethod
    def _bind(source, target, readonly):
        fields = [f"source={Path(source).resolve()}", f"target={target}"]
        quoted = ['"' + field.replace('"', '""') + '"' for field in fields]
        return ["--mount", ",".join(["type=bind", *quoted, *(["readonly"] if readonly else [])])]

    @staticmethod
    def _isolated_docker_prefix(name, controlled):
        return ["docker", "run", "--rm", "--init", "--pull", "never", "--network", "none",
                "--label", "org.ecoloc.job=true", "--name", name, *(["-i"] if controlled else [])]

    def isolated_command(self, provider, name, inputs, output, args, *, controlled=True):
        """Run a pinned worker with only this task's inputs, outputs and model files."""
        output = Path(output).resolve()
        (output / ".tmp").mkdir(exist_ok=True)
        # CPU jobs and self-supervised ECLARE use an empty read-only models directory.
        models = Path(provider["models_dir"]) if provider["model_env"] else output / ".tmp/.empty-models"
        if not provider["model_env"]:
            models.mkdir(exist_ok=True)
        mounts = [(inputs, "/input", True), (output, "/output", False), (models, "/models", True)]
        env = {"TMPDIR": "/output/.tmp", "TEMP": "/output/.tmp", "TMP": "/output/.tmp",
               "HOME": "/output/.tmp", **provider["model_env"]}
        kind = provider["kind"]
        if kind in ("freesurfer", "sif"):
            fs_models = provider["fs_home"].rstrip("/") + "/models" if kind == "sif" else providers.FS_MODELS_PATH
            mounts.append((provider["license"], providers.FS_LICENSE_PATH, True))
            env["FS_LICENSE"] = providers.FS_LICENSE_PATH
            if model := provider["model_env"].get("ECOLOC_SUPERSYNTH_CHECKPOINT"):
                relative = PurePosixPath(model).relative_to("/models")
                mounts.append((models.joinpath(*relative.parts), f"{fs_models}/{relative.name}", True))
            args = ["bash", "-c", FS_SETUP, "ecoloc", *args]
        if kind in providers.SIF_KINDS:
            return self._sif_command(provider, name, mounts, env, args, controlled=controlled)
        if kind == "freesurfer" and controlled:
            args = ["bash", "-c", "exec 3<&0\n" + SHELL_CONTROL, "ecoloc", *args]

        command = [*self._isolated_docker_prefix(name, controlled), "--workdir", "/output"]
        if os.name != "nt":
            command.extend(["--user", f"{os.getuid()}:{os.getgid()}"])
        if kind == "infer":
            command.extend(["--gpus", "all", "--shm-size", "4g"])
        for source, target, readonly in mounts:
            command.extend(self._bind(source, target, readonly))
        for key, value in env.items():
            command.extend(["--env", f"{key}={value}"])
        if kind == "freesurfer":
            return [*command, "--entrypoint", args[0], provider["image_id"], *args[1:]]
        return [*command, provider["image_id"], *(["--controlled"] if controlled else []), *args]

    def read_unified_dicom(self, provider, path, *, patient_only=False):
        # Import lazily because inventory also supports runners without Docker.
        from .input_inventory import _stage_dicom_source

        with TemporaryDirectory(prefix="ecoloc-inventory-") as temporary:
            work = Path(temporary)
            inputs, output = work / "input", work / "output"
            inputs.mkdir()
            output.mkdir()
            _stage_dicom_source(path, inputs, patient_only=patient_only)
            name = f"ecoloc-job-{uuid4().hex[:12]}-{uuid4().hex}"
            try:
                self._query(self.isolated_command(provider, name, inputs, output, ["dicom-inventory"],
                                                  controlled=False)[1:], timeout=120)
                return json.loads((output / "inventory.json").read_text(encoding="utf-8"))
            finally:
                with suppress(ValueError):
                    self.remove_isolated_job(name)

    def remove_isolated_job(self, name):
        if not ISOLATED_JOB.fullmatch(name):
            raise ValueError("无效的任务容器名。")
        self._remove_job_container(name)

    def legacy_image_id(self, container):
        return self._query(["inspect", "--format", "{{.Image}}", container["id"]])

    def vascular_image_id(self):
        return self._image_id(VASCULAR_IMAGE)

    def eclare_image_id(self) -> str:
        return self._image_id(ECLARE_IMAGE)

    def _image_id(self, image):
        try:
            image_id = self._query(["image", "inspect", "--format", "{{.Id}}", image])
        except ValueError as exc:
            raise ValueError(f"本机缺少可用镜像 {image}。{exc}") from exc
        if not re.fullmatch(r"sha256:[0-9a-f]{64}", image_id):
            raise ValueError(f"无法读取 {image} 的镜像 ID。")
        return image_id

    def _vascular_methods(self, image_id):
        methods = json.loads(self._query(
            ["run", "--rm", "--pull", "never", "--network", "none", image_id, "capabilities"], timeout=20,
        ))
        if not isinstance(methods, dict) or any(
            not re.fullmatch(r"[a-z][a-z0-9_-]*", method) or not isinstance(label, str)
            for method, label in methods.items()
        ):
            raise ValueError("血管提取镜像报告的算法清单无效。")
        return tuple(methods.items())

    def vascular_capabilities(self):
        image_id = self.vascular_image_id()
        return [{"id": method, "label": label, "available": True, "reason": "", "image_id": image_id}
                for method, label in self._cached_probe(self._vascular_methods, image_id)]

    @staticmethod
    def vascular_command(image_id, name, method, t1ce, brain, tumor, output, threads):
        command = ["docker", "run", "--rm", "-i", "--init", "--pull", "never", "--network", "none",
                   "--shm-size", "2g", "--name", name, "--entrypoint", EXECUTABLE]
        if method == "vesselfm":
            command.extend(["--gpus", "all"])
        args = ["extract", "--method", method, "--t1ce", "/t1ce.nii.gz", "--brain", "/brain.nii.gz",
                "--output", "/output", "--threads", str(threads)]
        for source, destination, read_only in (
            (t1ce, "/t1ce.nii.gz", True), (brain, "/brain.nii.gz", True),
            (tumor, "/tumor.nii.gz", True), (output, "/output", False),
        ):
            if source is not None:
                # Quote the complete source field for Docker's CSV mount parser.
                mount = f'type=bind,"source={Path(source).resolve()}",target={destination}'
                command.extend(["--mount", f"{mount},readonly" if read_only else mount])
        if tumor is not None:
            args.extend(["--tumor", "/tumor.nii.gz"])
        return [*command, image_id, "-c", CONTROL, EXECUTABLE, "/opt/vascular/run.py", *args]

    def remove_vascular_job(self, name):
        if not re.fullmatch(r"ecoloc-vascular-[0-9a-f]{32}", name):
            raise ValueError("无效的血管任务容器名。")
        self._remove_job_container(name)

    @staticmethod
    def eclare_command(image_id, name, input_file, output_dir, *, gpu_id=0):
        remote = f"/input/{Path(input_file).name}"
        command = ["docker", "run", "--rm", "-i", "--init", "--pull", "never", "--network", "none",
                   "--shm-size", "4g", "--gpus", "all", "--name", name, "--entrypoint", EXECUTABLE]
        for source, destination, readonly in ((input_file, remote, ",readonly"), (output_dir, "/output", "")):
            source_field = str(Path(source).resolve()).replace('"', '""')
            target_field = f"target={destination}"
            if any(character in destination for character in ',\n\r"'):
                target_field = '"' + target_field.replace('"', '""') + '"'
            command.extend(["--mount", f'type=bind,"source={source_field}",{target_field}{readonly}'])
        for key in ("TMPDIR", "TEMP", "TMP"):
            command.extend(["-e", f"{key}=/output/.tmp"])
        return [*command, image_id, "-c", CONTROL, "/opt/conda/bin/run-eclare",
                "--in-fpath", remote, "--out-dir", "/output", "--gpu-id", str(gpu_id)]

    def remove_eclare_job(self, name):
        if not re.fullmatch(r"ecoloc-eclare-[0-9a-f]{32}", name):
            raise ValueError("无效的 ECLARE 任务容器名。")
        self._remove_job_container(name)

    def _remove_job_container(self, name):
        try:
            self._query(["rm", "-f", name], timeout=12)
        except ValueError as exc:
            if "No such container" not in str(exc):
                raise

    def cleanup_stale_artifacts(self, interrupted_job_ids=(), *, stale_age_seconds=3600):
        try:
            rows = self._query(["ps", "-a", "--no-trunc", "--format", "{{json .}}"], timeout=2)
        except ValueError:
            return

        job_ids = tuple(interrupted_job_ids)
        for line in rows.splitlines():
            with suppress(ValueError, OSError, KeyError, TypeError, AttributeError):
                item = json.loads(line)
                container_id = item["ID"]
                if not CONTAINER_ID.fullmatch(container_id):
                    continue
                name = item["Names"]
                if ISOLATED_JOB.fullmatch(name) and name.split("-")[2] in job_ids:
                    self._remove_job_container(name)
                elif item["State"] in {"exited", "dead", "created"} and (
                    ISOLATED_JOB.fullmatch(name) or name.startswith(("ecoloc-vascular-", "ecoloc-eclare-"))
                ):
                    # Docker rejects a non-forced removal if the container has since started.
                    self._query(["rm", container_id], timeout=2)
                elif item["State"] == "running":
                    if item["Image"] == M2FTRANS_IMAGE:
                        root, prefix, interrupted = "/tmp", "ecoloc-", ()
                    elif item["Image"].startswith("vnmd/neurodesktop:"):
                        mounts = json.loads(self._query(["inspect", "--format", "{{json .Mounts}}", container_id],
                                                        timeout=2))
                        if self.scratch_root({"mounts": [mount for mount in mounts if mount["Type"] == "bind"]}) is None:
                            continue
                        root, prefix, interrupted = "/neurodesktop-storage", ".ecoloc-", job_ids
                    else:
                        continue
                    self._query(["exec", container_id, EXECUTABLE, "-c", REMOVE_STALE_DIRECTORIES,
                                 root, prefix, str(stale_age_seconds), *interrupted], timeout=2)

    def containers(self):
        rows = self._query(["ps", "-a", "--no-trunc", "--format", "{{json .}}"])
        containers = []
        for line in rows.splitlines():
            item = json.loads(line)
            if not CONTAINER_ID.fullmatch(item["ID"]):
                continue
            spec = {"id": item["ID"], "name": item["Names"], "image": item["Image"],
                    "state": item["State"], "status": item["Status"], "running": item["State"] == "running",
                    "dicom_available": False, "flirt_available": False, "dcm2niix_available": False,
                    "recon_all_clinical_available": False, "mounts": []}
            if spec["running"] and spec["image"].startswith("vnmd/neurodesktop:"):
                try:
                    details = json.loads(self._query(["inspect", "--format", "{{json .Mounts}}", spec["id"]]))
                    spec["mounts"] = [detail for detail in details if detail["Type"] == "bind"]
                except ValueError as exc:
                    spec["dicom_reason"] = str(exc)
                if self.scratch_root(spec) is not None:
                    with suppress(ValueError):
                        output = self._query(["exec", spec["id"], *RECON_CLINICAL_COMMAND[:-1],
                                              "which", RECON_CLINICAL_COMMAND[-1]])
                        spec["recon_all_clinical_available"] = bool(output)
                    try:
                        self._query(["exec", spec["id"], "test", "-s", f"{SUPERSYNTH_MODELS}/{SUPERSYNTH_WEIGHT}"])
                        output = self._query(["exec", spec["id"], *SUPERSYNTH_COMMAND, "--help"])
                        spec["supersynth_available"] = "--mode" in output and "--device" in output
                    except ValueError:
                        spec["supersynth_available"] = False
                try:
                    spec["pydicom_version"] = self._query(["exec", spec["id"], EXECUTABLE, "-c", PROBE])
                    spec["dicom_available"] = bool(spec["mounts"])
                except ValueError as exc:
                    spec["dicom_reason"] = str(exc)
                if self.scratch_root(spec) is not None:
                    with suppress(ValueError):
                        spec["flirt_version"] = self._query(["exec", spec["id"], *FSL_COMMAND, "flirt", "-version"])
                        spec["flirt_available"] = True
                    with suppress(ValueError):
                        output = self._query(["exec", spec["id"], *FSL_COMMAND, "dcm2niix", "-h"])
                        spec["dcm2niix_available"] = spec["dicom_available"] and "dcm2niiX version" in output
                        spec["dcm2niix_version"] = output.splitlines()[0] if output else ""
            if spec["running"] and spec["image"] == M2FTRANS_IMAGE:
                try:
                    spec["m2ftrans_gpu"] = self._query(["exec", spec["id"], EXECUTABLE, "-c", M2FTRANS_PROBE], timeout=20)
                    spec["m2ftrans_available"] = True
                except ValueError as exc:
                    spec["m2ftrans_available"] = False
                    spec["m2ftrans_reason"] = str(exc)
            containers.append(spec)
        return containers

    @staticmethod
    def _host_root(mount):
        source = mount["Source"].replace("\\", "/")
        windows_mount = re.fullmatch(r"/run/desktop/mnt/host/([a-zA-Z])(/.*)", source)
        return Path(f"{windows_mount[1]}:{windows_mount[2]}" if windows_mount else source)

    @classmethod
    def scratch_root(cls, container):
        for mount in container["mounts"]:
            root = cls._host_root(mount)
            if mount["Destination"] == "/neurodesktop-storage" and mount["RW"] and root.is_absolute() and root.is_dir():
                return root.resolve()
        return None

    @classmethod
    def mapped_path(cls, container, host_path):
        paths = []
        for mount in container["mounts"]:
            root = cls._host_root(mount)
            destination = PurePosixPath(mount["Destination"])
            if (destination.is_absolute() and ".." not in destination.parts and root.is_absolute()
                    and host_path.is_relative_to(root)):
                relative = host_path.relative_to(root)
                paths.append((len(root.parts), str(destination.joinpath(*relative.parts))))
        return max(paths)[1] if paths else None

    def read_dicom(self, container, script, path):
        return json.loads(self._query(
            ["exec", container["id"], EXECUTABLE, "-c", script, "inventory", path], timeout=120,
        ))

    @staticmethod
    def command(container, args, *, env: dict[str, str] | None = None):
        if not CONTAINER_ID.fullmatch(container["id"]) or not container["running"]:
            raise ValueError("操作需在已运行的已探测容器中执行。")
        command = ["docker", "exec", "-i"]
        for name, value in (env or {}).items():
            if not isinstance(name, str) or not ENV_NAME.fullmatch(name):
                raise ValueError("无效的 Docker 环境变量名。")
            if not isinstance(value, str) or "\0" in value:
                raise ValueError("无效的 Docker 环境变量值。")
            command.extend(["-e", f"{name}={value}"])
        return [*command, container["id"], EXECUTABLE, "-c", CONTROL, *map(str, args)]

    def remove_m2ftrans_job(self, container, directory):
        if not CONTAINER_ID.fullmatch(container["id"]) or not re.fullmatch(r"/tmp/ecoloc-[0-9a-f]{32}", directory):
            raise ValueError("无效的 M2FTrans 暂存目录。")
        self._query(["exec", container["id"], EXECUTABLE, "-c",
                     "import os, shutil, sys\nif os.path.lexists(sys.argv[1]):\n    shutil.rmtree(sys.argv[1])", directory])

    @staticmethod
    def _apptainer_scratch(directory):
        return ["--bind", f"{directory}:{directory}:rw", "--env", f"TMPDIR={directory}",
                "--env", f"TEMP={directory}", "--env", f"TMP={directory}"]

    @classmethod
    def fsl_command(cls, container, scratch, args):
        directory = cls.mapped_path(container, scratch)
        if directory is None or ":" in directory or "," in directory:
            raise ValueError("FSL 处理目录无法安全映射到既有容器。")
        return cls.command(container, [*FSL_COMMAND[:-1], *cls._apptainer_scratch(directory), FSL_IMAGE, *args])

    @classmethod
    def supersynth_command(cls, container, scratch, args):
        directory = cls.mapped_path(container, scratch)
        if directory is None or ":" in directory or "," in directory:
            raise ValueError("SuperSynth 处理目录无法映射到 Neurodesktop。")
        return cls.command(container, [*SUPERSYNTH_COMMAND[:-2], *cls._apptainer_scratch(directory),
                                       *SUPERSYNTH_COMMAND[-2:], *args])

    @classmethod
    def recon_clinical_command(cls, container, scratch, input_file, subjects_dir, subject_id, threads):
        directory, remote_input, remote_subjects = (
            cls.mapped_path(container, path) for path in (scratch, input_file, subjects_dir)
        )
        if not all((directory, remote_input, remote_subjects)) or ":" in directory or "," in directory:
            raise ValueError("FreeSurfer 处理目录无法安全映射到既有容器。")
        return cls.command(container, [*RECON_CLINICAL_COMMAND[:-2], *cls._apptainer_scratch(directory),
                                       *RECON_CLINICAL_COMMAND[-2:], "-i", remote_input, "-subjid", subject_id,
                                       "-sdir", remote_subjects, "-threads", str(threads)])

    @classmethod
    def synthseg_command(cls, container, scratch, input_file, output_file, threads):
        directory, remote_input, remote_output = (
            cls.mapped_path(container, path) for path in (scratch, input_file, output_file)
        )
        if not all((directory, remote_input, remote_output)) or ":" in directory or "," in directory:
            raise ValueError("FreeSurfer 处理目录无法安全映射到既有容器。")
        return cls.command(container, [*RECON_CLINICAL_COMMAND[:-2], *cls._apptainer_scratch(directory),
                                       SUPERSYNTH_IMAGE, "mri_synthseg", "--i", remote_input, "--o", remote_output,
                                       "--threads", str(threads), "--robust"])
