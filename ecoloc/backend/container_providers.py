"""Select independently probed container workers for each pipeline capability."""

import os
from pathlib import Path

from .model_registry import ModelRegistry
from .runtime_config import RuntimeConfig, path_exists


TOOLS_IMAGE = "ecoloc-tools:latest"
INFER_IMAGE = "ecoloc-infer:latest"
FS_IMAGE = "freesurfer/freesurfer:8.2.0"
FS_LICENSE_PATH = "/run/secrets/freesurfer-license"
FS_MODELS_PATH = "/usr/local/freesurfer/8.2.0-1/models"
SIF_KINDS = {"sif", "fsl-sif"}
SIF_RUNTIME_CAPABILITY = "sif_runtime"
LEGACY_FLAGS = {
    "dicom_inventory": "dicom_available", "dicom_convert": "dcm2niix_available", "register": "flirt_available",
    "tumor_m2ftrans": "m2ftrans_available", "supersynth": "supersynth_available",
    "recon_all_clinical": "recon_all_clinical_available",
}
CAPABILITIES = (*LEGACY_FLAGS, "eclare", "vascular")
TOOLS_CAPABILITIES = {"dicom_inventory", "dicom_convert", "register", "vascular"}
FS_CAPABILITIES = {"supersynth", "recon_all_clinical"}
FS_COMMANDS = {"supersynth": "mri_super_synth", "recon_all_clinical": "recon-all-clinical.sh"}
INFER_CAPABILITIES = {"eclare", "tumor_m2ftrans", "vascular"}


def provider_info(provider):
    """Metadata safe to expose in capability reports and published cases."""
    if not provider:
        return None
    return {key: value for key, value in provider.items()
            if key in {"kind", "image", "image_id", "image_digest", "id", "name", "device", "model_sha256", "algorithm",
                       "runtime", "runtime_image"}}


class ProviderResolver:
    def __init__(self, runner, *, overrides=None, models=None, runtime=None):
        self.runner = runner
        self.overrides = dict(overrides or {})
        unknown = self.overrides.keys() - set(CAPABILITIES)
        if unknown:
            raise ValueError(f"Unknown provider capabilities: {', '.join(sorted(map(str, unknown)))}")
        if any(not isinstance(value, str) or not value.strip() for value in self.overrides.values()):
            raise ValueError("Provider overrides must be non-empty strings.")
        self._runtime = runtime
        self.registry = ModelRegistry(runtime.models_dir if runtime is not None else models)

    def resolve(self, capability, containers, docker_error=""):
        """Return an internal provider (or method map for vascular) and diagnostics."""
        explicit = (self.overrides.get(capability) or os.getenv(f"ECOLOC_PROVIDER_{capability.upper()}", "")).strip()
        probe = getattr(self.runner, "unified_provider", None)
        runtime = self._runtime if self._runtime is not None else RuntimeConfig(models=self.registry.root)
        if explicit:
            try:
                if explicit.startswith("legacy:"):
                    found = self._legacy(capability, containers, docker_error, explicit.removeprefix("legacy:"))
                else:
                    if probe is None:
                        raise ValueError("Unified container providers are unavailable.")
                    if capability == "vascular" and explicit == "tools,infer":
                        tools = probe(capability, "tools", "", self.registry, runtime=runtime)
                        infer = probe(capability, "infer", "", self.registry, runtime=runtime)
                        found = tools | infer
                    else:
                        kind, _, value = explicit.partition(":")
                        found = probe(capability, kind, value, self.registry, runtime=runtime)
                if not found:
                    raise ValueError(f"No available {capability} methods.")
                return found, ""
            except (ValueError, OSError) as exc:
                return ({} if capability == "vascular" else None,
                        f"ECOLOC_PROVIDER_{capability.upper()}={explicit}: {exc}")

        candidates = []
        if capability in TOOLS_CAPABILITIES:
            candidates.append(("tools", os.getenv("ECOLOC_TOOLS_IMAGE", TOOLS_IMAGE)))
        if capability == "register" and (sif := runtime.value("fsl_sif")):
            candidates.append(("fsl-sif", sif))
        if capability in INFER_CAPABILITIES:
            candidates.append(("infer", os.getenv("ECOLOC_INFER_IMAGE", INFER_IMAGE)))
        if capability in FS_CAPABILITIES:
            if sif := runtime.value("freesurfer_sif"):
                candidates.append(("sif", sif))
            candidates.append(("freesurfer", os.getenv("ECOLOC_FREESURFER_IMAGE", FS_IMAGE)))
        methods, errors = {}, []
        if probe is not None:
            for kind, value in candidates:
                try:
                    found = probe(capability, kind, value, self.registry, runtime=runtime)
                    if capability != "vascular":
                        return found, ""
                    for method, item in found.items():
                        methods.setdefault(method, item)
                except (ValueError, OSError) as exc:
                    errors.append(f"{kind}: {exc}")
        unified_methods = bool(methods)
        try:
            found = self._legacy(capability, containers, docker_error)
            if capability != "vascular":
                return found, ""
            for method, item in found.items():
                methods.setdefault(method, item)
        except (ValueError, OSError) as exc:
            errors.append(str(exc))
        if unified_methods:
            return methods, ""
        if capability in FS_CAPABILITIES and not all(
            runtime.effective[field]["exists"] for field in ("freesurfer_sif", "fs_license")
        ):
            errors.append("请在运行环境设置中配置本机 FreeSurfer .simg/.sif 与非空 license.txt"
                          f"（也可设置 ECOLOC_FREESURFER_SIF / FS_LICENSE），或拉取 {FS_IMAGE} 并配置许可证。")
        return (methods if capability == "vascular" else None,
                "; ".join(errors) or ("" if methods else f"No available {capability} provider."))

    def _legacy(self, capability, containers, docker_error, selected=None):
        from .docker_runner import ECLARE_IMAGE, VASCULAR_IMAGE

        if capability == "eclare":
            if selected not in (None, ECLARE_IMAGE, "eclare"):
                raise ValueError(f"Unknown legacy ECLARE image: {selected}")
            inspect = getattr(self.runner, "eclare_image_id", None)
            if inspect is None:
                raise ValueError(f"本机缺少可用镜像 {ECLARE_IMAGE}。")
            return {"kind": "legacy-image", "image": ECLARE_IMAGE, "image_id": inspect(), "device": "cuda"}
        if capability == "vascular":
            if selected not in (None, VASCULAR_IMAGE, "vascular-extraction"):
                raise ValueError(f"Unknown legacy vascular image: {selected}")
            return {item["id"]: {**item, "kind": "legacy-image", "image": VASCULAR_IMAGE,
                                 "device": "cuda" if item["id"] == "vesselfm" else "cpu"}
                    for item in self.runner.vascular_capabilities()}
        flag = LEGACY_FLAGS[capability]
        for container in containers:
            if container.get("running") and container.get(flag) and (
                selected is None or selected in (container.get("id"), container.get("name"))
            ):
                return self.legacy_container(capability, container)
        raise ValueError(docker_error or f"No running legacy container provides {capability}"
                         + (f" ({selected})." if selected else "."))

    @staticmethod
    def legacy_container(capability, container):
        return {**container, "kind": "legacy-container",
                "device": container.get("m2ftrans_gpu", "cuda") if capability == "tumor_m2ftrans" else "cpu",
                "algorithm": "FSL FLIRT" if capability == "register" else None}


def required_license(runtime):
    value = runtime.value("fs_license")
    if path_exists("fs_license", value):
        return Path(value).expanduser().resolve()
    raise ValueError("请在运行环境设置或 FS_LICENSE 中指定现有的非空 FreeSurfer license.txt。")
