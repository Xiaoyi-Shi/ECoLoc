"""Package a completed M2FTrans run for the ECoLoc workbench."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import sleep

from .pipeline_service import PipelineService


MODALITY_NAMES = {
    "t1": ("t1",), "t1ce": ("t1ce", "t1c", "ce"), "t2": ("t2",), "flair": ("flair", "fla"),
}


def _case_config(args):
    source = args.input.resolve(strict=True)
    results = args.results.resolve(strict=True)
    qc = json.loads((results / "qc.json").read_text(encoding="utf-8-sig"))
    reference = qc["registration_center"]
    present = qc["present_modalities"]
    if not isinstance(present, list) or reference not in present or not set(present) <= MODALITY_NAMES.keys():
        raise ValueError("M2FTrans 结果的模态记录无效。")
    modalities = {}
    for key in present:
        names = {f"{stem}{ext}" for stem in MODALITY_NAMES[key] for ext in (".nii", ".nii.gz")}
        matches = [path for path in source.iterdir() if path.is_file() and path.name.lower() in names]
        if len(matches) != 1:
            raise ValueError(f"原始输入目录须有且仅有一份用于分割的 {key} 影像。")
        modalities[key] = str(matches[0])
    steps = []
    if len(modalities) > 1 and not args.aligned:
        steps.append("register")
    if args.mni:
        steps.append("mni")
    if args.vascular_method:
        if "t1ce" not in modalities:
            raise ValueError("血管提取需要实采 T1ce。")
        modalities["t1ce"] = {"path": modalities["t1ce"], "source_kind": "acquired"}
        steps.append("vascular")
    return {"input_path": str(source), "m2ftrans_results": str(results), "reference": reference,
            "modalities": modalities, "steps": steps, "vascular_method": args.vascular_method,
            "label": args.label or source.name}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="分割时使用的原始 NIfTI 目录")
    parser.add_argument("--results", type=Path, required=True, help="已完成的 M2FTrans 结果目录")
    parser.add_argument("--output", type=Path, help="新病例目录，默认 <results>/ecoloc")
    parser.add_argument("--label", default="", help="病例代号")
    parser.add_argument("--aligned", action="store_true", help="仅用于已确认配准至参考空间的全部序列")
    parser.add_argument("--mni", action="store_true", help="生成 MNI 1 mm 预览")
    parser.add_argument("--mni-template", type=Path, help="与 M2FTrans MNI 阶段相同的模板影像")
    parser.add_argument("--vascular-method", help="确认 T1ce 为实采，并在 vascular-extraction 镜像中运行指定方法")
    args = parser.parse_args()
    try:
        destination = (args.output or args.results / "ecoloc").resolve()
        if destination.exists():
            raise ValueError(f"输出目录已存在：{destination}")
        config = _case_config(args)
        destination.parent.mkdir(exist_ok=True, parents=True)
        with TemporaryDirectory(prefix=".ecoloc-package-", dir=destination.parent) as work:
            service = PipelineService(work, mni_template=args.mni_template)
            try:
                job = service.submit(config)
                stage = None
                while job["state"] in {"queued", "running"}:
                    if stage != job["stage"]:
                        stage = job["stage"]
                        print(stage, flush=True)
                    sleep(.2)
                    job = service.get_job(job["id"])
                if job["state"] != "succeeded":
                    raise ValueError(job["error"] or job["log_tail"] or "病例打包未完成。")
                Path(job["result_manifest"]).parent.rename(destination)
            finally:
                service.close()
        print(destination / "case.json")
    except (KeyError, OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
