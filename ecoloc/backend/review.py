"""Aggregate blinded operator exports from the same retrospective placement."""

import argparse
from itertools import combinations
import json
import math
from pathlib import Path

import numpy as np

from .case import load_braintrace, load_manifest
from .exchange import read_localization


def distribution(values):
    if not values:
        return {"n": 0, "median": None, "p95": None}
    return {"n": len(values), "median": float(np.median(values)),
            "p95": float(np.percentile(values, 95))}


def summarize(placements, records, independent):
    if len(placements) != len(records) or len(placements) < 2:
        raise ValueError("至少需要两位独立操作者的记录与导出")
    names = {row.name for row in placements[0].contacts}
    if any({row.name for row in placement.contacts} != names for placement in placements):
        raise ValueError("导出文件的触点编号不一致，需先核对阵列")
    if not set(independent).issubset(names):
        raise ValueError("独立参考含有未登记的触点")
    stats = []
    coordinates = []
    for placement, record in zip(placements, records):
        elapsed = float(record["seconds"])
        errors = record.get("numbering_errors")
        if (not math.isfinite(elapsed) or elapsed <= 0 or (errors is not None and
                (type(errors) is not int or not 0 <= errors <= len(names)))):
            raise ValueError("耗时或人工核对的编号错误数无效")
        xy = {row.name: row.xyz_mm for row in placement.contacts if row.xyz_mm is not None}
        used = set(record.get("used_reference_contacts", []))
        for contact in xy:
            registration = (placement.registration or {}).get(contact, {})
            for point in registration.get("landmarks", []):
                if point.get("use") == "holdout":
                    continue
                if point.get("name"):
                    used.add(point["name"])
                for key, value in independent.items():
                    if math.dist(value, point["xyz_mm"]) < .01:
                        used.add(key)
        if set(independent) & used:
            raise ValueError("独立参考与至少一位操作者的定位参考重叠")
        coordinates.append(xy)
        stats.append({
            "elapsed_seconds": elapsed, "unlocalized_fraction": (len(names) - len(xy)) / len(names),
            "numbering_error_fraction": errors / len(names) if errors is not None else None,
            "independent_error_mm": distribution([math.dist(xy[k], independent[k]) for k in sorted(xy.keys() & independent.keys())]),
        })
    agreement = [[math.dist(a[key], b[key]) for key in sorted(a.keys() & b.keys())]
                 for a, b in combinations(coordinates, 2)]
    return {"contacts": len(names), "operators": stats,
            "inter_operator_distance_mm": distribution([d for pair in agreement for d in pair])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--braintrace", type=Path)
    inputs.add_argument("--case-manifest", type=Path)
    parser.add_argument("--electrode-frame", default="surface-ras")
    parser.add_argument("--photo", type=Path, action="append", default=[])
    parser.add_argument("study", type=Path, help="JSON study descriptor with relative exports and reference coordinates")
    args = parser.parse_args()
    case = (load_braintrace(args.braintrace, args.electrode_frame, args.photo)
            if args.braintrace else load_manifest(args.case_manifest, args.photo))
    study = json.loads(args.study.read_text(encoding="utf-8"))
    operators = study["operators"]
    exports = [(args.study.parent / op["export"]).resolve() for op in operators]
    opened = [read_localization(path, case) for path in exports]
    if len(set(exports)) != len(exports) or len({op["operator"] for op in operators}) != len(operators):
        raise ValueError("操作者代号和导出目录须各自唯一")
    from .placement import coordinate_tuple

    reference = {key: coordinate_tuple(value, 3) for key, value in study.get("independent_xyz_mm", {}).items()}
    report = summarize([item.placement for item in opened], operators, reference)
    kind = study["case_kind"]
    if kind not in ("tumor", "vascular"):
        raise ValueError("请指定肿瘤或血管病例")
    print(json.dumps({"case_kind": kind, "independent_reference_count": len(reference), **report}, indent=2))


if __name__ == "__main__":
    main()
