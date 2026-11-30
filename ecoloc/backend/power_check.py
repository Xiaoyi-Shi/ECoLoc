"""Compare an ECoLoc power analysis with an independently computed power table."""

import argparse
import json
import math
from pathlib import Path

from .analysis import read_analysis, read_power_table
from .case import load_braintrace, load_manifest
from .project import ProjectStore


UNITS = {"V²": ("voltage", 1.), "uV²": ("voltage", 1e-12), "µV²": ("voltage", 1e-12),
         "mV²": ("voltage", 1e-6), "ratio": ("relative", 1.)}


def compare_powers(calculated, reference, *, time_tolerance_s, relative_tolerance, absolute_tolerance):
    if not all(math.isfinite(value) and value >= 0 for value in (
        time_tolerance_s, relative_tolerance, absolute_tolerance
    )):
        raise ValueError("所有比较容差须为有限非负数")
    result = {"matched_windows": 0, "missing_reference_windows": 0, "unused_calculated_windows": 0,
              "incompatible_windows": 0, "missing_values": 0,
              "bands": {band: {"n": 0, "outside_tolerance": 0, "max_abs_error": None} for band in ("beta", "hfa")}}
    used = set()
    for expected in reference:
        candidates = [
            (index, item) for index, item in enumerate(calculated)
            if (expected.placement_id, expected.recording_id, expected.channel_id)
               == (item.placement_id, item.recording_id, item.channel_id)
            and abs(expected.start_s - item.start_s) <= time_tolerance_s
            and abs(expected.end_s - item.end_s) <= time_tolerance_s
        ]
        if len(candidates) != 1 or candidates[0][0] in used:
            result["missing_reference_windows"] += 1
            continue
        index, observed = candidates[0]
        used.add(index)
        factor = 1.
        if observed.unit != expected.unit:
            left, right = UNITS.get(observed.unit), UNITS.get(expected.unit)
            if left is None or right is None or left[0] != right[0]:
                result["incompatible_windows"] += 1
                continue
            factor = right[1] / left[1]
        if expected.contacts != observed.contacts:
            result["incompatible_windows"] += 1
            continue
        result["matched_windows"] += 1
        for band, stats in result["bands"].items():
            a, b = getattr(observed, band), getattr(expected, band)
            if a is None or b is None:
                result["missing_values"] += 1
                continue
            target = b * factor
            delta = abs(a - target)
            stats["n"] += 1
            stats["outside_tolerance"] += int(delta > absolute_tolerance + relative_tolerance * abs(target))
            stats["max_abs_error"] = max(stats["max_abs_error"] or 0., delta)
    result["unused_calculated_windows"] = len(calculated) - len(used)
    result["pass"] = (
        bool(result["matched_windows"]) and not any(result[key] for key in (
            "missing_reference_windows", "incompatible_windows", "missing_values"
        )) and all(stats["n"] and not stats["outside_tolerance"] for stats in result["bands"].values())
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--braintrace", type=Path)
    source.add_argument("--case-manifest", type=Path)
    parser.add_argument("--electrode-frame", default="surface-ras")
    parser.add_argument("--photo", type=Path, action="append", default=[])
    parser.add_argument("--brain-mask", type=Path)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--analysis", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--relative-tolerance", type=float, required=True)
    parser.add_argument("--absolute-tolerance", type=float, required=True,
                        help="absolute tolerance in the calculated result's unit")
    parser.add_argument("--time-tolerance-s", type=float, default=1e-6)
    args = parser.parse_args()
    case = (load_braintrace(args.braintrace, args.electrode_frame, args.photo, args.brain_mask)
            if args.braintrace else load_manifest(args.case_manifest, args.photo))
    project = ProjectStore(args.workspace, case).load()
    analysis = json.loads(args.analysis.read_text(encoding="utf-8"))
    placement = project.select(analysis["placement_id"]).placement
    config, _, recorded = read_analysis(args.analysis, case, placement)
    calculated = [row for row in recorded if row.origin == "recording"]
    reference = read_power_table(args.reference, project.placements)
    report = compare_powers(calculated, reference, time_tolerance_s=args.time_tolerance_s,
                            relative_tolerance=args.relative_tolerance, absolute_tolerance=args.absolute_tolerance)
    report["config_id"] = config.config_id
    report["calculated_units"] = sorted({row.unit for row in calculated})
    print(json.dumps(report, indent=2))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
