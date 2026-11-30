"""Local, read-only validation of a supplied BrainTRACE bundle."""

import argparse
import csv
from dataclasses import replace
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import nibabel as nib
import numpy as np
import pyvista as pv
from scipy.ndimage import binary_dilation
from scipy.spatial import cKDTree

from .analysis import AnalysisConfig, build_fields, record_analysis, spatial_metrics
from .case import bundle_path, decode_coordinate_frame, file_hash, load_braintrace
from .exchange import read_localization
from .imaging import DEFAULT_ENVELOPE_CLOSING_MM, DEFAULT_ENVELOPE_SMOOTH_MM, MaskVolume, envelope_surface
from .placement import export_coordinates
from .project import Project, ProjectStore


def independent_distances(volume, ras_points):
    """Interpolate independently computed corner distances to the nearest opposite voxels."""
    voxels = nib.affines.apply_affine(np.linalg.inv(volume.affine), ras_points)
    mask = volume.mask
    lo = np.floor(voxels).astype(int)
    fractions = voxels - lo
    inside = cKDTree(np.argwhere(mask) * volume.spacing)
    shell = cKDTree(np.argwhere(binary_dilation(mask) & ~mask) * volume.spacing)
    result = np.zeros(len(voxels))
    for offset in product((0, 1), repeat=3):
        corner = lo + offset
        if np.any((corner < 0) | (corner >= mask.shape)):
            raise ValueError("检测点超出体积的插值范围")
        occupied = mask[tuple(corner.T)]
        physical = corner * volume.spacing
        distance = inside.query(physical)[0]
        distance[occupied] = -shell.query(physical[occupied])[0]
        weight = np.prod(np.where(offset, fractions, 1 - fractions), axis=1)
        result += weight * distance
    return result


def closest_surface_distances(points, surfaces):
    distances = []
    for surface in surfaces:
        _, closest = surface.find_closest_cell(points, return_closest_point=True)
        distances.append(np.linalg.norm(points - closest, axis=1))
    return np.minimum.reduce(distances)


def distance_summary(values):
    return {"n": len(values), "median_mm": float(np.median(values)),
            "p95_mm": float(np.percentile(values, 95)), "max_mm": float(np.max(values))}


def compare_envelopes(candidate, baseline, contacts, radius):
    """Compare local surfaces around contacts without treating either as ground truth."""
    tree = cKDTree(contacts)
    answer = {}
    for label, source, target in (
        ("candidate_to_bundle", candidate, baseline),
        ("bundle_to_candidate", baseline, candidate),
    ):
        points = np.asarray(source.points)
        local = points[tree.query(points)[0] <= radius]
        if not len(local):
            raise ValueError("触点周围没有包络面顶点可比较")
        answer[label] = distance_summary(closest_surface_distances(local, [target]))
    return {"roi_distance_from_contact_mm": radius, **answer}


def verify_extraction(path, root, case, contacts, baseline):
    report = json.loads((path / "verification.json").read_text(encoding="utf-8"))
    if report.get("source_sha256") != file_hash(root / "T1.mgz"):
        raise ValueError("去颅骨结果的源 T1 与当前样本不一致")
    mask = MaskVolume.read(path / "hd-bet-mask.nii.gz", "HD-BET 脑掩膜", reference=case.reference_image)
    candidate = pv.read(path / "hd-bet-envelope.vtp")
    if not isinstance(candidate, pv.PolyData) or not candidate.n_cells or not np.isfinite(candidate.points).all():
        raise ValueError("自动包络面文件无效")
    if candidate.n_cells != report.get("envelope_triangles") or candidate.n_open_edges != report.get("open_edges"):
        raise ValueError("自动包络面与试跑记录不一致")
    parameters = report["closing_mm"], report["smoothing_mm"]
    reconstructed = envelope_surface(mask, *parameters)
    if (candidate.n_points != reconstructed.n_points or
            not np.array_equal(candidate.faces, reconstructed.faces) or
            not np.allclose(candidate.points, reconstructed.points, atol=1e-5, rtol=0)):
        raise ValueError("包络面与存档掩膜及生成参数不一致")
    foreground = int(np.count_nonzero(mask.mask))
    if foreground != report.get("mask_voxels"):
        raise ValueError("去颅骨掩膜与试跑记录不一致")
    if case.brain is None or baseline is None:
        raise ValueError("缺少样本内既有脑掩膜用于软件比对")
    defaults = (DEFAULT_ENVELOPE_CLOSING_MM, DEFAULT_ENVELOPE_SMOOTH_MM)
    envelope_reference = baseline if parameters == defaults else envelope_surface(case.brain, *parameters)
    overlap = 2 * np.count_nonzero(mask.mask & case.brain.mask) / (foreground + np.count_nonzero(case.brain.mask))
    if not np.isclose(overlap, report["dice_vs_bundle_brain"], atol=1e-9, rtol=0):
        raise ValueError("去颅骨掩膜与试跑记录的 Dice 不一致")
    return {
        "source_and_mesh_consistency": "pass",
        "dice_vs_bundle_brain": overlap,
        "inference_seconds": report["inference_seconds"],
        "local_surface_comparison": compare_envelopes(candidate, envelope_reference, contacts, 10.),
    }


def verify(root, source_frame, extraction=None):
    started = perf_counter()
    root = bundle_path(root)
    case = load_braintrace(root, source_frame)
    placement = case.placement
    coords = np.asarray([c.xyz_mm for c in placement.contacts])
    transform = np.asarray(case.reference["electrode_input_to_scanner_ras"])
    with (root / "electrodes.tsv").open(encoding="utf-8-sig", newline="") as stream:
        source = list(csv.DictReader(stream, delimiter="\t"))
    raw = np.array([[float(row[axis]) for axis in "xyz"] for row in source])
    np.testing.assert_allclose(nib.affines.apply_affine(np.linalg.inv(transform), coords), raw, atol=1e-8)
    surface_to_scanner = np.asarray(case.reference["surface_ras_to_scanner_ras"])
    surfaces = [layer.mesh for layer in case.layers if layer.pickable]
    frame_diagnostics = {}
    for hypothesis in ("surface-ras", "scanner-ras", "scanner-lps"):
        points = nib.affines.apply_affine(decode_coordinate_frame(hypothesis, surface_to_scanner), raw)
        frame_diagnostics[hypothesis] = distance_summary(closest_surface_distances(points, surfaces))
    alternate = replace(placement.annotate(occluded=True, bad_channel=True, locked=True), stage="validation")
    project = Project((placement,)).add(alternate)
    config = AnalysisConfig()
    fields = build_fields(case.masks)
    metrics = spatial_metrics(placement, fields, case.layers, config)
    max_differences = {}
    for volume in case.masks:
        distance = np.array([row["signed_distance_mm"][volume.label] for row in metrics])
        expected = independent_distances(volume, coords)
        np.testing.assert_allclose(distance, expected, atol=1e-4)
        key = next(layer.layer_id for layer in case.layers if layer.label == volume.label)
        max_differences[key] = float(np.max(np.abs(distance - expected)))
    projected = spatial_metrics(placement, fields, case.layers, replace(config, sampling="pial"))
    if any(row["sample"]["surface_id"] is None for row in projected):
        raise RuntimeError("真实病例中的皮层投影缺少表面来源")
    with TemporaryDirectory(prefix="ecoloc-bundle-") as entry:
        directory = Path(entry)
        store = ProjectStore(directory, case)
        store.save(project)
        restored = store.load()
        if project != restored:
            raise RuntimeError("病例重新打开的内容与保存值不一致")
        if not all(getattr(restored.placement.contacts[0], flag) for flag in ("occluded", "bad_channel", "locked")):
            raise RuntimeError("第二次摆位未保留触点复核标记")
        if any(getattr(restored.placements[0].contacts[0], flag) for flag in ("occluded", "bad_channel", "locked")):
            raise RuntimeError("第二次摆位的标记影响了原始摆位")
        original = restored.placements[0]
        layer = next(item for item in case.layers if item.pickable)
        edited = original.annotate(position_source="manual", surface_id=layer.layer_id, reviewed=True)
        output = export_coordinates(directory / "exports", edited, case.coordinate_system, case.provenance)
        if read_localization(output, case).placement != edited:
            raise RuntimeError("重导入未恢复定位来源和表面")
        with (output / "electrodes.tsv").open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream, delimiter="\t"))
        if [row["name"] for row in rows] != [row["name"] for row in source]:
            raise RuntimeError("电极导出编号发生变化")
        np.testing.assert_allclose([[float(row[a]) for a in "xyz"] for row in rows], coords, atol=1e-10)
        a = record_analysis(directory, case, placement, config, metrics)
        b = record_analysis(directory, case, placement, replace(config, sampling="pial"), projected)
        if a == b or not (a.is_file() and b.is_file()):
            raise RuntimeError("取样规则更新时未保留两套结果")
    envelope = None
    mesh = None
    if case.brain is not None:
        start = perf_counter()
        mesh = envelope_surface(case.brain)
        envelope = {"triangles": mesh.n_cells, "open_edges": mesh.n_open_edges,
                    "seconds": round(perf_counter() - start, 2)}
    return {
        "contacts": len(coords), "placements_save_reopen": len(project.placements),
        "layers": [layer.layer_id for layer in case.layers], "operative_photos": len(case.photos),
        "coordinate_roundtrip": "pass", "localization_reimport": "pass", "analysis_config_versions": 2,
        "independent_distance_max_abs_diff_mm": max_differences,
        "envelope_from_preskullstripped_brain": envelope,
        "electrode_source_frame_assumed": source_frame,
        "electrode_to_pial_distance_by_hypothesis": frame_diagnostics,
        "electrode_to_pial_interpretation": (
            "Geometric proximity is only supporting evidence. The source frame requires independent documentation."
        ),
        "hd_bet_trial": verify_extraction(extraction, root, case, coords, mesh) if extraction else None,
        "seconds": round(perf_counter() - started, 2),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--braintrace", type=Path, default=Path("samples"))
    parser.add_argument("--electrode-frame", choices=("surface-ras", "scanner-ras", "scanner-lps"),
                        default="surface-ras")
    parser.add_argument("--extraction", type=Path, help="HD-BET output directory for a matching-mask and local surface check")
    options = parser.parse_args()
    print(json.dumps(verify(options.braintrace, options.electrode_frame, options.extraction), indent=2))


if __name__ == "__main__":
    main()
