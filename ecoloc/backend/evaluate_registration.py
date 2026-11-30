"""Evaluate a calibrated pose against independent pixels and 3D reference points."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .case import load_braintrace, load_manifest
from .exchange import read_localization
from .registration import (
    CameraPose, OperativeField, landmark_arrays, project_to_surface, read_calibration,
    read_landmarks, solve_calibrated,
)


def rms(values):
    return float(np.sqrt(np.mean(np.square(values)))) if values else None


def compare_reference(camera, surfaces, reference, field=None):
    pixels = []
    geometry = []
    for xyz, uv in reference:
        pixels.append(float(np.linalg.norm(camera.project(xyz)[0] - uv)))
        result = project_to_surface(camera, uv, surfaces, field=field)
        if result is not None:
            geometry.append(float(np.linalg.norm(np.asarray(result[1]) - xyz)))
    return {
        "reference_points": len(reference), "intersection_count": len(geometry),
        "reprojection_rmse_px": rms(pixels), "independent_3d_rmse_mm": rms(geometry),
        "independent_3d_median_mm": float(np.median(geometry)) if geometry else None,
    }


def read_reference(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        fields = ("x", "y", "z", "u", "v")
        if not set(fields).issubset(reader.fieldnames or ()):
            raise ValueError("独立参考表需要 x、y、z、u、v")
        result = []
        for row in reader:
            values = np.asarray([float(row[key]) for key in fields])
            if not np.isfinite(values).all():
                raise ValueError("独立参考坐标须为有限数值")
            result.append((values[:3], values[3:]))
    if not result:
        raise ValueError("独立参考表为空")
    return result


def overlay_pose(export_path, contact, size):
    data = json.loads(export_path.read_text(encoding="utf-8"))
    item = data["placement"]["registration"][contact]
    payload = item["camera"]
    if item["method"] != "overlay" or tuple(payload["image_size"]) != size:
        raise ValueError("需要同一张照片的叠加相机记录")
    return CameraPose(size, *(np.asarray(payload[key], dtype=float) for key in (
        "intrinsics", "distortion", "camera_from_ras_rotation_vector", "camera_from_ras_translation_mm",
    ))), item


def verify_holdout(reference, world, image, size):
    for xyz, uv in reference:
        if np.any(uv < 0) or np.any(uv >= np.asarray(size)):
            raise ValueError("独立参考的像素坐标超出照片")
        if np.any(np.linalg.norm(world - xyz, axis=1) < .01) or np.any(np.linalg.norm(image - uv, axis=1) < .5):
            raise ValueError("独立三维参考与对齐地标重叠")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cases = parser.add_mutually_exclusive_group(required=True)
    cases.add_argument("--braintrace", type=Path)
    cases.add_argument("--case-manifest", type=Path)
    parser.add_argument("--electrode-frame", default="surface-ras")
    parser.add_argument("--photo", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--independent", type=Path, required=True)
    parser.add_argument("--overlay-export", type=Path)
    parser.add_argument("--overlay-contact")
    parser.add_argument("--operative-field", type=Path, help="JSON with surface_id, centre_mm and radius_mm")
    parser.add_argument("--landmark-export", type=Path, help="ECoLoc export directory with paired landmarks")
    options = parser.parse_args()
    if bool(options.overlay_export) != bool(options.overlay_contact):
        parser.error("--overlay-export and --overlay-contact must be supplied together")
    case = (load_braintrace(options.braintrace, options.electrode_frame, [options.photo]) if options.braintrace else
            load_manifest(options.case_manifest, [options.photo]))
    photo = case.photos[-1]
    matrix, distortion, world, image, held_out = read_calibration(
        options.calibration, photo.size, photo_id=photo.photo_id,
    )
    surfaces = {layer.layer_id: layer.mesh for layer in case.layers if layer.pickable}
    field_data = None
    if options.landmark_export:
        imported = read_localization(options.landmark_export, case)
        rows = (imported.placement.photo_landmarks or {}).get(photo.photo_id)
        if not rows:
            raise ValueError("该导出中没有这张照片的工作台配对地标")
        world, image, held_out = landmark_arrays(read_landmarks(rows, photo.size))
        field_data = imported.placement.operative_field
        if imported.envelopes:
            from .imaging import envelope_surface
            from .project import envelope_id

            for settings in imported.envelopes:
                surfaces[envelope_id(*settings)] = envelope_surface(case.brain, *settings)
    if options.operative_field:
        field_data = json.loads(options.operative_field.read_text(encoding="utf-8"))
    field = OperativeField(**field_data) if field_data else None
    if field is not None and field.surface_id not in surfaces:
        parser.error("operative field does not match a pickable case surface")
    reference = read_reference(options.independent)
    verify_holdout(reference, world[~held_out], image[~held_out], photo.size)
    pose, diagnostics = solve_calibrated(photo.size, matrix, distortion, world, image, held_out)
    results = {
        "pnp": compare_reference(pose, surfaces, reference, field),
        "holdout_reprojection_rmse_px": rms([row["error_px"] for row in diagnostics if row["use"] == "holdout"]),
        "fit_inliers": sum(row["use"] == "fit" for row in diagnostics),
        "outliers": sum(row["use"] == "outlier" for row in diagnostics),
    }
    if options.overlay_export:
        overlay, record = overlay_pose(options.overlay_export, options.overlay_contact, photo.size)
        if record["photo_id"] != photo.photo_id:
            raise ValueError("叠加结果和评估照片不同")
        recorded_field = OperativeField(**record["operative_field"]) if record.get("operative_field") else None
        if recorded_field != field:
            raise ValueError("配准与叠加对比须使用同一个术野范围")
        verify_holdout(
            reference, np.asarray([row["xyz_mm"] for row in record["landmarks"]]).reshape(-1, 3),
            np.asarray([row["uv"] for row in record["landmarks"]]).reshape(-1, 2), photo.size,
        )
        results["overlay"] = compare_reference(overlay, surfaces, reference, field)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
