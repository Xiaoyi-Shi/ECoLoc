"""Benchmark registration with virtual photographs on the supplied case surface."""

import argparse
import json
from pathlib import Path

import numpy as np
import cv2

from .case import load_braintrace
from .evaluate_registration import compare_reference
from .registration import OperativeField, look_at_camera, project_to_surface, solve_calibrated, unit


def spatial_samples(camera, field, surface, count=500):
    generator = np.random.default_rng(51)
    centre = camera.project(field.centre_mm)[0]
    search_radius = camera.matrix[0, 0] * field.radius_mm / np.linalg.norm(camera.ray(centre)[0] - field.centre_mm)
    samples = []
    for fractional in generator.uniform(-1, 1, size=(count, 2)):
        if np.linalg.norm(fractional) >= 1:
            continue
        uv = centre + fractional * search_radius
        if not (0 <= uv[0] < camera.size[0] and 0 <= uv[1] < camera.size[1]):
            continue
        point = project_to_surface(camera, uv, {field.surface_id: surface}, field=field)
        if point is not None:
            samples.append((point[1], uv))
        if len(samples) == 28:
            break
    return samples


def evaluate_virtual_views(case):
    cortex = [layer for layer in case.layers if layer.pickable]
    coords = [item.xyz_mm for item in case.placement.contacts if item.xyz_mm is not None]
    if not coords or not cortex:
        raise ValueError("模拟需要至少一个定位触点和皮层表面")
    centre = np.mean(coords, axis=0)
    patches = []
    for layer in cortex:
        _, point = layer.mesh.find_closest_cell(centre, return_closest_point=True)
        patches.append((np.linalg.norm(point - centre), layer, point))
    _, layer, centre = min(patches, key=lambda item: item[0])
    normal = unit(centre - np.array(layer.mesh.center))
    nominal_up = np.array([0., 0., 1.]) if abs(normal[2]) < .85 else np.array([0., 1., 0.])
    side = unit(np.cross(normal, nominal_up))
    rows = []
    for radius in (12., 22.):
        field = OperativeField(layer.layer_id, tuple(centre.tolist()), radius)
        for angle in (0, 20, 40):
            radians = np.deg2rad(angle)
            approach = np.cos(radians) * normal + np.sin(radians) * side
            eye = centre + approach * 130
            camera = look_at_camera((960, 720), eye, centre, nominal_up, 35)
            samples = spatial_samples(camera, field, layer.mesh)
            row = {"angle_deg": angle, "field_radius_mm": radius, "reference_points": max(0, len(samples) - 16)}
            if len(samples) < 20:
                rows.append({**row, "status": "insufficient_visible_surface"})
                continue
            landmarks, reference = samples[:16], samples[16:]
            world = np.array([point[0] for point in landmarks])
            image = np.array([point[1] for point in landmarks])
            # Compare a controlled imperfect camera adjustment with calibrated PnP
            # against the same virtual reference points.
            manual = look_at_camera((960, 720), eye, centre + 1.6 * side, nominal_up, 35.6)
            target = {layer.layer_id: layer.mesh}
            row["perturbed_camera"] = compare_reference(manual, target, reference, field)
            try:
                pose, _ = solve_calibrated(camera.size, camera.matrix, camera.distortion, world, image)
                result = compare_reference(pose, target, reference, field)
                if result["intersection_count"] != len(reference) or result["independent_3d_rmse_mm"] > .001:
                    raise RuntimeError("理想对应点未通过合成重投影和三维坐标复核")
                noisy = image + np.random.default_rng(83).normal(0., .8, image.shape)
                noisy[0] += [20., -15.]
                test_pose, diagnostics = solve_calibrated(camera.size, camera.matrix, camera.distortion, world, noisy)
                rows.append({**row, "status": "pass", "ideal_pnp": result,
                             "noisy_pnp": compare_reference(test_pose, target, reference, field),
                             "noisy_outliers": sum(mark["use"] == "outlier" for mark in diagnostics)})
            except (ValueError, cv2.error):
                rows.append({**row, "status": "pnp_rejected_landmark_geometry"})
    return {"reference": "virtual projective data on the supplied surface", "views": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--braintrace", type=Path, default=Path("samples"))
    parser.add_argument("--electrode-frame", default="surface-ras")
    args = parser.parse_args()
    case = load_braintrace(args.braintrace, args.electrode_frame)
    print(json.dumps(evaluate_virtual_views(case), indent=2))


if __name__ == "__main__":
    main()
