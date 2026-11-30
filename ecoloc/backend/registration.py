"""Calibrated photo projection and user-controlled virtual camera alignment."""

from dataclasses import dataclass
import json
from pathlib import Path

import cv2
import numpy as np

from .placement import coordinate_tuple, validate_photo_bounds


@dataclass(frozen=True)
class Landmark:
    uv: tuple[float, float]
    xyz_mm: tuple[float, float, float]
    holdout: bool = False
    surface_id: str | None = None

    def __post_init__(self):
        object.__setattr__(self, "uv", coordinate_tuple(self.uv, 2))
        object.__setattr__(self, "xyz_mm", coordinate_tuple(self.xyz_mm, 3))
        if type(self.holdout) is not bool:
            raise ValueError("地标留出状态无效")


def read_landmarks(rows, size, surfaces=None):
    try:
        landmarks = tuple(Landmark(**row) for row in rows)
    except TypeError as exc:
        raise ValueError("地标配对格式无效") from exc
    for mark in landmarks:
        validate_photo_bounds(mark.uv, size)
        if surfaces is not None and mark.surface_id is not None and mark.surface_id not in surfaces:
            raise ValueError("地标引用的表面不可用")
    return landmarks


def landmark_arrays(landmarks):
    return (
        np.array([item.xyz_mm for item in landmarks], dtype=float).reshape(-1, 3),
        np.array([item.uv for item in landmarks], dtype=float).reshape(-1, 2),
        np.array([item.holdout for item in landmarks], dtype=bool),
    )


def unit(vector):
    vector = np.asarray(vector, dtype=float)
    length = np.linalg.norm(vector)
    if not np.isfinite(length) or length < 1e-9:
        raise ValueError("相机方向无效")
    return vector / length


@dataclass(frozen=True)
class CameraPose:
    size: tuple[int, int]
    matrix: np.ndarray
    distortion: np.ndarray
    rvec: np.ndarray
    tvec: np.ndarray

    def project(self, points):
        world = np.asarray(points, dtype=float).reshape(-1, 3)
        pixels, _ = cv2.projectPoints(world, self.rvec, self.tvec, self.matrix, self.distortion)
        return pixels.reshape(-1, 2)

    def ray(self, pixel):
        image = np.asarray(pixel, dtype=float).reshape(1, 1, 2)
        normalized = cv2.undistortPoints(image, self.matrix, self.distortion).reshape(2)
        rotation, _ = cv2.Rodrigues(self.rvec)
        origin = -(rotation.T @ self.tvec.ravel())
        return origin, unit(rotation.T @ np.r_[normalized, 1.])

    def payload(self):
        return {
            "image_size": list(self.size),
            "intrinsics": self.matrix.tolist(),
            "distortion": self.distortion.ravel().tolist(),
            "camera_from_ras_rotation_vector": self.rvec.ravel().tolist(),
            "camera_from_ras_translation_mm": self.tvec.ravel().tolist(),
        }


def look_at_camera(size, eye, target, up, vertical_fov):
    width, height = size
    forward = unit(np.asarray(target) - eye)
    right = unit(np.cross(forward, unit(up)))
    vertical = unit(np.cross(right, forward))
    rotation = np.vstack([right, -vertical, forward])
    rvec, _ = cv2.Rodrigues(rotation)
    focal = (height / 2) / np.tan(np.deg2rad(vertical_fov) / 2)
    matrix = np.array([
        [focal, 0., (width - 1) / 2], [0., focal, (height - 1) / 2], [0., 0., 1.],
    ])
    return CameraPose(size, matrix, np.zeros(5), rvec, -rotation @ np.asarray(eye))


@dataclass(frozen=True)
class OperativeField:
    surface_id: str
    centre_mm: tuple[float, float, float]
    radius_mm: float

    def __post_init__(self):
        centre = np.asarray(self.centre_mm, dtype=float)
        radius = float(self.radius_mm)
        if (centre.shape != (3,) or not np.isfinite(centre).all()
                or not np.isfinite(radius) or not 1 <= radius <= 100):
            raise ValueError("术野中心及半径无效，半径须为 1–100 mm")
        object.__setattr__(self, "centre_mm", tuple(map(float, centre)))
        object.__setattr__(self, "radius_mm", radius)

    def ray_interval(self, origin, direction, limit):
        offset = origin - self.centre_mm
        along = np.dot(offset, direction)
        discriminant = along**2 - (np.dot(offset, offset) - self.radius_mm**2)
        if discriminant <= 0:
            return None
        delta = np.sqrt(discriminant)
        start, stop = max(0., -along - delta), min(limit, -along + delta)
        return (start, stop) if start < stop else None

    def contains(self, point):
        return np.linalg.norm(np.asarray(point) - self.centre_mm) <= self.radius_mm + 1e-5


def project_to_surface(camera, pixel, surfaces, limit_mm=1500, *, field=None):
    origin, direction = camera.ray(pixel)
    if field is not None:
        mesh = surfaces.get(field.surface_id)
        interval = field.ray_interval(origin, direction, limit_mm)
        if mesh is None or interval is None:
            return None
        start, stop = interval
        points, _ = mesh.ray_trace(origin + start * direction, origin + stop * direction, first_point=True)
        return (field.surface_id, tuple(map(float, points.reshape(3)))) if points.size else None
    hits = []
    for surface_id, mesh in surfaces.items():
        points, _ = mesh.ray_trace(origin, origin + direction * limit_mm, first_point=True)
        if points.size:
            point = points.reshape(3)
            hits.append((float(np.linalg.norm(point - origin)), surface_id, tuple(map(float, point))))
    if not hits:
        return None
    _, surface_id, position = min(hits)
    return surface_id, position


def read_calibration(path: Path, size: tuple[int, int], *, photo_id: str | None = None):
    return calibration_from_dict(json.loads(path.read_text(encoding="utf-8")), size, photo_id=photo_id)


def calibration_from_dict(data, size, *, photo_id=None):
    try:
        matrix = np.asarray(data["intrinsics"], dtype=float)
        distortion = np.asarray(data["distortion"], dtype=float).ravel()
        if tuple(data["image_size"]) != size:
            raise ValueError("相机校准文件的像素尺寸与当前照片不一致")
        declared = data.get("photo_id")
        if declared is not None and declared != photo_id:
            raise ValueError("相机校准文件声明的照片 ID 与当前照片不一致")
        landmarks = read_landmarks(data.get("landmarks", []), size)
    except (KeyError, TypeError) as exc:
        raise ValueError("相机校准缺少参数或对应地标") from exc
    if (matrix.shape != (3, 3) or distortion.size not in (4, 5, 8, 12, 14)
            or not np.isfinite(matrix).all() or not np.isfinite(distortion).all()
            or matrix[0, 0] <= 0 or matrix[1, 1] <= 0 or not np.allclose(matrix[2], [0, 0, 1])
            or abs(matrix[0, 1]) > 1e-8 or abs(matrix[1, 0]) > 1e-8):
        raise ValueError("相机内参或畸变参数无效")
    return matrix, distortion, *landmark_arrays(landmarks)


def calibration_payload(photo, calibration):
    matrix, distortion, world, pixels, held_out = calibration
    return {
        "photo_id": photo.photo_id, "image_size": list(photo.size),
        "intrinsics": matrix.tolist(), "distortion": distortion.tolist(),
        "landmarks": [{"xyz_mm": xyz.tolist(), "uv": uv.tolist(), "holdout": bool(holdout)}
                      for xyz, uv, holdout in zip(world, pixels, held_out)],
    }


def load_photo_calibrations(photos, first_path=None, indexed=()):
    """Resolve launch arguments to content-addressed photos, not the current view."""
    entries = list(indexed)
    if first_path is not None:
        entries.insert(0, (1, first_path))
    calibrations = {}
    for index, path in entries:
        if not 1 <= index <= len(photos):
            raise ValueError(f"相机校准所指定的照片编号 {index} 不存在")
        photo = photos[index - 1]
        if photo.photo_id in calibrations:
            raise ValueError(f"照片 {index} 已指定相机校准，请每张照片只指定一份")
        calibrations[photo.photo_id] = read_calibration(Path(path), photo.size, photo_id=photo.photo_id)
    return calibrations


def solve_calibrated(size, matrix, distortion, world, image, held_out=None, initial=None):
    world, image = [np.ascontiguousarray(value, dtype=np.float64) for value in (world, image)]
    if (world.ndim != 2 or world.shape[1] != 3 or image.shape != (len(world), 2)
            or not np.isfinite(world).all() or not np.isfinite(image).all()):
        raise ValueError("对应地标必须包含有效的三维毫米和二维像素坐标")
    held_out = np.zeros(len(world), dtype=bool) if held_out is None else np.asarray(held_out, dtype=bool)
    if held_out.shape != (len(world),) or np.count_nonzero(~held_out) < 6:
        raise ValueError("已校准 PnP 需要至少六个拟合地标")
    fit_world, fit_image = world[~held_out], image[~held_out]
    singular = np.linalg.svd(fit_world - fit_world.mean(axis=0), compute_uv=False)
    if singular[-1] < max(.15, singular[0] * .008):
        raise ValueError("地标深度分布不足，请改用人工定位或增加分布充分的对应点")
    reproj_error = max(3., max(size) * .003)
    success, rvec, tvec, inliers = cv2.solvePnPRansac(
        fit_world, fit_image, matrix, distortion,
        flags=cv2.SOLVEPNP_EPNP, iterationsCount=250, reprojectionError=reproj_error, confidence=.999,
    )
    if not success or inliers is None or len(inliers) < 6:
        raise ValueError("有效对应点不足，无法确认相机位姿")
    inliers = inliers.ravel()
    if initial is not None:
        tentative = CameraPose(size, matrix, distortion, initial.rvec, initial.tvec)
        previous_error = np.linalg.norm(tentative.project(fit_world[inliers]) - fit_image[inliers])
        current_error = np.linalg.norm(CameraPose(
            size, matrix, distortion, rvec, tvec
        ).project(fit_world[inliers]) - fit_image[inliers])
        if previous_error < current_error:
            rvec, tvec = initial.rvec.copy(), initial.tvec.copy().reshape(3, 1)
    rvec, tvec = cv2.solvePnPRefineLM(fit_world[inliers], fit_image[inliers], matrix, distortion, rvec, tvec)
    rotation, _ = cv2.Rodrigues(rvec)
    if np.any((fit_world[inliers] @ rotation.T + tvec.ravel())[:, 2] <= 0):
        raise ValueError("拟合位姿使有效拟合地标落在相机后方")
    pose = CameraPose(size, matrix, distortion, rvec, tvec)
    camera_z = (world @ rotation.T + tvec.ravel())[:, 2]
    predicted = np.zeros_like(image)
    errors = np.full(len(world), float(max(size)), dtype=float)
    in_front = camera_z > 1e-6
    if np.any(in_front):
        projected = pose.project(world[in_front])
        predicted[in_front] = projected
        errors[in_front] = np.linalg.norm(projected - image[in_front], axis=1)
    matching = set(np.flatnonzero(~held_out)[inliers].tolist())
    return pose, [
        {"xyz_mm": xyz.tolist(), "uv": actual.tolist(), "projected_uv": prediction.tolist(),
         "error_px": float(error), "use": "holdout" if held_out[index] else "fit" if index in matching else "outlier"}
        for index, (xyz, actual, prediction, error) in enumerate(zip(world, image, predicted, errors))
    ]
