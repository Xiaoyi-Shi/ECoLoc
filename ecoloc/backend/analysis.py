"""Versioned spatial and electrophysiology measurements for one placement."""

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from hashlib import sha256
from io import StringIO
from pathlib import Path
import csv
import json
import math
import uuid

import numpy as np

from .imaging import CorticalDistance, DistanceField, MeshDistance
from .placement import atomic_bytes, atomic_json


def content_id(payload):
    canonical = json.dumps(payload, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))
    return sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class AnalysisConfig:
    sampling: str = "localization"
    distance_kind: str = "euclidean"
    peri_tumor_mm: float = 5.
    beta_hz: tuple[float, float] = (13., 30.)
    hfa_hz: tuple[float, float] = (70., 150.)
    welch_seconds: float = 1.
    line_hz: float = 50.
    normalization: str = "absolute"

    def __post_init__(self):
        if self.sampling not in ("localization", "pial"):
            raise ValueError("未知距离取样方式")
        if self.distance_kind not in ("euclidean", "geodesic") or (
            self.distance_kind == "geodesic" and self.sampling != "pial"
        ):
            raise ValueError("皮层测地距离需要皮层投影取样")
        if not math.isfinite(self.peri_tumor_mm) or not 0 <= self.peri_tumor_mm <= 100:
            raise ValueError("瘤周阈值须在 0 到 100 mm 之间")
        for band in (self.beta_hz, self.hfa_hz):
            if len(band) != 2 or not 0 < band[0] < band[1] or not all(map(math.isfinite, band)):
                raise ValueError("频带范围无效")
        if (not math.isfinite(self.welch_seconds) or self.welch_seconds <= 0
                or not math.isfinite(self.line_hz) or self.line_hz < 0
                or self.normalization not in ("absolute", "relative")):
            raise ValueError("频谱参数无效")

    @property
    def config_id(self):
        return content_id(asdict(self))[:16]


@dataclass(frozen=True)
class SamplingPoint:
    xyz_mm: tuple | None
    surface_id: str | None = None
    shift_mm: float | None = None
    reason: str | None = None
    method: str = "localization"


def analysis_points(placement, layers, config):
    known = [item for item in placement.contacts if item.xyz_mm is not None]
    points = {item.name: SamplingPoint(None, reason="缺少原始三维定位") for item in placement.contacts}
    if config.sampling == "localization":
        points.update({item.name: SamplingPoint(item.xyz_mm) for item in known})
        return points
    pial = [layer for layer in layers if layer.layer_id.endswith("-pial")]
    if not pial:
        return {
            item.name: (SamplingPoint(None, reason="缺少经确认的皮层面")
                        if item.xyz_mm is not None else points[item.name]) for item in placement.contacts
        }
    if not known:
        return points
    original = np.array([item.xyz_mm for item in known])
    candidates = []
    for layer in pial:
        _, projected = layer.mesh.find_closest_cell(original, return_closest_point=True)
        projected = np.atleast_2d(projected)
        candidates.append((projected, np.linalg.norm(projected - original, axis=1)))
    distances = np.stack([entry[1] for entry in candidates])
    for index, contact in enumerate(known):
        layer_index = int(np.argmin(distances[:, index]))
        position, shifts = candidates[layer_index]
        points[contact.name] = SamplingPoint(
            tuple(position[index].tolist()), pial[layer_index].layer_id, float(shifts[index]),
            method="closest-point-on-triangle",
        )
    return points


def build_fields(masks, surfaces=()):
    volumes = {mask.label: DistanceField.from_mask(mask) for mask in masks}
    return {**volumes, **{
        layer.label: MeshDistance(layer.mesh.compute_normals(auto_orient_normals=True, consistent_normals=True))
        for layer in surfaces
    }}


def spatial_metrics(placement, fields, layers, config):
    points = analysis_points(placement, layers, config)
    known = {name: item.xyz_mm for name, item in points.items() if item.xyz_mm is not None}
    distances = {label: dict(zip(known, field.at(list(known.values())).tolist())) if known else {}
                 for label, field in fields.items()}
    if config.distance_kind == "geodesic" and "病灶掩膜" in fields:
        cortical = {}
        for layer in layers:
            locations = {name: point.xyz_mm for name, point in points.items() if point.surface_id == layer.layer_id}
            if locations:
                field = CorticalDistance.from_surface(layer.mesh, fields["病灶掩膜"])
                cortical.update(zip(locations, field.at(list(locations.values())).tolist()))
        distances["病灶掩膜"] = cortical
    rows = []
    for contact in placement.contacts:
        point = points[contact.name]
        measures = {}
        for label, values in distances.items():
            value = values.get(contact.name)
            measures[label] = value if value is not None and math.isfinite(value) else None
        tumor = measures.get("病灶掩膜", measures.get("病灶表面"))
        category = None
        if tumor is not None:
            category = "掩膜内" if tumor < 0 else "瘤周" if tumor <= config.peri_tumor_mm else "阈值外"
        rows.append({
            "contact": contact.name, "localized_xyz_mm": contact.xyz_mm, "sample": asdict(point),
            "signed_distance_mm": measures, "tumor_category": category,
            "missing_distance_reason": {
                label: point.reason or (
                    "无可达的皮层交界或超出掩膜覆盖"
                    if config.distance_kind == "geodesic" and label == "病灶掩膜" else "超出掩膜覆盖"
                )
                for label, value in measures.items() if value is None
            },
        })
    return rows


def record_analysis(root: Path, case, placement, config, distances, powers=()):
    processed = any(row.origin == "recording" for row in powers)
    artifact = {
        "schema_version": 1,
        "case_id": case.case_id,
        "frame_id": case.frame_id,
        "placement_id": placement.placement_id,
        "placement_fingerprint": placement_fingerprint(placement),
        "placement_stage": placement.stage,
        "placement_time": placement.recorded_at,
        "config_id": config.config_id,
        "config": asdict(config),
        "distance_method": (
            "signed cortical mesh graph distance to the mask intersection for the tumor; "
            "signed Euclidean EDT on orthogonal voxel centres for other masks"
            if config.distance_kind == "geodesic" else (
                "signed Euclidean EDT on orthogonal voxel centres for masks; "
                "signed implicit distance to triangulated surfaces for mesh inputs"
            )
        ),
        "reference": case.reference,
        "signal_processing": {
            "reference": "as recorded; mapping declares one or two localization endpoints",
            "bad_segment_rule": "Reject marked BAD raw samples and skip runs shorter than the Welch window.",
            "line_noise_rule": "Exclude FFT bins within max(1 Hz, bin width) of line-frequency harmonics.",
        } if processed else None,
        "distances": distances,
        "powers": [asdict(row) for row in powers],
    }
    result_id = content_id(artifact)[:16]
    path = root / f"{placement.placement_id}-{result_id}.json"
    if not path.is_file():
        atomic_json(path, artifact)
    return path


def export_analysis_table(root: Path, placement, distances=(), powers=()):
    """Write a flat per-contact TSV combining coordinates, distances, flags, and unique band power."""
    root.mkdir(parents=True, exist_ok=True)
    distance_by_contact = {row["contact"]: row for row in distances}
    structure_labels = list(distances[0]["signed_distance_mm"]) if distances else []
    power_candidates = {}
    for row in powers:
        if len(row.contacts) == 1:
            power_candidates.setdefault(row.contacts[0], []).append(row)
    unique_power = {name: rows[0] for name, rows in power_candidates.items() if len(rows) == 1}
    headers = [
        "contact", "x_mm", "y_mm", "z_mm", "position_source", "surface_id",
        "locked", "occluded", "bad_channel", "reviewed",
        "sample_x_mm", "sample_y_mm", "sample_z_mm", "sample_surface_id", "sample_shift_mm", "tumor_category",
        *(f"dist_{label}_mm" for label in structure_labels),
        "power_recording_id", "power_start_s", "power_end_s", "power_unit", "beta", "hfa",
    ]
    buffer = StringIO()
    writer = csv.writer(buffer, delimiter="\t", lineterminator="\n")
    writer.writerow(headers)
    for contact in placement.contacts:
        xyz = contact.xyz_mm or ("n/a",) * 3
        metric = distance_by_contact.get(contact.name)
        sample = metric["sample"] if metric else {}
        sample_xyz = sample.get("xyz_mm") or ("n/a",) * 3
        shift = sample.get("shift_mm")
        dist_values = [
            "n/a" if not metric or metric["signed_distance_mm"].get(label) is None
            else f"{metric['signed_distance_mm'][label]:.6f}"
            for label in structure_labels
        ]
        power = unique_power.get(contact.name)
        power_cells = (
            [
                power.recording_id,
                f"{power.start_s:g}",
                f"{power.end_s:g}",
                power.unit,
                "n/a" if power.beta is None else f"{power.beta:.8g}",
                "n/a" if power.hfa is None else f"{power.hfa:.8g}",
            ]
            if power is not None else ["n/a"] * 6
        )
        writer.writerow([
            contact.name, *xyz, contact.position_source, contact.surface_id or "n/a",
            int(contact.locked), int(contact.occluded), int(contact.bad_channel), int(contact.reviewed),
            *sample_xyz, sample.get("surface_id") or "n/a",
            "n/a" if shift is None else f"{shift:.6f}",
            (metric.get("tumor_category") or "n/a") if metric else "n/a",
            *dist_values,
            *power_cells,
        ])
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = root / f"{placement.placement_id}-summary-{stamp}-{uuid.uuid4().hex[:8]}.tsv"
    atomic_bytes(path, buffer.getvalue().encode("utf-8"))
    return path


def placement_fingerprint(placement):
    return content_id({key: value for key, value in (asdict(placement) | {"selected": ""}).items()
                       if key != "active_photo_id"})


def read_analysis(path, case, placement):
    data = json.loads(path.read_text(encoding="utf-8"))
    try:
        if (data["schema_version"] != 1 or data["case_id"] != case.case_id
                or data["frame_id"] != case.frame_id or not case.matches_reference(data["reference"])):
            raise ValueError("分析记录的病例或参考空间不符")
        fingerprint = data["placement_fingerprint"]
        current = asdict(placement) | {"selected": ""}
        current.pop("active_photo_id")
        # Versions before the landmark editor did not serialize this optional field.
        compatible = {content_id(current)}
        if current["photo_landmarks"] is None:
            compatible.add(content_id({key: value for key, value in current.items() if key != "photo_landmarks"}))
        if fingerprint not in compatible:
            raise ValueError("该分析使用了不同的摆位快照，请载入对应历史或重新计算")
        config = AnalysisConfig(**{
            **data["config"], "beta_hz": tuple(data["config"]["beta_hz"]), "hfa_hz": tuple(data["config"]["hfa_hz"])
        })
        if config.config_id != data["config_id"]:
            raise ValueError("分析配置与记录的版本不符")
        return config, data["distances"], tuple(PowerRow(
            **{**row, "contacts": tuple(row["contacts"])}
        ) for row in data["powers"])
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError("分析记录格式无效") from exc


@dataclass(frozen=True)
class PowerRow:
    placement_id: str
    recording_id: str
    channel_id: str
    contacts: tuple[str, ...]
    start_s: float
    end_s: float
    beta: float | None
    hfa: float | None
    unit: str
    reason: str = ""
    origin: str = "external"
    source_sha256: str = ""
    usable_seconds: float | None = None
    recording_start_s: float = 0.
    recording_start_utc: str | None = None
    placement_start_s: float | None = None
    placement_end_s: float | None = None


def read_power_table(path: Path, placements):
    from .case import file_hash

    digest = file_hash(path)
    available = {p.placement_id: {contact.name for contact in p.contacts} for p in placements}
    fields = {"placement_id", "recording_id", "channel_id", "contacts", "start_s", "end_s", "beta", "hfa", "unit"}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t" if path.suffix.lower() == ".tsv" else ",")
        if not fields.issubset(reader.fieldnames or ()):
            raise ValueError("功率表缺列。需要 " + "、".join(sorted(fields)))
        result = []
        identities = set()
        for line, row in enumerate(reader, 2):
            try:
                placement_id, recording_id, channel_id, unit = (
                    row[key].strip() for key in ("placement_id", "recording_id", "channel_id", "unit")
                )
                contacts = tuple(name.strip() for name in row["contacts"].split("|") if name.strip())
                start, end, beta, hfa = (float(row[key]) for key in ("start_s", "end_s", "beta", "hfa"))
            except (ValueError, AttributeError, TypeError) as exc:
                raise ValueError(f"功率表第 {line} 行有无效字段") from exc
            if (placement_id not in available or not 1 <= len(contacts) <= 2 or len(set(contacts)) != len(contacts)
                    or not set(contacts).issubset(available[placement_id])):
                raise ValueError(f"功率表第 {line} 行的摆位或触点映射不匹配")
            if (not recording_id or not channel_id or not unit or not 0 <= start < end
                    or any(not math.isfinite(value) for value in (start, end, beta, hfa))):
                raise ValueError(f"功率表第 {line} 行的时间、功率或单位无效")
            identity = (placement_id, recording_id, channel_id, start, end)
            if identity in identities:
                raise ValueError(f"功率表第 {line} 行重复")
            identities.add(identity)
            result.append(PowerRow(placement_id, recording_id, channel_id, contacts, start, end, beta, hfa, unit,
                                   source_sha256=digest))
        if not result:
            raise ValueError("功率表没有可用记录")
        return tuple(result)
