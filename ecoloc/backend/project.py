"""Atomic case projects and persistent placement revisions."""

from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
import json
from uuid import uuid4

from .case import has_registered_brain_mask, tumor_mask
from .placement import PHOTO_ID, atomic_bytes, atomic_json, load_snapshot, placement_from_dict, validate_photo_bounds
from .registration import OperativeField, calibration_from_dict, read_landmarks


BRAIN_TUMOR_ENVELOPE = "brain+tumor"


def envelope_id(closing_mm, smooth_mm, source=None):
    prefix = "brain-tumor-envelope" if source == BRAIN_TUMOR_ENVELOPE else "envelope"
    return f"{prefix}-close{closing_mm:g}-smooth{smooth_mm:g}"


@dataclass(frozen=True)
class Project:
    placements: tuple
    active: str = "P01"
    envelopes: tuple[tuple[float, float] | tuple[float, float, str], ...] = ()
    photo_calibrations: dict = field(default_factory=dict)
    active_envelope: str | None = None

    def __post_init__(self):
        ids = tuple(item.placement_id for item in self.placements)
        if len(set(ids)) != len(ids) or self.active not in ids:
            raise ValueError("项目中的摆位 ID 或当前摆位无效")
        if not isinstance(self.photo_calibrations, dict):
            raise ValueError("项目中的相机校准格式无效")
        parameters = []
        for item in self.envelopes:
            if len(item) != 2 and (len(item) != 3 or item[2] != BRAIN_TUMOR_ENVELOPE):
                raise ValueError("项目中的包络面来源无效")
            closing, smooth = map(float, item[:2])
            if not (0 <= closing <= 12 and 0 <= smooth <= 5):
                raise ValueError("项目中的包络面参数无效")
            parameters.append((closing, smooth, *item[2:]))
        object.__setattr__(self, "envelopes", tuple(parameters))
        if self.active_envelope is not None and (
            not isinstance(self.active_envelope, str) or self.active_envelope not in self.derived_surfaces
        ):
            raise ValueError("项目中选用的贴合面不可用")

    @property
    def derived_surfaces(self):
        return {
            envelope_id(closing, smooth, *source): {
                "closing_mm": closing, "smooth_mm": smooth,
                **({"source": source[0]} if source else {}),
            }
            for closing, smooth, *source in self.envelopes
        }

    @property
    def placement(self):
        return next(item for item in self.placements if item.placement_id == self.active)

    def select(self, placement_id):
        return replace(self, active=placement_id)

    def update(self, placement):
        return replace(self, placements=tuple(
            placement if item.placement_id == placement.placement_id else item for item in self.placements
        ))

    def add(self, placement):
        number = max(int(item.placement_id[1:]) for item in self.placements) + 1
        placement_id = f"P{number:02}"
        return replace(self, placements=self.placements + (replace(placement, placement_id=placement_id),), active=placement_id)


class ProjectStore:
    def __init__(self, root: Path, case):
        self.root = root
        self.path = root / "project.json"
        self.case = case

    @property
    def legacy_path(self):
        return self.root / "P01.json"

    def exists(self):
        return self.path.is_file() or (self.case.synthetic and self.legacy_path.is_file())

    def validate(self, project):
        if any(len(recipe) == 3 for recipe in project.envelopes):
            if not has_registered_brain_mask(self.case) or tumor_mask(self.case) is None:
                raise ValueError("联合包络面缺少源脑掩膜或肿瘤掩膜")
        sizes = self.case.provenance["photos"]
        primary_id = self.case.photos[0].photo_id if self.case.photos else None
        known_surfaces = {layer.layer_id for layer in self.case.layers if layer.pickable}
        known_surfaces.update(envelope_id(*parameters) for parameters in project.envelopes)
        for photo_id, payload in project.photo_calibrations.items():
            if photo_id not in sizes:
                raise ValueError("相机校准缺少对应照片")
            calibration_from_dict(payload, tuple(sizes[photo_id]), photo_id=photo_id)
        for placement in project.placements:
            placement.validate_arrays()
            if any(array.surface_id is not None and array.surface_id not in known_surfaces
                   for array in placement.arrays):
                raise ValueError("阵列引用的贴合面不可用")
            if placement.operative_field is not None:
                try:
                    field = OperativeField(**placement.operative_field)
                except TypeError as exc:
                    raise ValueError("摆位的术野记录格式无效") from exc
                if field.surface_id not in known_surfaces:
                    raise ValueError("摆位引用的术野表面不可用")
            included = set(placement.photo_ids)
            if not included.issubset(sizes):
                raise ValueError("项目引用的照片未提供或内容已变更")
            for photo_id, rows in (placement.photo_landmarks or {}).items():
                if photo_id not in included:
                    raise ValueError("配对地标缺少对应照片")
                read_landmarks(rows, sizes[photo_id], known_surfaces)
            for contact in placement.contacts:
                if contact.photo_uv is not None:
                    if primary_id is None:
                        raise ValueError("项目保存了照片坐标，但当前没有对应的照片")
                    validate_photo_bounds(contact.photo_uv, sizes[primary_id])
                for photo_id, point in (contact.photo_marks or {}).items():
                    if photo_id not in included:
                        raise ValueError("触点引用的照片未提供或内容已变更")
                    validate_photo_bounds(point, sizes[photo_id])

    def load(self):
        if not self.path.is_file() and self.case.synthetic:
            old = load_snapshot(self.legacy_path)
            placement = replace(
                old,
                array_shape=old.array_shape if old.arrays else old.array_shape or self.case.placement.array_shape,
                pitch_mm=old.pitch_mm if old.arrays else old.pitch_mm or self.case.placement.pitch_mm,
                photo_ids=old.photo_ids or (PHOTO_ID,),
            )
            project = Project((placement,))
            if placement.arrays:
                self.validate(project)
            return project
        data = json.loads(self.path.read_text(encoding="utf-8"))
        try:
            expected = self.case.provenance
            reference = data["reference"]
            if (data["schema_version"] != 2 or
                    any(reference[key] != expected[key] for key in ("case_id", "frame_id")) or
                    not self.case.matches_reference(reference["reference"])):
                raise ValueError("项目参考空间、源文件或转换参数与当前病例不符")
            if any(expected["photos"].get(key) != size for key, size in reference["photos"].items()):
                raise ValueError("请提供保存项目时使用的全部照片")
            project = Project(tuple(placement_from_dict(p) for p in data["placements"]), data["active"],
                              tuple(data.get("envelopes", ())), data.get("photo_calibrations", {}),
                              data.get("active_envelope"))
            self.validate(project)
            return project
        except (TypeError, KeyError, AttributeError) as exc:
            raise ValueError("病例项目结构无效") from exc

    def save(self, project):
        self.validate(project)
        if self.path.is_file():
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            revision_path = self.root / "revisions" / f"{stamp}-{uuid4().hex[:8]}.json"
            atomic_bytes(revision_path, self.path.read_bytes())
        atomic_json(self.path, {
            "schema_version": 2,
            "reference": self.case.provenance,
            "active": project.active,
            "envelopes": project.envelopes,
            "active_envelope": project.active_envelope,
            "photo_calibrations": project.photo_calibrations,
            "placements": [asdict(item) for item in project.placements],
        })

    def revisions(self):
        return sorted((self.root / "revisions").glob("*.json"), reverse=True)

    def restore_revision(self, name):
        path = next((item for item in self.revisions() if item.name == name), None)
        if path is None:
            raise ValueError("未找到该历史版本")
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if not self.case.matches_reference(data["reference"]["reference"]):
                raise ValueError("历史版本的参考空间不符")
            project = Project(tuple(placement_from_dict(p) for p in data["placements"]), data["active"],
                              tuple(data.get("envelopes", ())), data.get("photo_calibrations", {}),
                              data.get("active_envelope"))
            self.validate(project)
            return project
        except (KeyError, TypeError) as exc:
            raise ValueError("历史版本格式无效") from exc
