"""Verify and open ECoLoc's three-file localization export."""

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .case import file_hash, has_registered_brain_mask, read_contacts
from .placement import coordinate_export_size, placement_from_dict
from .project import Project, ProjectStore


@dataclass(frozen=True)
class LocalizationExchange:
    placement: object
    envelopes: tuple
    fingerprint: str


def read_localization(directory: Path, case):
    table = directory / "electrodes.tsv"
    coordinates = directory / "coordsystem.json"
    provenance = directory / "localization.json"
    metadata = json.loads(coordinates.read_text(encoding="utf-8"))
    record = json.loads(provenance.read_text(encoding="utf-8"))
    if metadata != case.coordinate_system:
        raise ValueError("导出坐标系与当前病例不一致")
    expected = case.provenance
    if (not isinstance(record, dict) or
            any(record.get(key) != expected[key] for key in ("case_id", "frame_id")) or
            not case.matches_reference(record.get("reference"))):
        raise ValueError("定位文件的病例、参考空间或来源文件不一致")
    if "placement" not in record:
        raise ValueError("定位文件缺少摆位记录")
    placement = placement_from_dict(record["placement"])
    coordinates_only = read_contacts(table, np.eye(4))
    table_values = [(contact.name, contact.xyz_mm, contact.size_mm2) for contact in coordinates_only]
    owners = {name: array for array in placement.arrays for name in array.contact_names}
    placement_values = [
        (contact.name, contact.xyz_mm, coordinate_export_size(contact, owners.get(contact.name)))
        for contact in placement.contacts
    ]
    if table_values != placement_values:
        raise ValueError("坐标表与定位文件中的触点、坐标或面积不一致")
    try:
        params = tuple((float(value["closing_mm"]), float(value["smooth_mm"]),
                        *((value["source"],) if "source" in value else ()))
                       for value in record.get("derived_surfaces", {}).values())
        declared = set(record.get("derived_surfaces", {}))
    except (AttributeError, KeyError, TypeError) as exc:
        raise ValueError("派生包络面记录无效") from exc
    project = Project((placement,), placement.placement_id, params)
    if declared != set(project.derived_surfaces):
        raise ValueError("派生包络面参数不符")
    if params and case.brain is None and not has_registered_brain_mask(case):
        raise ValueError("派生包络面缺少源脑掩膜")
    surfaces = {layer.layer_id for layer in case.layers if layer.pickable} | declared
    if any(contact.surface_id is not None and contact.surface_id not in surfaces for contact in placement.contacts):
        raise ValueError("定位文件引用了当前病例中无法重建的表面")
    ProjectStore(directory, case).validate(project)
    digest = sha256("".join(file_hash(path) for path in (table, coordinates, provenance)).encode("ascii")).hexdigest()
    return LocalizationExchange(placement, params, digest)
