"""Case coordinate contracts, placement snapshots, and coordinate exports."""

from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
import csv
import json
import math
import numbers
import os
import re
import tempfile
import uuid


CASE_ID = "SYN-001"
PLACEMENT_ID = "P01"
PHOTO_ID = "synthetic-field-v1"
SURFACE_ID = "synthetic-cortex-v1"
FRAME_ID = "synthetic-RAS-v1"
PHOTO_SIZE = (960, 720)
CONTACT_NAMES = tuple(f"G{index:02}" for index in range(1, 17))
CONTACT_DIAMETER_MM = 3.0
SOURCES = ("synthetic", "manual", "imported", "overlay", "pnp", "template", "unavailable")
PLACEMENT_NAME = re.compile(r"P[0-9]{2,6}\Z")
ARRAY_ID = re.compile(r"A[0-9]{2,6}\Z")

COORDINATE_SYSTEM = {
    "iEEGCoordinateSystem": "Other",
    "iEEGCoordinateUnits": "mm",
    "iEEGCoordinateSystemDescription": (
        "Synthetic RAS-oriented Cartesian frame synthetic-RAS-v1. "
        "Positive X is right, positive Y is anterior and positive Z is superior. "
        "The origin is the centre of the synthetic reference field at Z=0. "
        "This frame has no anatomical or scanner reference."
    ),
    "iEEGCoordinateProcessingDescription": (
        "Coordinates are synthetic surface points or manual picks on "
        "synthetic-cortex-v1. Export uses the saved localization points "
        "without any additional projection."
    ),
}


def coordinate_tuple(values, dimensions):
    if not isinstance(values, (tuple, list)) or len(values) != dimensions:
        raise ValueError("坐标维度错误")
    if any(
        isinstance(value, bool) or not isinstance(value, numbers.Real) or not math.isfinite(value)
        for value in values
    ):
        raise ValueError("坐标必须是有限数值")
    return tuple(float(value) for value in values)


def finite_number(value, label):
    if isinstance(value, bool) or not isinstance(value, numbers.Real) or not math.isfinite(value):
        raise ValueError(f"{label}须为有限数值")
    return float(value)


def normalize_angle(value):
    value = finite_number(value, "阵列角度")
    return value if -180 <= value < 180 else (value + 180) % 360 - 180


def checked_array_id(value):
    if not isinstance(value, str) or not ARRAY_ID.fullmatch(value):
        raise ValueError("阵列 ID 无效")


@dataclass(frozen=True)
class ElectrodeArray:
    array_id: str
    name: str
    prefix: str
    rows: int
    cols: int
    kind: str = "grid"
    pitch_mm: float = 10.0
    contact_diameter_mm: float = 2.3
    silicone_thickness_mm: float = 0.65
    silicone_margin_mm: float = 2.5
    silicone_color: str = "#dbeafe"
    silicone_opacity: float = 0.38
    surface_id: str | None = None
    center_mm: tuple[float, float, float] | None = None
    angle_deg: float = 0.0
    row_dir_mm: tuple[float, float, float] | None = None
    col_dir_mm: tuple[float, float, float] | None = None
    cable_edge: str = "right"
    visible: bool = True
    locked: bool = False
    contact_names: tuple[str, ...] = ()

    def __post_init__(self):
        checked_array_id(self.array_id)
        if not isinstance(self.name, str) or not self.name.strip() or any(c in self.name for c in "\r\n\t"):
            raise ValueError("阵列名称无效")
        if not isinstance(self.prefix, str) or not re.fullmatch(r"\S{1,12}", self.prefix):
            raise ValueError("触点前缀须为 1–12 个非空白字符")
        if self.kind not in ("grid", "strip") or self.cable_edge not in ("left", "right", "top", "bottom"):
            raise ValueError("阵列类型或引线方向无效")
        if any(isinstance(n, bool) or not isinstance(n, numbers.Integral) or n < 1 for n in (self.rows, self.cols)):
            raise ValueError("阵列行列数须为正整数")
        if self.rows * self.cols > 128:
            raise ValueError("阵列最多有 128 个触点")
        object.__setattr__(self, "rows", int(self.rows))
        object.__setattr__(self, "cols", int(self.cols))
        for attr, minimum, maximum in (
            ("pitch_mm", math.nextafter(0., 1.), 30.), ("contact_diameter_mm", .5, 10.),
            ("silicone_thickness_mm", .1, 3.), ("silicone_margin_mm", .5, 12.),
            ("silicone_opacity", .05, 1.),
        ):
            value = finite_number(getattr(self, attr), attr)
            if not minimum <= value <= maximum:
                raise ValueError(f"{attr} 超出范围")
            object.__setattr__(self, attr, value)
        if not isinstance(self.silicone_color, str) or not re.fullmatch(r"#[0-9a-fA-F]{6}", self.silicone_color):
            raise ValueError("硅胶颜色须使用 #rrggbb 格式")
        if self.surface_id is not None and (not isinstance(self.surface_id, str) or not self.surface_id.strip()):
            raise ValueError("阵列参考表面无效")
        if type(self.visible) is not bool or type(self.locked) is not bool:
            raise ValueError("阵列显示或锁定状态无效")
        object.__setattr__(self, "angle_deg", normalize_angle(self.angle_deg))
        for attr in ("center_mm", "row_dir_mm", "col_dir_mm"):
            value = getattr(self, attr)
            if value is not None:
                value = coordinate_tuple(value, 3)
                if attr != "center_mm" and not math.isclose(math.hypot(*value), 1., abs_tol=1.e-6):
                    raise ValueError("阵列切向量须为单位向量")
                object.__setattr__(self, attr, value)
        if self.row_dir_mm is not None and self.col_dir_mm is not None and abs(
            sum(a * b for a, b in zip(self.row_dir_mm, self.col_dir_mm))
        ) > 1.e-6:
            raise ValueError("阵列切向量须正交")
        names = self.contact_names
        if (not isinstance(names, (tuple, list)) or len(names) != self.rows * self.cols
                or any(not isinstance(name, str) or not name.strip() for name in names)
                or len(set(names)) != len(names)):
            raise ValueError("阵列尺寸与触点编号不符")
        object.__setattr__(self, "contact_names", tuple(names))


@dataclass(frozen=True)
class Contact:
    name: str
    photo_uv: tuple[float, float] | None
    xyz_mm: tuple[float, float, float] | None
    photo_source: str = "synthetic"
    position_source: str = "synthetic"
    size_mm2: float | None = None
    surface_id: str | None = None
    locked: bool = False
    occluded: bool = False
    bad_channel: bool = False
    reviewed: bool = False
    photo_marks: dict[str, tuple[float, float]] | None = None
    array_id: str | None = None
    normal_mm: tuple[float, float, float] | None = None
    contact_diameter_mm: float | None = None

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip() or any(c in self.name for c in "\r\n\t"):
            raise ValueError("触点名称无效")
        uv = None if self.photo_uv is None else coordinate_tuple(self.photo_uv, 2)
        xyz = None if self.xyz_mm is None else coordinate_tuple(self.xyz_mm, 3)
        if self.photo_source not in SOURCES or self.position_source not in SOURCES:
            raise ValueError("触点来源无效")
        if self.size_mm2 is not None and (not math.isfinite(self.size_mm2) or self.size_mm2 < 0):
            raise ValueError("触点面积无效")
        object.__setattr__(self, "photo_uv", uv)
        object.__setattr__(self, "xyz_mm", xyz)
        if self.array_id is not None:
            checked_array_id(self.array_id)
        if self.normal_mm is not None:
            object.__setattr__(self, "normal_mm", coordinate_tuple(self.normal_mm, 3))
        if self.contact_diameter_mm is not None:
            diameter = finite_number(self.contact_diameter_mm, "触点直径")
            if not .5 <= diameter <= 10:
                raise ValueError("触点直径须在 0.5–10 mm 之间")
            object.__setattr__(self, "contact_diameter_mm", diameter)
        if self.photo_marks is not None:
            object.__setattr__(self, "photo_marks", {
                key: coordinate_tuple(value, 2) for key, value in self.photo_marks.items()
            })

    def photo_point(self, photo_id, *, primary=False):
        if self.photo_marks is not None:
            return self.photo_marks.get(photo_id)
        return self.photo_uv if primary else None

    def with_photo_point(self, photo_id, uv, *, primary_photo_id=None):
        marks = dict(self.photo_marks or {})
        if self.photo_marks is None and self.photo_uv is not None and primary_photo_id is not None:
            marks[primary_photo_id] = self.photo_uv
        return replace(
            self, photo_uv=uv if photo_id == primary_photo_id else self.photo_uv,
            photo_source="manual", photo_marks={**marks, photo_id: uv},
        )


@dataclass(frozen=True)
class Placement:
    contacts: tuple[Contact, ...]
    selected: str = ""
    placement_id: str = PLACEMENT_ID
    stage: str = ""
    recorded_at: str = ""
    array_shape: tuple[int, int] | None = None
    pitch_mm: float | None = None
    photo_ids: tuple[str, ...] = ()
    registration: dict | None = None
    import_reference: dict | None = None
    array_anchors_mm: tuple | None = None
    cable_exit: str = ""
    operative_field: dict | None = None
    photo_landmarks: dict | None = None
    active_photo_id: str | None = None
    arrays: tuple[ElectrodeArray, ...] = ()
    active_array_id: str | None = None

    def __post_init__(self):
        names = tuple(contact.name for contact in self.contacts)
        if not names or len(names) != len(set(names)):
            raise ValueError("每次摆位至少需要一个触点，编号须唯一")
        if not self.selected:
            object.__setattr__(self, "selected", names[0])
        if self.selected not in names:
            raise ValueError("快照中的当前触点无效")
        if self.active_photo_id is not None and self.active_photo_id not in self.photo_ids:
            raise ValueError("当前照片必须关联至该摆位")
        if not PLACEMENT_NAME.fullmatch(self.placement_id):
            raise ValueError("摆位 ID 无效")
        object.__setattr__(self, "arrays", tuple(self.arrays))
        self.validate_arrays()
        ids = tuple(array.array_id for array in self.arrays)
        if self.active_array_id not in ids:
            object.__setattr__(self, "active_array_id", ids[0] if ids else None)
        if self.array_shape is not None:
            shape = tuple(self.array_shape)
            if len(shape) != 2 or min(shape) < 1 or (not self.arrays and math.prod(shape) != len(names)):
                raise ValueError("阵列尺寸与触点数不符")
            object.__setattr__(self, "array_shape", shape)
        if self.pitch_mm is not None and (not math.isfinite(self.pitch_mm) or self.pitch_mm <= 0):
            raise ValueError("阵列间距须大于零")
        object.__setattr__(self, "photo_ids", tuple(self.photo_ids))
        if self.array_anchors_mm is not None:
            object.__setattr__(self, "array_anchors_mm", tuple(
                coordinate_tuple(item, 3) for item in self.array_anchors_mm
            ))

    def validate_arrays(self):
        if not self.arrays:
            return
        if any(not isinstance(array, ElectrodeArray) for array in self.arrays):
            raise ValueError("阵列记录格式无效")
        ids = {array.array_id for array in self.arrays}
        if len(ids) != len(self.arrays):
            raise ValueError("阵列 ID 须唯一")
        contacts = {contact.name: contact for contact in self.contacts}
        owners = {}
        for array in self.arrays:
            for name in array.contact_names:
                if name not in contacts or name in owners:
                    raise ValueError("阵列触点缺失或重复归属")
                owners[name] = array.array_id
        if any(contact.array_id is not None and owners.get(contact.name) != contact.array_id
               for contact in self.contacts):
            raise ValueError("触点的阵列归属不一致")

    def array(self, array_id):
        for array in self.arrays:
            if array.array_id == array_id:
                return array
        raise ValueError("阵列 ID 不存在")

    def select_array(self, array_id):
        array = self.array(array_id)
        selected = self.selected if self.selected in array.contact_names else array.contact_names[0]
        return replace(self, active_array_id=array_id, selected=selected)

    def replace_array(self, edited):
        self.array(edited.array_id)
        return replace(self, arrays=tuple(
            edited if array.array_id == edited.array_id else array for array in self.arrays
        ))

    def contacts_for_array(self, array_id):
        contacts = {contact.name: contact for contact in self.contacts}
        return tuple(contacts[name] for name in self.array(array_id).contact_names)

    def contact(self, name):
        return self.contacts[self.contact_index(name)]

    def contact_index(self, name):
        for index, contact in enumerate(self.contacts):
            if contact.name == name:
                return index
        raise ValueError("触点编号不存在")

    def select(self, name):
        return replace(self, selected=name)

    def annotate(self, **changes):
        return self.replace_contact(replace(self.contact(self.selected), **changes))

    def replace_contact(self, edited):
        index = self.contact_index(edited.name)
        return replace(self, contacts=self.contacts[:index] + (edited,) + self.contacts[index + 1:])


SNAPSHOT_REFERENCE = {
    "schema_version": 1,
    "case_id": CASE_ID,
    "placement_id": PLACEMENT_ID,
    "frame_id": FRAME_ID,
    "surface_id": SURFACE_ID,
    "photo_id": PHOTO_ID,
    "photo_size": list(PHOTO_SIZE),
    "photo_coordinates": "column,row in source pixels, upper-left pixel centre is 0,0",
}


def write_json(path, value):
    content = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    with path.open("w", encoding="utf-8") as stream:
        stream.write(content)
        stream.flush()
        os.fsync(stream.fileno())


def atomic_bytes(path: Path, content: bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".save-", dir=path.parent) as temporary:
        staging = Path(temporary) / path.name
        with staging.open("wb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(staging, path)


def atomic_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".save-", dir=path.parent) as temporary:
        staging = Path(temporary) / path.name
        write_json(staging, value)
        os.replace(staging, path)


def validate_photo_bounds(uv, size):
    if uv is not None and any(not 0 <= value <= extent - 1 for value, extent in zip(uv, size)):
        raise ValueError("照片标注超出原图")


def save_snapshot(path: Path, placement: Placement):
    """Replace the saved snapshot only after writing its complete new revision."""
    result = {**SNAPSHOT_REFERENCE, **asdict(placement)}
    atomic_json(path, result)


def placement_from_dict(data):
    try:
        return Placement(**{
            **data, "contacts": tuple(Contact(**item) for item in data["contacts"]),
            "arrays": tuple(ElectrodeArray(**item) for item in data.get("arrays", ())),
        })
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError("快照中的触点记录不完整") from exc


def load_snapshot(path: Path):
    result = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(result, dict) or any(
        result.get(key) != value for key, value in SNAPSHOT_REFERENCE.items()
    ):
        raise ValueError("快照版本或参考空间与当前合成病例不符")
    placement = placement_from_dict({
        key: value for key, value in result.items() if key not in SNAPSHOT_REFERENCE or key == "placement_id"
    })
    for contact in placement.contacts:
        validate_photo_bounds(contact.photo_uv, PHOTO_SIZE)
    return placement


@contextmanager
def staged_export(root, stem):
    root.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    destination = root / f"{stem}-{timestamp}-{uuid.uuid4().hex[:8]}"
    with tempfile.TemporaryDirectory(prefix=".export-", dir=root) as temporary:
        staging = Path(temporary) / "bundle"
        staging.mkdir()
        yield staging, destination
        staging.rename(destination)


ARRAY_ELECTRODE_COLUMNS = {
    "material": {"Description": "Electrode contact material."},
    "manufacturer": {"Description": "Electrode manufacturer, if known."},
    "group": {"Description": "Display name of the electrode array."},
    "contact_diameter": {"Description": "Diameter of the electrode contact.", "Units": "mm"},
    "contact_spacing": {"Description": "Nominal center-to-center pitch of the array.", "Units": "mm"},
    "silicone_thickness": {"Description": "Thickness of the silicone substrate.", "Units": "mm"},
}


def array_contact_diameter(contact, array):
    return contact.contact_diameter_mm if contact.contact_diameter_mm is not None else (
        array.contact_diameter_mm if array is not None else None
    )


def coordinate_export_size(contact, array=None, *, legacy_default=False):
    if contact.size_mm2 is not None:
        return contact.size_mm2
    diameter = array_contact_diameter(contact, array)
    if diameter is None and legacy_default:
        diameter = CONTACT_DIAMETER_MM
    return math.pi * (diameter / 2) ** 2 if diameter is not None else None


def export_coordinates(root: Path, placement: Placement, coordinate_system=None, provenance=None,
                       contact_regions: dict[str, str] | None = None):
    """Publish a new directory containing the coordinates from one placement."""
    owners = {name: array for array in placement.arrays for name in array.contact_names}
    columns = dict(ARRAY_ELECTRODE_COLUMNS) if placement.arrays else {}
    if contact_regions:
        columns["anatomy"] = {"Description": "Nearest cortical parcellation region label from FreeSurfer surface annotation."}
    with staged_export(root, placement.placement_id) as (staging, destination):
        with (staging / "electrodes.tsv").open("w", encoding="utf-8", newline="") as table:
            writer = csv.writer(table, delimiter="\t", lineterminator="\n")
            writer.writerow(("name", "x", "y", "z", "size", *columns))
            for contact in placement.contacts:
                xyz = contact.xyz_mm or ("n/a",) * 3
                array = owners.get(contact.name)
                size = coordinate_export_size(contact, array, legacy_default=coordinate_system is None)
                extra = ()
                if placement.arrays:
                    diameter = array_contact_diameter(contact, array)
                    extra = (
                        "PtIr" if array else "n/a", "n/a", array.name if array else "n/a",
                        diameter if diameter is not None else "n/a", array.pitch_mm if array else "n/a",
                        array.silicone_thickness_mm if array else "n/a",
                    )
                if contact_regions:
                    extra += (contact_regions.get(contact.name) or "n/a",)
                writer.writerow((contact.name, *xyz, size if size is not None else "n/a", *extra))
        if columns:
            write_json(staging / "electrodes.json", columns)
        write_json(staging / "coordsystem.json", coordinate_system or COORDINATE_SYSTEM)
        if provenance is not None:
            write_json(staging / "localization.json", {
                **provenance, "placement": asdict(placement),
            })
    return destination


def export_photo_coordinates(root: Path, placement: Placement, photo, *, primary=False):
    """Publish stored observations for one associated photo in BIDS pixel order."""
    if photo.photo_id not in placement.photo_ids:
        raise ValueError("当前照片尚未关联至该摆位")
    with staged_export(root, f"{placement.placement_id}-pixels") as (staging, destination):
        with (staging / "electrodes.tsv").open("w", encoding="utf-8", newline="") as table:
            writer = csv.writer(table, delimiter="\t", lineterminator="\n")
            writer.writerow(("name", "x", "y", "z", "size"))
            for contact in placement.contacts:
                uv = contact.photo_point(photo.photo_id, primary=primary)
                validate_photo_bounds(uv, photo.size)
                row, column = uv[::-1] if uv is not None else ("n/a", "n/a")
                size = contact.size_mm2 if contact.size_mm2 is not None else "n/a"
                writer.writerow((contact.name, row, column, "n/a", size))
        width, height = photo.size
        write_json(staging / "coordsystem.json", {
            "iEEGCoordinateSystem": "Pixels",
            "iEEGCoordinateUnits": "pixels",
            "iEEGCoordinateSystemDescription": (
                f"Oriented photo.png ({photo.photo_id}, {width} × {height} pixels), "
                f"placement {placement.placement_id}. x is row, y is column, "
                "and the upper-left pixel centre is (0, 0)."
            ),
            "iEEGCoordinateProcessingDescription": "Stored photo observations without reprojection.",
        })
        (staging / "photo.png").write_bytes(photo.png)
    return destination
