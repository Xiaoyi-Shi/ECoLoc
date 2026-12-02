"""Load the synthetic case and locally supplied BrainTRACE bundles."""

from dataclasses import dataclass
from hashlib import file_digest, sha256
from io import BytesIO
from pathlib import Path, PureWindowsPath
import csv
import json
import math
from threading import RLock
from typing import TYPE_CHECKING

import nibabel as nib
import numpy as np
from PIL import Image, ImageOps
import pyvista as pv
from scipy.io import loadmat

from .imaging import MaskVolume, affine_ok, read_fs_surface
from .parcellation import SurfaceParcellation, discover_fs_annots, read_surface_annot
from .placement import (
    CASE_ID, CONTACT_DIAMETER_MM, COORDINATE_SYSTEM, FRAME_ID, PHOTO_ID, PHOTO_SIZE, SURFACE_ID,
    Contact, Placement,
)
from .synthetic import COLUMNS, PITCH_MM, ROWS, make_photo, make_placement, make_surface
from .vascular_3d import VascularVolume3D
from .ventricles import VENTRICLE_COLOR, VENTRICLE_LABEL, VENTRICLE_LAYER_ID, VENTRICLE_MASK_LABEL, VENTRICLE_OPACITY

if TYPE_CHECKING:
    from .asset_catalog import AssetCatalog


_case_manifest_lock = RLock()
NATIVE_TUMOR_SURFACE = "native_space/surfaces/tumor.vtp"


@dataclass(frozen=True)
class Photo:
    photo_id: str
    label: str
    size: tuple[int, int]
    png: bytes

    @classmethod
    def read(cls, path, index):
        with Image.open(path) as source:
            oriented = ImageOps.exif_transpose(source).convert("RGB")
            clean = Image.frombytes("RGB", oriented.size, oriented.tobytes())
            with BytesIO() as stream:
                clean.save(stream, format="PNG")
                png = stream.getvalue()
        return cls(f"photo-{sha256(png).hexdigest()[:20]}", f"术野照片 {index:02}", clean.size, png)


@dataclass(frozen=True)
class Layer:
    layer_id: str
    label: str
    mesh: object
    color: str
    opacity: float = 1.
    pickable: bool = False
    placement_surface: bool = False
    visible: bool = True
    parcellations: tuple[SurfaceParcellation, ...] = ()
    hemisphere: str = ""


@dataclass(frozen=True)
class MeasurementSurface:
    layer_id: str
    label: str
    mesh: pv.PolyData


@dataclass(frozen=True)
class Case:
    case_id: str
    label: str
    frame_id: str
    coordinate_system: dict
    reference: dict
    layers: tuple[Layer, ...]
    surface_id: str
    placement: Placement
    photos: tuple[Photo, ...] = ()
    masks: tuple[MaskVolume, ...] = ()
    brain: MaskVolume | None = None
    synthetic: bool = False
    measurement_surfaces: tuple[MeasurementSurface, ...] = ()
    reference_image: object | None = None
    vascular_volume: VascularVolume3D | None = None
    manifest_path: Path | None = None
    assets: "AssetCatalog | None" = None
    active_vascular_method: str | None = None

    def photo(self, photo_id):
        return next((photo for photo in self.photos if photo.photo_id == photo_id), None)

    def matches_reference(self, reference):
        if reference == self.reference:
            return True
        if not isinstance(reference, dict):
            return False
        files = self.reference.get("files")
        saved_files = reference.get("files")
        if not isinstance(files, dict) or not isinstance(saved_files, dict):
            return False
        display_assets = {"vascular_volume", VENTRICLE_LAYER_ID, "ventricles_surface"}
        files = {key: value for key, value in files.items() if key not in display_assets}
        saved_files = {key: value for key, value in saved_files.items() if key not in display_assets}
        current = {**self.reference, "files": files}
        saved = {**reference, "files": saved_files}
        if current == saved:
            return True
        if self.frame_id == "fsaverage scanner RAS+" and self.brain is not None:
            # Template projects created before envelope placement did not include the brain mask.
            return saved == {**current, "files": {key: value for key, value in files.items() if key != "brain"}}
        return False

    @property
    def provenance(self):
        return {
            "case_id": self.case_id,
            "frame_id": self.frame_id,
            "reference": self.reference,
            "photos": {photo.photo_id: list(photo.size) for photo in self.photos},
            "photo_coordinates": "column,row in oriented source pixels, upper-left pixel centre is 0,0",
        }


def file_hash(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def synthetic_case():
    placement = make_placement()
    contacts = tuple(
        Contact(item.name, item.photo_uv, item.xyz_mm, size_mm2=math.pi * (CONTACT_DIAMETER_MM / 2) ** 2,
                surface_id=SURFACE_ID) for item in placement.contacts
    )
    placement = Placement(contacts, array_shape=(ROWS, COLUMNS), pitch_mm=PITCH_MM, photo_ids=(PHOTO_ID,))
    layers = (Layer(SURFACE_ID, "合成贴合面", make_surface(), "#879f9d", pickable=True, placement_surface=True),)
    return Case(
        CASE_ID, "合成病例", FRAME_ID, COORDINATE_SYSTEM, {"surface_id": SURFACE_ID},
        layers, SURFACE_ID, placement, (Photo(PHOTO_ID, "合成术野", PHOTO_SIZE, make_photo(placement)),),
        synthetic=True,
    )


def fsaverage_case(root):
    """Open local FreeSurfer template anatomy with an empty demonstration array."""
    root = Path(root)
    t1_path = root / "mri" / "T1.mgz"
    if not t1_path.is_file():
        raise ValueError("fsaverage 目录中缺少 mri/T1.mgz")
    reference = nib.load(t1_path)
    affine = affine_ok(reference.affine)
    tkr = affine_ok(reference.header.get_vox2ras_tkr())
    files = {"reference_volume": {"sha256": file_hash(t1_path)}}
    layers = []
    for side, label in (("lh", "左半球皮层"), ("rh", "右半球皮层")):
        path = root / "surf" / f"{side}.pial"
        if not path.is_file():
            raise ValueError(f"fsaverage 目录中缺少 surf/{side}.pial")
        layer_id = f"{side}-pial"
        mesh = read_fs_surface(path, reference)
        parcellations = tuple(
            read_surface_annot(annotation, expected_vertices=mesh.n_points, hemisphere=side,
                               atlas_id=atlas_id, label=atlas_label)
            for annotation, atlas_id, atlas_label in discover_fs_annots(root / "label", side, mesh.n_points)
        )
        layers.append(Layer(layer_id, label, mesh, "#9eb0aa", pickable=True,
                            parcellations=parcellations, hemisphere=side))
        files[layer_id] = {"sha256": file_hash(path)}
    contacts = tuple(Contact(f"G{n:02}", None, None, "unavailable", "unavailable")
                     for n in range(1, 1 + ROWS * COLUMNS))
    placement = Placement(contacts, stage="模板摆位", array_shape=(ROWS, COLUMNS), pitch_mm=PITCH_MM)
    brain_path = root / "mri" / "brain.mgz"
    brain = None
    if brain_path.is_file():
        brain = MaskVolume.read(brain_path, "模板去颅骨脑体积", positive_intensity=True, reference=reference)
        files["brain"] = {"sha256": file_hash(brain_path)}
    coordinate_system = {
        "iEEGCoordinateSystem": "Other",
        "iEEGCoordinateUnits": "mm",
        "iEEGCoordinateSystemDescription": "Scanner RAS+ of the local FreeSurfer fsaverage T1 template, in mm.",
        "iEEGCoordinateProcessingDescription": "Interactive template demonstration with manually assigned positions.",
    }
    source = {"files": files, "voxel_to_scanner_ras": affine.tolist(),
              "surface_ras_to_scanner_ras": (affine @ np.linalg.inv(tkr)).tolist()}
    case_id = "FSAVERAGE-" + files["reference_volume"]["sha256"][:10]
    return Case(case_id, "FreeSurfer fsaverage 演示", "fsaverage scanner RAS+", coordinate_system,
                source, tuple(layers), layers[0].layer_id, placement, brain=brain, reference_image=reference)


def bundle_path(root):
    root = Path(root)
    if (root / "T1.mgz").is_file():
        return root
    matches = sorted(item for item in root.iterdir() if item.is_dir() and (item / "T1.mgz").is_file())
    if len(matches) != 1:
        raise ValueError("请指定包含 T1.mgz 的单个 BrainTRACE 病例目录")
    return matches[0]


def decode_coordinate_frame(source_frame, tkr_to_scanner):
    transforms = {
        "surface-ras": tkr_to_scanner,
        "scanner-ras": np.eye(4),
        "scanner-lps": np.diag([-1, -1, 1, 1]),
    }
    try:
        return transforms[source_frame]
    except KeyError as exc:
        raise ValueError("需要明确输入电极坐标空间") from exc


def read_contacts(path, transform, source="imported"):
    transform = affine_ok(transform)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="," if path.suffix.lower() == ".csv" else "\t")
        if not {"name", "x", "y", "z"}.issubset(reader.fieldnames or ()):
            raise ValueError("电极文件须包含 name、x、y、z")
        contacts = []
        for row in reader:
            values = [(row.get(key) or "").strip() for key in "xyz"]
            missing = [value.lower() in ("", "n/a", "na") for value in values]
            if any(missing) and not all(missing):
                raise ValueError("三维坐标须完整或全部缺失")
            xyz = None if all(missing) else tuple(
                nib.affines.apply_affine(transform, [float(value) for value in values]).tolist()
            )
            size = (row.get("size") or "").strip()
            contacts.append(Contact(
                (row.get("name") or "").strip(), None, xyz, "unavailable",
                source if xyz is not None else "unavailable",
                size_mm2=float(size) if size.lower() not in ("", "n/a", "na") else None,
            ))
    return tuple(contacts)


def load_braintrace(root, source_frame, photo_paths=(), brain_mask=None):
    root = bundle_path(root)
    t1_path = root / "T1.mgz"
    t1 = nib.load(t1_path)
    if len(t1.shape) != 3:
        raise ValueError("BrainTRACE T1.mgz 须为三维体积")
    vox2ras = affine_ok(t1.affine)
    tkr = affine_ok(t1.header.get_vox2ras_tkr())
    tkr_to_scanner = vox2ras @ np.linalg.inv(tkr)
    ras_file = root / "RAS_Transforms.mat"
    if ras_file.is_file():
        transforms = loadmat(ras_file, simplify_cells=True).get("RAS", {})
        if not isinstance(transforms, dict) or any(
            key not in transforms or not np.allclose(affine_ok(transforms[key]), expected, atol=2e-4, rtol=0)
            for key, expected in (("vox2ras", vox2ras), ("tkrvox2ras", tkr))
        ):
            raise ValueError("BrainTRACE RAS_Transforms.mat 与 T1.mgz 不一致")
    layers = []
    files = {"reference_volume": {"name": t1_path.name, "sha256": file_hash(t1_path)}}
    for side, label in (("lh", "左半球皮层"), ("rh", "右半球皮层")):
        path = root / f"{side}.pial.T1"
        if path.is_file():
            layer_id = f"{side}-pial"
            mesh = read_fs_surface(path, t1)
            layers.append(Layer(layer_id, label, mesh, "#9eb0aa", pickable=True))
            files[layer_id] = {"name": path.name, "sha256": file_hash(path)}
    if not layers:
        raise ValueError("BrainTRACE 目录中缺少 lh.pial.T1 或 rh.pial.T1")
    masks = []
    for layer_id, label, filename, color in (
        ("tumor", "病灶掩膜", "TumorMask.mgz", "#e6ae79"),
        ("vascular", "血管掩膜", "PostGad_BrainMask_Vasc.mgz", "#7bcfd0"),
    ):
        path = root / filename
        if path.is_file():
            volume = MaskVolume.read(path, label, reference=t1)
            masks.append(volume)
            layers.append(Layer(layer_id, label, volume.surface(), color, .62))
            files[layer_id] = {"name": path.name, "sha256": file_hash(path)}
    vascular_volume = None
    for filename in ("slicer_vasc.mgz", "slicer_vasc.nii.gz"):
        path = root / filename
        if path.is_file():
            vascular_volume = VascularVolume3D.read(path, reference=t1)
            files["vascular_volume"] = {"name": path.name, "sha256": file_hash(path)}
            break
    brain_path = brain_mask if brain_mask is not None else root / "brain.mgz"
    brain = None
    if brain_mask is not None or brain_path.is_file():
        brain = MaskVolume.read(
            brain_path, "去颅骨脑体积", positive_intensity=brain_mask is None, reference=t1,
        )
    if brain is not None:
        files["brain"] = {"sha256": file_hash(brain_path), "source": "bundle" if brain_mask is None else "binary mask"}
    transform = decode_coordinate_frame(source_frame, tkr_to_scanner)
    electrodes_path = root / "electrodes.tsv"
    contacts = read_contacts(electrodes_path, transform)
    photos = tuple(Photo.read(path, index) for index, path in enumerate(photo_paths, 1))
    placement = Placement(contacts, stage="BrainTRACE 导入", photo_ids=tuple(photo.photo_id for photo in photos))
    case_id = "BT-" + files["reference_volume"]["sha256"][:10]
    reference = {
        "files": files,
        "electrode_source": {"name": electrodes_path.name, "sha256": file_hash(electrodes_path)},
        "electrode_input_frame": source_frame,
        "electrode_input_to_scanner_ras": transform.tolist(),
        "voxel_to_scanner_ras": vox2ras.tolist(),
        "voxel_to_surface_ras": tkr.tolist(),
        "surface_ras_to_scanner_ras": tkr_to_scanner.tolist(),
    }
    coordinate_system = {
        "iEEGCoordinateSystem": "Other",
        "iEEGCoordinateUnits": "mm",
        "iEEGCoordinateSystemDescription": (
            "Subject-native scanner RAS+ of T1.mgz (right, anterior, superior; millimetres). "
            f"T1.mgz SHA-256: {files['reference_volume']['sha256']}."
        ),
        "iEEGCoordinateProcessingDescription": (
            "Input frame selected at import. Imported positions transformed into scanner RAS; "
            "manual coordinates are kept in that frame. See localization.json for provenance."
        ),
    }
    return Case(case_id, "BrainTRACE 病例", "T1 scanner RAS+", coordinate_system, reference,
                tuple(layers), layers[0].layer_id, placement, photos, tuple(masks), brain, reference_image=t1,
                vascular_volume=vascular_volume)


def load_reference_volume(path):
    image = nib.load(path)
    if len(image.shape) != 3:
        raise ValueError("参考 T1 须为三维体积")
    affine_ok(image.affine)
    if hasattr(image.header, "get_xyzt_units") and image.header.get_xyzt_units()[0] not in ("mm", "unknown"):
        raise ValueError("参考影像的空间单位须为毫米")
    return image


def case_asset_path(root, value):
    """Resolve a relative manifest path within the case directory."""
    if not isinstance(value, (str, Path)) or not str(value).strip():
        raise ValueError("病例资产须使用病例目录内的相对路径")
    relative = PureWindowsPath(value)
    if relative.anchor or any(":" in part for part in relative.parts) or relative.is_reserved():
        raise ValueError("病例资产须使用病例目录内的相对路径")
    root = Path(root).resolve()
    path = root.joinpath(*relative.parts).resolve()
    if path == root or not path.is_relative_to(root):
        raise ValueError(f"病例资产超出病例目录：{value}")
    return path


def saved_hd_bet_mask(case):
    """Locate the mask saved by older T1 imports without a brain manifest entry."""
    if case.manifest_path is None:
        return None
    try:
        path = case_asset_path(case.manifest_path.parent, "envelope/hd-bet-mask.nii.gz")
    except (OSError, ValueError):
        return None
    return path if path.is_file() else None


def has_registered_brain_mask(case):
    return case.reference_image is not None and (case.brain is not None or saved_hd_bet_mask(case) is not None)


def tumor_mask(case):
    return next((mask for mask in case.masks if mask.label == "病灶掩膜"), None)


def _load_ventricle_layer(root, data, reference, assets, files):
    mesh = None
    if "ventricles_surface" in data:
        definition = data["ventricles_surface"]
        source = case_asset_path(root, definition["path"])
        if source.is_file():
            frame = definition["frame"]
            mesh = load_world_mesh(source, frame)
            files["ventricles_surface"] = {"sha256": file_hash(source), "input_frame": frame}
    if assets is not None:
        mask_path = assets.spaces["native_space"].overlays.get(VENTRICLE_LAYER_ID)
        if mask_path is not None:
            if mesh is None:
                mask = MaskVolume.read(mask_path, VENTRICLE_MASK_LABEL, reference=reference, allow_uniform=True)
                if mask.mask.any():
                    mesh = mask.surface()
            files[VENTRICLE_LAYER_ID] = {"sha256": file_hash(mask_path)}
    if mesh is not None:
        return Layer(VENTRICLE_LAYER_ID, VENTRICLE_LABEL, mesh, VENTRICLE_COLOR, VENTRICLE_OPACITY)
    return None


def load_manifest(path, photo_paths=()):
    """Read an explicit manifest of already registered case assets."""
    from .asset_catalog import NATIVE, discover_case_assets, select_vascular_method

    path = Path(path).absolute()
    root = path.parent.resolve()
    path = case_asset_path(root, path.name)
    # Keep the manifest and its replaceable volume from the same revision.
    with _case_manifest_lock:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("病例清单必须是 JSON 对象")
        try:
            t1_path = case_asset_path(root, data["reference"])
            coordinate_path = case_asset_path(root, data["electrodes"]) if "electrodes" in data else None
            source_frame = data["electrode_frame"] if coordinate_path is not None else "scanner-ras"
            surfaces = data["surfaces"]
        except (KeyError, TypeError) as exc:
            raise ValueError("病例清单缺少参考影像、表面或已有电极表的坐标系") from exc
        t1 = load_reference_volume(t1_path)
        assets = discover_case_assets(root, t1_path, data)
        method = assets.default_method if assets else None
        named_vascular = assets.spaces[NATIVE].vascular.values() if assets and data.get("vascular_volume_override") else ()
        vascular_volume = None
        files = {"reference_volume": {"sha256": file_hash(t1_path)}}
        if "vascular_volume" in data:
            source = case_asset_path(root, data["vascular_volume"])
            if method is None:
                vascular_volume = VascularVolume3D.read(source, reference=t1)
            files["vascular_volume"] = {"sha256": file_hash(source)}
        ventricles = _load_ventricle_layer(root, data, t1, assets, files)
    ras = t1.affine
    fs = None
    if "freesurfer_reference" in data:
        fs_path = case_asset_path(root, data["freesurfer_reference"])
        fs = nib.load(fs_path)
    elif hasattr(t1.header, "get_vox2ras_tkr"):
        fs = t1
    surface_to_scanner = None
    if fs is not None:
        if not hasattr(fs.header, "get_vox2ras_tkr"):
            raise ValueError("FreeSurfer 参考须为有效的 MGZ 或 MGH 体积")
        surface_to_scanner = affine_ok(fs.affine) @ np.linalg.inv(fs.header.get_vox2ras_tkr())
    if source_frame == "surface-ras" and surface_to_scanner is None:
        raise ValueError("surface RAS 输入需要相应的 FreeSurfer MGZ 参考")
    transform = decode_coordinate_frame(source_frame, surface_to_scanner)
    reference_hash = files["reference_volume"]["sha256"]
    if "freesurfer_reference" in data:
        files["freesurfer_reference"] = {"sha256": file_hash(fs_path)}
    layers = []
    for index, definition in enumerate(surfaces, 1):
        source = case_asset_path(root, definition["path"])
        frame = definition["frame"]
        color = "#9eb0aa"
        layer_id = f"surface-{index:02}"
        pial = definition.get("pial", False)
        is_placement = definition.get("placement_surface", not pial)
        if not isinstance(is_placement, bool):
            raise ValueError("表面贴合标记须为布尔值")
        if pial:
            layer_id += "-pial"
        if frame == "surface-ras":
            if fs is None:
                raise ValueError("FreeSurfer 表面缺少参考 MGZ")
            mesh = read_fs_surface(source, fs)
        elif frame in ("scanner-ras", "scanner-lps"):
            mesh = load_world_mesh(source, frame)
        else:
            raise ValueError("表面坐标空间无效")
        hemisphere = definition.get("hemisphere") or next(
            (side for side in ("lh", "rh") if source.name.lower().startswith((f"{side}_", f"{side}."))), "",
        )
        if hemisphere not in ("", "lh", "rh"):
            raise ValueError("皮层半球须为 lh 或 rh。")
        parcellations = tuple(
            read_surface_annot(case_asset_path(root, item["path"]), expected_vertices=mesh.n_points,
                               hemisphere=hemisphere, atlas_id=item.get("id"), label=item.get("label"))
            for item in definition.get("parcellations", ())
        )
        files[layer_id] = {"sha256": file_hash(source), "input_frame": frame}
        label = str(definition.get("label") or (f"皮层表面 {index}" if pial else f"导入贴合面 {index}"))
        layers.append(Layer(layer_id, label, mesh, color, pickable=True, placement_surface=is_placement,
                            parcellations=parcellations, hemisphere=hemisphere))
    if not layers:
        raise ValueError("病例清单至少需要一个对齐的表面")
    cortical = data.get("cortical_surfaces", {})
    cortical_labels = {"lh.pial": "左半球皮层外表面", "rh.pial": "右半球皮层外表面",
                       "lh.white": "左半球灰白质界面", "rh.white": "右半球灰白质界面"}
    if not isinstance(cortical, dict) or cortical.keys() - cortical_labels.keys():
        raise ValueError("皮层参考图层须以 lh.pial、rh.pial、lh.white 或 rh.white 标识")
    # Display meshes do not enter the placement reference fingerprint or the picking layers.
    for key, label in cortical_labels.items():
        if key in cortical:
            mesh = load_world_mesh(case_asset_path(root, cortical[key]), "scanner-ras")
            color = "#ddd4c5" if key.endswith(".pial") else "#b1bdcf"
            layers.append(Layer(f"cortex-{key}", label, mesh, color, .85, visible=False))
    masks = []
    for kind, label, color in (("tumor", "病灶掩膜", "#e6ae79"), ("vascular", "血管掩膜", "#7bcfd0")):
        if kind not in data:
            continue
        mask_path = case_asset_path(root, data[kind])
        if kind != "vascular" or (method is None and not any(mask_path == result.mask for result in named_vascular)):
            mask = MaskVolume.read(mask_path, label, reference=t1, allow_uniform=kind == "tumor")
            if kind != "tumor" or mask.mask.any():
                layers.append(Layer(kind, label, mask.surface(), color, .62))
                masks.append(mask)
        files[kind] = {"sha256": file_hash(mask_path)}
    measurement_surfaces = []
    for kind, label, color in (("tumor", "病灶表面", "#e6ae79"), ("vascular", "血管表面", "#7bcfd0")):
        key = f"{kind}_surface"
        if key not in data:
            continue
        definition = data[key]
        source = case_asset_path(root, definition["path"])
        if (kind == "tumor" and "tumor" in data and not any(mask.label == "病灶掩膜" for mask in masks)
                and source == case_asset_path(root, NATIVE_TUMOR_SURFACE) and not source.exists()):
            continue
        if kind == "vascular" and (method is not None or any(source == result.surface for result in named_vascular)):
            files[key] = {"sha256": file_hash(source), "input_frame": definition["frame"]}
            continue
        mesh = load_world_mesh(source, definition["frame"]).clean()
        if mesh.n_open_edges or not mesh.is_manifold:
            raise ValueError(f"{label}须是闭合网格，以定义有符号距离")
        layers.append(Layer(key, label, mesh, color, .55))
        measurement_surfaces.append(MeasurementSurface(key, label, mesh))
        files[key] = {"sha256": file_hash(source), "input_frame": definition["frame"]}
    if ventricles is not None:
        layers.append(ventricles)
    brain = None
    if "brain" in data:
        source = case_asset_path(root, data["brain"])
        brain = MaskVolume.read(source, "去颅骨脑体积", positive_intensity=True, reference=t1)
        files["brain"] = {"sha256": file_hash(source)}
    photos = tuple(Photo.read(item, index) for index, item in enumerate(
        [case_asset_path(root, image) for image in data.get("photos", [])] + list(photo_paths), 1
    ))
    contacts = (read_contacts(coordinate_path, transform) if coordinate_path is not None else
                (Contact("G01", None, None, "unavailable", "unavailable"),))
    placement = Placement(
        contacts, stage=data.get("stage", "导入摆位"), photo_ids=tuple(photo.photo_id for photo in photos)
    )
    reference = {
        "files": files, "electrode_source": {"sha256": file_hash(coordinate_path)} if coordinate_path is not None else None,
        "electrode_input_frame": source_frame, "electrode_input_to_scanner_ras": transform.tolist(),
        "voxel_to_scanner_ras": ras.tolist(),
        "surface_ras_to_scanner_ras": surface_to_scanner.tolist() if surface_to_scanner is not None else None,
    }
    coordinates = {
        "iEEGCoordinateSystem": "Other",
        "iEEGCoordinateUnits": "mm",
        "iEEGCoordinateSystemDescription": (
            f"Subject-native scanner RAS+ frame of the reference image (SHA-256 {reference_hash})."
        ),
        "iEEGCoordinateProcessingDescription": "Source frame and transformations are stored in localization.json.",
    }
    label = str(data.get("label") or "").strip() or "本地病例"
    case = Case("CASE-" + reference_hash[:10], label, "病例 scanner RAS+", coordinates, reference,
                tuple(layers), layers[0].layer_id, placement, photos, tuple(masks), brain,
                measurement_surfaces=tuple(measurement_surfaces), reference_image=t1,
                vascular_volume=vascular_volume, manifest_path=path, assets=assets)
    return select_vascular_method(case, method) if method is not None else case


def load_world_mesh(source, frame):
    if source.suffix.lower() not in (".vtp", ".vtk", ".stl", ".ply"):
        raise ValueError("scanner RAS/LPS 表面须使用 VTP、VTK、STL 或 PLY")
    if frame not in ("scanner-ras", "scanner-lps"):
        raise ValueError("网格须声明 scanner RAS 或 scanner LPS 空间")
    mesh = pv.read(source)
    if not isinstance(mesh, pv.PolyData) or not mesh.n_cells or not np.isfinite(mesh.points).all():
        raise ValueError("表面文件缺少有效的多边形")
    mesh = mesh.triangulate(pass_verts=False, pass_lines=False)
    if not mesh.n_faces:
        raise ValueError("表面没有三角形")
    if frame == "scanner-lps":
        mesh.points = nib.affines.apply_affine(np.diag([-1, -1, 1, 1]), mesh.points)
    return mesh
