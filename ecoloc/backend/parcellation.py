"""FreeSurfer vertex annotations, cortical display colors, and contact lookup."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
import re

from nibabel.freesurfer.io import read_annot
import numpy as np
import pyvista as pv
from scipy.spatial import cKDTree

from .placement import Contact


ATLAS_LABELS = {
    "aparc": "Desikan-Killiany (aparc)",
    "aparc.DKTatlas": "DKT (aparc.DKTatlas)",
    "aparc.a2009s": "Destrieux (aparc.a2009s)",
    "BA_exvivo": "Brodmann (BA_exvivo)",
}
_PREFERRED_ATLASES = ("aparc", "aparc.DKTatlas", "aparc.a2009s")
_UNLABELED = {"unknown", "corpuscallosum", "medialwall", "???", ""}
_NEUTRAL_RGB = {"muted": (128, 142, 145), "vivid": (134, 150, 152)}
_DIM_RGB = (86, 98, 106)


@dataclass(frozen=True)
class SurfaceParcellation:
    atlas_id: str
    label: str
    hemisphere: str
    vertex_labels: np.ndarray
    region_names: tuple[str, ...]
    region_rgb: np.ndarray
    source_path: Path | None = None


def parse_annot_filename(path: Path | str) -> tuple[str, str, str]:
    stem = Path(path).stem
    prefix, _, remainder = stem.partition(".")
    hemisphere, atlas_id = (prefix, remainder) if prefix in ("lh", "rh") and remainder else ("", stem)
    return hemisphere, atlas_id, ATLAS_LABELS.get(atlas_id, atlas_id)


def _check_vertex_count(labels: np.ndarray, expected_vertices: int) -> None:
    if len(labels) != expected_vertices:
        raise ValueError(f"注释文件顶点数（{len(labels)}）与皮层网格顶点数（{expected_vertices}）不匹配。")


def read_surface_annot(
    path: Path | str, *, expected_vertices: int | None = None, hemisphere: str = "",
    atlas_id: str | None = None, label: str | None = None,
) -> SurfaceParcellation:
    path = Path(path)
    try:
        labels, ctab, names = read_annot(str(path), orig_ids=False)
    except Exception as exc:
        # NiBabel raises plain Exception for missing tables and unsupported annotation versions.
        raise ValueError(f"无法读取 FreeSurfer 表面注释：{path.name}") from exc
    if expected_vertices is not None:
        _check_vertex_count(labels, expected_vertices)
    if ctab.ndim != 2 or ctab.shape[1] < 3 or not names or len(names) != len(ctab):
        raise ValueError("注释文件缺少有效的区域颜色表。")
    rgb = ctab[:, :3]
    if not np.isfinite(rgb).all() or np.any((rgb < 0) | (rgb > 255)):
        raise ValueError("注释文件的区域 RGB 值无效。")
    region_names = tuple(name.decode("utf-8") if isinstance(name, bytes) else name for name in names)
    file_side, file_atlas, _ = parse_annot_filename(path)
    hemisphere = hemisphere or file_side
    if hemisphere not in ("", "lh", "rh"):
        raise ValueError("皮层半球须为 lh 或 rh。")
    atlas_id = file_atlas if atlas_id is None else atlas_id
    if label is None:
        label = ATLAS_LABELS.get(atlas_id, atlas_id)
    return SurfaceParcellation(atlas_id, label, hemisphere, labels.astype(np.int32), region_names,
                               rgb.astype(np.uint8), path)


def discover_fs_annots(label_dir: Path, side: str, expected_vertices: int) -> list[tuple[Path, str, str]]:
    candidates = []
    for path in label_dir.glob(f"{side}.*.annot"):
        _, atlas_id, label = parse_annot_filename(path)
        candidates.append((path, atlas_id, label))
    priority = {atlas_id: index for index, atlas_id in enumerate(_PREFERRED_ATLASES)}
    found, seen = [], set()
    for path, atlas_id, label in sorted(candidates, key=lambda item: (priority.get(item[1], len(priority)), item[1])):
        if atlas_id in seen:
            continue
        try:
            read_surface_annot(path, expected_vertices=expected_vertices)
        except ValueError:
            continue
        found.append((path, atlas_id, label))
        seen.add(atlas_id)
    return found


def palette_rgb(
    region_rgb: np.ndarray, region_names: Sequence[str], *, palette: str = "muted",
    highlight_region: str | None = None,
) -> np.ndarray:
    if palette not in _NEUTRAL_RGB:
        raise ValueError(f"未知的皮层配色：{palette}")
    rgb = np.asarray(region_rgb, dtype=np.uint8)
    names = [name.strip().casefold() for name in region_names]
    unlabeled = np.array([name in _UNLABELED for name in names], dtype=bool)
    if highlight_region is not None:
        target = re.sub(r"^(lh|rh)\s*·\s*", "", highlight_region.strip().casefold())
        colors = np.empty_like(rgb)
        colors[:] = _DIM_RGB
        matches = np.array([name == target for name in names], dtype=bool)
        colors[matches] = rgb[matches]
        colors[matches & unlabeled] = _NEUTRAL_RGB["vivid"]
        return colors
    colors = (np.rint(.58 * rgb + .42 * np.array([156, 170, 172])).astype(np.uint8)
              if palette == "muted" else rgb.copy())
    colors[unlabeled] = _NEUTRAL_RGB[palette]
    return colors


def build_parcellated_display_mesh(
    full_mesh: pv.PolyData, parcellation: SurfaceParcellation, *, max_faces: int = 68000,
    palette: str = "muted", highlight_region: str | None = None,
) -> tuple[pv.PolyData, np.ndarray]:
    """Map display cells back to the full-resolution vertices after simplification."""
    _check_vertex_count(parcellation.vertex_labels, full_mesh.n_points)
    if max_faces and full_mesh.n_cells > max_faces:
        display = full_mesh.decimate(1 - max_faces / full_mesh.n_cells)
    else:
        display = full_mesh.copy(deep=True)
    _, indices = cKDTree(full_mesh.points).query(display.cell_centers().points)
    cell_vertex_indices = indices.astype(np.int32)
    recolor_parcellated_mesh(display, cell_vertex_indices, parcellation, palette=palette,
                             highlight_region=highlight_region)
    return display, cell_vertex_indices


def recolor_parcellated_mesh(
    display_mesh: pv.PolyData, cell_vertex_indices: np.ndarray, parcellation: SurfaceParcellation, *,
    palette: str = "muted", highlight_region: str | None = None,
) -> np.ndarray:
    colors = palette_rgb(parcellation.region_rgb, parcellation.region_names, palette=palette,
                         highlight_region=highlight_region)
    labels = parcellation.vertex_labels[cell_vertex_indices]
    valid = (labels >= 0) & (labels < len(colors))
    rgb = np.empty((len(labels), 3), dtype=np.uint8)
    rgb[:] = _NEUTRAL_RGB[palette] if highlight_region is None else _DIM_RGB
    rgb[valid] = colors[labels[valid]]
    current = display_mesh.cell_data.get("parcellation_rgb")
    if current is not None and current.shape == rgb.shape and current.dtype == rgb.dtype:
        current[:] = rgb
    else:
        display_mesh.cell_data["parcellation_rgb"] = rgb
    return rgb


def _hex_color(rgb: np.ndarray) -> str:
    return "#" + bytes(rgb).hex()


def parcellation_legend(
    parcellations: Sequence[SurfaceParcellation], *, palette: str = "muted",
) -> list[dict]:
    regions = {}
    for parc in parcellations:
        colors = palette_rgb(parc.region_rgb, parc.region_names, palette=palette)
        size = len(parc.region_names)
        labels = parc.vertex_labels[(parc.vertex_labels >= 0) & (parc.vertex_labels < size)]
        counts = np.bincount(labels, minlength=size)
        for index, name in enumerate(parc.region_names):
            if not counts[index] or name.strip().casefold() in _UNLABELED:
                continue
            region = regions.setdefault(name, {
                "name": name, "color": _hex_color(colors[index]), "vivid_color": _hex_color(parc.region_rgb[index]),
                "hemispheres": [], "vertex_count": 0,
            })
            region["vertex_count"] += int(counts[index])
            if parc.hemisphere and parc.hemisphere not in region["hemispheres"]:
                region["hemispheres"].append(parc.hemisphere)
    for region in regions.values():
        region["hemispheres"].sort()
    return [regions[name] for name in sorted(regions)]


def lookup_contact_regions(
    contacts: Sequence[Contact], cortical_surfaces: Sequence[tuple[str, pv.PolyData, SurfaceParcellation]], *,
    max_distance_mm: float = 15.0,
) -> dict[str, dict]:
    positioned = [contact for contact in contacts if contact.xyz_mm is not None]
    if not positioned:
        return {}
    coords = np.asarray([contact.xyz_mm for contact in positioned])
    nearest_distances = np.full(len(positioned), np.inf)
    matches = {}
    for layer_id, mesh, parc in cortical_surfaces:
        _check_vertex_count(parc.vertex_labels, mesh.n_points)
        if not mesh.n_points:
            continue
        distances, indices = cKDTree(mesh.points).query(coords)
        closer = (distances < nearest_distances) & (distances <= max_distance_mm)
        nearest_distances[closer] = distances[closer]
        colors = palette_rgb(parc.region_rgb, parc.region_names)
        for i in np.flatnonzero(closer):
            name = positioned[i].name
            label_index = parc.vertex_labels[indices[i]]
            if not 0 <= label_index < len(parc.region_names):
                matches.pop(name, None)
                continue
            region = parc.region_names[label_index]
            if region.strip().casefold() in _UNLABELED:
                matches.pop(name, None)
                continue
            hemi = parc.hemisphere
            matches[name] = {
                "region": region, "hemisphere": hemi, "label": f"{hemi} · {region}" if hemi else region,
                "atlas_id": parc.atlas_id, "distance_mm": round(float(distances[i]), 2),
                "color": _hex_color(colors[label_index]), "layer_id": layer_id,
            }
    return matches
