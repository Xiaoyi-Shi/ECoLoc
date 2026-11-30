"""Surface-conformed geometry for visualizing localized ECoG arrays."""

from dataclasses import dataclass
import math

import numpy as np
import pyvista as pv
from scipy.interpolate import RegularGridInterpolator

from .placement import ElectrodeArray, array_contact_diameter
from .registration import unit
from .template import surface_cell_normals, tangent_frame


SHEET_CLEARANCE_MM = .10
MAX_SHEET_LIFT_MM = 1.2
SAMPLES_PER_PITCH = 6
PREVIEW_SAMPLES_PER_PITCH = 2


@dataclass
class ElectrodeArrayVisuals:
    array_id: str
    silicone_mesh: pv.PolyData
    first_marker_mesh: pv.PolyData
    lead_tail_mesh: pv.PolyData
    wires_mesh: pv.PolyData
    contact_frames: dict[str, tuple[tuple[float, float, float], tuple[float, float, float]]]
    gizmo: dict | None = None


def _unit_rows(vectors):
    lengths = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.maximum(lengths, 1.e-12)


def _surface_projection(surface, points):
    """Project a batch and interpolate outward point normals across triangular faces."""
    cells, snapped = surface.find_closest_cell(points, return_closest_point=True)
    normals = _unit_rows(surface_cell_normals(surface)[cells].astype(float))
    if not surface.is_all_triangles:
        return snapped, normals

    vertex_ids = surface.regular_faces[cells]
    start, edge_b, edge_c = np.moveaxis(np.asarray(surface.points[vertex_ids], dtype=float), 1, 0)
    edge_b, edge_c = edge_b - start, edge_c - start
    cross = np.cross(edge_b, edge_c)
    area_sq = np.sum(cross ** 2, axis=1)
    relative = snapped - start
    with np.errstate(divide="ignore", invalid="ignore"):
        weight_b = np.sum(np.cross(relative, edge_c) * cross, axis=1) / area_sq
        weight_c = np.sum(np.cross(edge_b, relative) * cross, axis=1) / area_sq
    weights = np.column_stack((1. - weight_b - weight_c, weight_b, weight_c))
    point_normals = surface.point_data.active_normals
    if point_normals is None:
        revision = surface.GetMTime()
        cached = getattr(surface, "_ecoloc_point_normals", None)
        if cached is None or cached[0] != revision:
            cached = revision, np.asarray(surface.point_normals)
            surface._ecoloc_point_normals = cached
        point_normals = cached[1]
    smooth = _unit_rows(np.einsum("ij,ijk->ik", weights, point_normals[vertex_ids]))
    alignment = np.sum(smooth * normals, axis=1)
    # A sharp fold can make a vertex normal unsuitable on one of its incident faces.
    valid = alignment > .25
    normals[valid] = smooth[valid]
    return snapped, normals


def _visual_frame(array, contacts, surface):
    located = [contact for contact in contacts if contact.xyz_mm is not None]
    center = array.center_mm if array.center_mm is not None else np.mean([item.xyz_mm for item in located], axis=0)
    if surface is not None:
        return tangent_frame(surface, center, hint_row=array.row_dir_mm, hint_col=array.col_dir_mm, angle_deg=(
            array.angle_deg if array.row_dir_mm is None and array.col_dir_mm is None else 0.
        ))

    grid = np.asarray([contact.xyz_mm or (np.nan,) * 3 for contact in contacts]).reshape(array.rows, array.cols, 3)
    directions = []
    for hint, increments in ((array.row_dir_mm, np.diff(grid, axis=1)), (array.col_dir_mm, np.diff(grid, axis=0))):
        finite = increments[np.isfinite(increments).all(axis=-1)]
        estimate = np.mean(finite, axis=0) if len(finite) else np.zeros(3)
        directions.append(np.asarray(hint) if hint is not None else estimate)
    row, col = directions
    saved = [item.normal_mm for item in located if item.normal_mm is not None]
    normal = np.cross(row, col)
    if saved and np.linalg.norm(np.mean(saved, axis=0)) > 1.e-9:
        normal = np.mean(saved, axis=0)
    if np.linalg.norm(normal) < 1.e-9:
        normal = np.array([0., 0., 1.])
    normal = unit(normal)
    row = row - (row @ normal) * normal
    if np.linalg.norm(row) < 1.e-9:
        row = np.cross(col, normal)
    if np.linalg.norm(row) < 1.e-9:
        row = np.cross(np.eye(3)[np.argmin(np.abs(normal))], normal)
    row = unit(row)
    return np.asarray(center), normal, row, np.cross(normal, row)


class _ArraySurface:
    """Map the array's millimeter coordinates to a localized contact lattice."""

    def __init__(self, array, positions, normals, row, surface):
        self.surface = surface
        self.u = (np.arange(array.cols) - (array.cols - 1) / 2) * array.pitch_mm
        self.v = (np.arange(array.rows) - (array.rows - 1) / 2) * array.pitch_mm
        self.row = row
        grid = np.stack(np.meshgrid(self.u, self.v), axis=-1).reshape(-1, 2)
        missing = ~np.isfinite(positions).all(axis=1)
        if np.any(missing):
            available = np.flatnonzero(~missing)
            distances = np.linalg.norm(grid[missing, None] - grid[available], axis=-1)
            nearest = available[np.argmin(distances, axis=1)]
            delta = grid[missing] - grid[nearest]
            tangent = self._offsets(delta, normals[nearest])
            positions[missing] = positions[nearest] + tangent
            normals[missing] = normals[nearest]
        values = np.column_stack((positions, normals)).reshape(array.rows, array.cols, 6)
        self.interpolate = RegularGridInterpolator((self.v, self.u), values)

    def _offsets(self, delta, normals):
        row = _unit_rows(self.row - np.sum(self.row * normals, axis=-1, keepdims=True) * normals)
        normal_col = np.cross(normals, row)
        return delta[..., :1] * row + delta[..., 1:] * normal_col

    def sample(self, uv):
        domain = np.clip(uv, [self.u[0], self.v[0]], [self.u[-1], self.v[-1]])
        values = self.interpolate(domain[:, ::-1])
        normals = _unit_rows(values[:, 3:])
        points = values[:, :3] + self._offsets(uv - domain, normals)
        if self.surface is not None:
            return _surface_projection(self.surface, points)
        return points, normals


def _quads(grid):
    return np.column_stack([item.ravel() for item in (grid[:-1, :-1], grid[:-1, 1:], grid[1:, 1:], grid[1:, :-1])])


def _shell(bottom, top, rows, cols):
    """Stitch both faces of a structured surface into one closed polygonal shell."""
    grid = np.arange(rows * cols).reshape(rows, cols)
    quads = _quads(grid)
    boundary = np.r_[grid[0, :-1], grid[:-1, -1], grid[-1, :0:-1], grid[:0:-1, 0]]
    following = np.roll(boundary, -1)
    count = len(bottom)
    walls = np.column_stack((boundary, following, following + count, boundary + count))
    faces = np.vstack((quads[:, ::-1], quads + count, walls))
    mesh = pv.PolyData.from_regular_faces(np.vstack((bottom, top)), faces).triangulate()
    return mesh.compute_normals(cell_normals=False, consistent_normals=True, auto_orient_normals=True)


def _sheet_axis(contact_axis, margin, pitch, samples_per_pitch):
    inner = np.linspace(contact_axis[0], contact_axis[-1], (len(contact_axis) - 1) * samples_per_pitch + 1)
    min_steps = 1 if samples_per_pitch == PREVIEW_SAMPLES_PER_PITCH else 2
    steps = (max(min_steps, math.ceil(margin / pitch * samples_per_pitch))
             if pitch >= margin / 6 else 6 * samples_per_pitch)
    border = np.linspace(0., margin, steps + 1)[1:]
    return np.r_[inner[0] - border[::-1], inner, inner[-1] + border]


def _sheet_relief(surface, bottom, normals, quads):
    """Find local lifts where straight chords would cut into curved anatomy."""
    corners = bottom[quads]
    local_normals = normals[quads]
    diameter = np.max(np.linalg.norm(corners[:, 1:] - corners[:, :1], axis=2), axis=1)
    normal_turn = np.max(np.linalg.norm(local_normals - local_normals.mean(axis=1, keepdims=True), axis=2), axis=1)
    curved = diameter * normal_turn > .12
    correction = np.zeros(len(bottom))
    if not curved.any():
        return correction

    corners = corners[curved]
    edge_midpoints = (corners + np.roll(corners, -1, axis=1)) / 2
    # Sample the center, edges and either possible triangulation of a quad.
    probes = np.concatenate((corners.mean(axis=1, keepdims=True), edge_midpoints,
                             (corners.sum(axis=1, keepdims=True) - corners) / 3), axis=1)
    cells, closest = surface.find_closest_cell(probes.reshape(-1, 3), return_closest_point=True)
    outward = surface_cell_normals(surface)[cells]
    signed = np.sum((probes.reshape(-1, 3) - closest) * outward, axis=1).reshape(probes.shape[:2])
    lift = np.clip(.04 - signed.min(axis=1), 0., MAX_SHEET_LIFT_MM - SHEET_CLEARANCE_MM)
    np.maximum.at(correction, quads[curved], lift[:, None])
    return correction


def _silicone_sheet(array, lattice, *, preview=False):
    """Subdivide the contact lattice, round the outline, and extrude the silicone."""
    margin = array.silicone_margin_mm
    samples_per_pitch = PREVIEW_SAMPLES_PER_PITCH if preview else SAMPLES_PER_PITCH
    u = _sheet_axis(lattice.u, margin, array.pitch_mm, samples_per_pitch)
    v = _sheet_axis(lattice.v, margin, array.pitch_mm, samples_per_pitch)
    radius = min(margin * .85, array.pitch_mm * .45)
    # Include several stations along each rounded corner, even on small strips.
    inset = v[-1] - radius
    corners = inset + radius * np.sin(np.linspace(0., np.pi / 2, 3 if preview else 7))
    corners[-1] = v[-1]
    v = np.unique(np.r_[-corners[::-1], v[np.abs(v) < inset], corners])
    uu, vv = np.meshgrid(u, v)
    cut = radius - np.sqrt(np.maximum(0., radius**2 - np.maximum(0., np.abs(vv) - inset)**2))
    uu -= np.sign(uu) * cut * np.clip((np.abs(uu) - lattice.u[-1]) / margin, 0., 1.)
    points, normals = lattice.sample(np.column_stack((uu.ravel(), vv.ravel())))
    bottom = points + SHEET_CLEARANCE_MM * normals
    relief = None
    if lattice.surface is not None and not preview:
        correction = _sheet_relief(lattice.surface, bottom, normals, _quads(np.arange(len(bottom)).reshape(uu.shape)))
        if correction.any():
            bottom += correction[:, None] * normals
            relief = RegularGridInterpolator((v, u), correction.reshape(uu.shape))
    return _shell(bottom, bottom + array.silicone_thickness_mm * normals, len(v), len(u)), relief


def _polyline_mesh(paths):
    lengths = np.array([len(path) for path in paths])
    starts = np.r_[0, np.cumsum(lengths)]
    lines = [np.r_[count, np.arange(start, stop)] for count, start, stop in zip(lengths, starts[:-1], starts[1:])]
    return pv.PolyData(np.vstack(paths), lines=np.concatenate(lines))


def _ring(centerline, normals, tube_radius, *, sides=8):
    direction = _unit_rows(np.roll(centerline, -1, axis=0) - np.roll(centerline, 1, axis=0))
    side = _unit_rows(np.cross(direction, normals))
    up = np.cross(side, direction)
    theta = np.linspace(0., 2 * np.pi, sides, endpoint=False)
    offsets = np.cos(theta)[None, :, None] * side[:, None] + np.sin(theta)[None, :, None] * up[:, None]
    grid = np.arange(len(centerline) * len(theta)).reshape(len(centerline), -1)
    next_point = np.roll(grid, -1, axis=0)
    faces = np.stack((grid, np.roll(grid, -1, axis=1), np.roll(next_point, -1, axis=1), next_point), axis=-1)
    points = (centerline[:, None] + tube_radius * offsets).reshape(-1, 3)
    mesh = pv.PolyData.from_regular_faces(points, faces.reshape(-1, 4)).triangulate()
    return mesh.compute_normals(cell_normals=False, consistent_normals=True, auto_orient_normals=True)


def _tail_and_wires(array, lattice, localized, positions, normals, relief):
    axis, sign = {"left": (0, -1), "right": (0, 1), "top": (1, -1), "bottom": (1, 1)}[array.cable_edge]
    cross = 1 - axis
    limits = np.array([lattice.u[-1], lattice.v[-1]]) + array.silicone_margin_mm
    depth = np.linspace(0., 12., 25)
    neck_width = min(3.8, limits[cross] * .72)
    width = neck_width * (.36 + .64 * np.exp(-depth / 3.))
    uv = np.zeros((len(depth), 7, 2))
    uv[:, :, axis] = sign * (limits[axis] - .35 + depth[:, None])
    uv[:, :, cross] = width[:, None] * np.linspace(-1., 1., uv.shape[1])
    points, outward = lattice.sample(uv.reshape(-1, 2))
    lift = np.repeat(.8 * (depth / depth[-1]) ** 2, uv.shape[1])
    if relief is not None:
        relief_uv = np.clip(uv.reshape(-1, 2), -limits, limits)
        lift += relief(relief_uv[:, ::-1]) * np.repeat(np.exp(-depth / 3.), uv.shape[1])
    bottom = points + (SHEET_CLEARANCE_MM + lift)[:, None] * outward
    tail = _shell(bottom, bottom + array.silicone_thickness_mm * outward, *uv.shape[:2])

    pairs = np.column_stack((lattice.u[localized % array.cols], lattice.v[localized // array.cols]))
    t = np.linspace(0., 1., max(10, (array.cols if axis == 0 else array.rows) * SAMPLES_PER_PITCH))
    routes = np.broadcast_to(pairs[:, None, :], (len(pairs), len(t), 2)).copy()
    joint = limits[axis] - .35
    exit_at = joint + 2.85
    routes[:, :, axis] += (sign * exit_at - pairs[:, axis])[:, None] * t
    start = np.maximum(sign * pairs[:, axis], joint - array.pitch_mm)[:, None]
    taper = np.clip((sign * routes[:, :, axis] - start) / (joint - start), 0., 1.)
    order = np.lexsort((sign * pairs[:, axis], pairs[:, cross]))
    lanes = np.zeros(len(pairs))
    lane_extent = min(.75, neck_width * .50)
    if len(pairs) > 1:
        lanes[order] = np.linspace(-lane_extent, lane_extent, len(pairs))
    routes[:, :, cross] += (lanes - pairs[:, cross])[:, None] * taper ** 2 * (3. - 2. * taper)
    wire_points, wire_normals = lattice.sample(routes.reshape(-1, 2))
    wire_points = wire_points.reshape(routes.shape[:2] + (3,))
    wire_normals = wire_normals.reshape(wire_points.shape)
    wire_points[:, 0], wire_normals[:, 0] = positions[localized], normals[localized]
    wire_depth = np.maximum(0., sign * routes[:, :, axis] - joint)
    wire_lift = .8 * (wire_depth / 12.) ** 2
    if relief is not None:
        wire_lift += relief(np.clip(routes, -limits, limits)[..., ::-1]) * np.exp(-wire_depth / 3.)
    wires = _polyline_mesh(wire_points + (SHEET_CLEARANCE_MM + array.silicone_thickness_mm / 2 + wire_lift)[..., None] * wire_normals)
    return tail, wires


def _gizmo(array, surface, frame, *, preview=False):
    center, normal, row, col = frame
    radius = math.hypot(array.cols - 1, array.rows - 1) * array.pitch_mm / 2 + array.silicone_margin_mm + 2.
    lift = SHEET_CLEARANCE_MM + array.silicone_thickness_mm + MAX_SHEET_LIFT_MM
    theta = np.linspace(0., 2 * np.pi, 36 if preview else 96, endpoint=False)
    directions = np.cos(theta)[:, None] * row + np.sin(theta)[:, None] * col
    points = center + radius * directions
    normals = np.broadcast_to(normal, points.shape)
    if surface is not None:
        points, normals = _surface_projection(surface, points)
    lifted = points + lift * normals
    ring = _ring(lifted, normals, .38, sides=6 if preview else 8)
    arrows = []
    for index, sign in zip(range(0, len(theta), len(theta) // 4), (1., -1., 1., -1.)):
        tangent = lifted[(index + 1) % len(theta)] - lifted[index - 1]
        if np.linalg.norm(tangent) < 1.e-9:
            tangent = -np.sin(theta[index]) * row + np.cos(theta[index]) * col
        arrows.append(pv.Cone(center=lifted[index], direction=sign * unit(tangent),
                              radius=1.15, height=3., resolution=24))
    return {
        "center_mm": tuple(center), "normal_mm": tuple(normal), "row_dir_mm": tuple(row), "col_dir_mm": tuple(col),
        "ring_radius_mm": radius, "move_handle_mm": tuple(center + lift * normal), "rotate_handle_mm": tuple(lifted[0]),
        "ring_mesh": ring, "axes_mesh": pv.merge(arrows, merge_points=False),
        "ring_points_mm": lifted.tolist(),
    }


def _contact_geometry(array, contacts, surface, localized):
    frame = _visual_frame(array, contacts, surface)
    _, normal, row, _ = frame
    positions = np.asarray([contact.xyz_mm or (np.nan,) * 3 for contact in contacts], dtype=float)
    outward = np.broadcast_to(normal, positions.shape).copy()
    if surface is not None:
        _, outward[localized] = _surface_projection(surface, positions[localized])
    for index in localized:
        saved = contacts[index].normal_mm
        if saved is not None and np.linalg.norm(saved) > 1.e-9:
            outward[index] = unit(saved)
    lattice = _ArraySurface(array, positions.copy(), outward.copy(), row, surface)
    return lattice, positions, outward, frame


def build_silicone_sheet(array: ElectrodeArray, contacts, surface=None) -> pv.PolyData:
    """Build the silicone substrate from the array's row-major contacts."""
    localized = np.flatnonzero([contact.xyz_mm is not None for contact in contacts])
    if not len(localized):
        return pv.PolyData()
    lattice, _, _, _ = _contact_geometry(array, contacts, surface, localized)
    return _silicone_sheet(array, lattice)[0]


def make_array_visuals(
    array: ElectrodeArray, contacts, surface=None, *, include_gizmo=False, preview: bool = False,
) -> ElectrodeArrayVisuals:
    """Build array meshes, using a coarser sheet and rings during interactive motion."""
    localized = np.flatnonzero([contact.xyz_mm is not None for contact in contacts])
    if not len(localized):
        gizmo = None
        if include_gizmo and array.center_mm is not None:
            gizmo = _gizmo(array, surface, _visual_frame(array, contacts, surface), preview=preview)
        return ElectrodeArrayVisuals(array.array_id, *(pv.PolyData() for _ in range(4)), {}, gizmo)

    lattice, positions, outward, frame = _contact_geometry(array, contacts, surface, localized)
    contact_frames = {contacts[index].name: (tuple(positions[index]), tuple(outward[index])) for index in localized}
    sheet, relief = _silicone_sheet(array, lattice, preview=preview)
    if preview:
        tail, wires = pv.PolyData(), pv.PolyData()
    else:
        tail, wires = _tail_and_wires(array, lattice, localized, positions, outward, relief)
    marker = pv.PolyData()
    if contacts[0].xyz_mm is not None:
        _, _, row, col = frame
        first_normal = outward[0]
        tangent = row - (row @ first_normal) * first_normal
        tangent = unit(tangent if np.linalg.norm(tangent) > 1.e-9 else np.cross(col, first_normal))
        theta = np.linspace(0., 2 * np.pi, 24 if preview else 48, endpoint=False)
        radius = array_contact_diameter(contacts[0], array) * .72
        marker_points = (positions[0] + (.12 + array.silicone_thickness_mm) * first_normal + radius * (
            np.cos(theta)[:, None] * tangent + np.sin(theta)[:, None] * np.cross(first_normal, tangent)
        ))
        marker = _ring(marker_points, np.broadcast_to(first_normal, marker_points.shape), .22)
    return ElectrodeArrayVisuals(
        array.array_id, sheet, marker, tail, wires, contact_frames,
        _gizmo(array, surface, frame, preview=preview) if include_gizmo else None,
    )
