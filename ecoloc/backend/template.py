"""Fit a manually oriented grid or strip to one explicitly selected surface."""

from dataclasses import asdict
import math

import numpy as np
from scipy.spatial.transform import Rotation

from .placement import Contact, Placement, finite_number, normalize_angle
from .registration import unit


# Geometric limits for placement previews, independent of electrode material.
MAX_RELATIVE_LENGTH_ERROR = .15
MAX_BEND_DEGREES = 30.
BEND_WEIGHT = .15
SURFACE_STEPS_PER_PITCH = 8
# A coarser walk keeps interactive projections within the drag budget.
PREVIEW_STEPS_PER_PITCH = 2


def _vector(values):
    vector = np.asarray(values, dtype=float)
    if vector.shape != (3,) or not np.isfinite(vector).all():
        raise ValueError("阵列坐标和方向须为三维有限数值")
    return vector


def surface_cell_normals(surface):
    """Reuse generated normals during a drag without modifying the surface data."""
    active = surface.cell_data.active_normals
    if active is not None:
        return np.asarray(active)
    revision = surface.GetMTime()
    cached = getattr(surface, "_ecoloc_cell_normals", None)
    if cached is None or cached[0] != revision:
        cached = revision, np.asarray(surface.cell_normals)
        surface._ecoloc_cell_normals = cached
    return cached[1]


def _tangent(normal, hint_row, hint_col):
    candidates = (
        hint_row, np.cross(_vector(hint_col), normal) if hint_col is not None else None,
        (1., 0., 0.), (0., 1., 0.),
    )
    for candidate in candidates:
        if candidate is not None:
            direction = _vector(candidate)
            projected = direction - (direction @ normal) * normal
            if np.linalg.norm(projected) > 1.e-6:
                return unit(projected)
    raise ValueError("无法确定阵列切向量")


def tangent_frame(surface, point_mm, *, hint_row=None, hint_col=None, view_up=None, view_right=None, angle_deg=0.):
    """Snap a center and build a right-handed frame with row_dir pointing along a row."""
    cell, center = surface.find_closest_cell(_vector(point_mm), return_closest_point=True)
    normal = unit(surface_cell_normals(surface)[cell])
    if hint_row is None and hint_col is None:
        hint_row = view_right
        hint_col = -_vector(view_up) if view_up is not None else None
    row = _tangent(normal, hint_row, hint_col)
    angle = normalize_angle(angle_deg)
    if angle:
        row = Rotation.from_rotvec(normal * np.deg2rad(angle)).apply(row)
    return center, normal, row, np.cross(normal, row)


def _walk_surface(surface, normals, origin, direction, count, pitch, field, *, steps=SURFACE_STEPS_PER_PITCH):
    """Step across nearby faces and carry the tangent along their normals."""
    point, normal = origin
    step = pitch / steps
    max_projection_sq = (.75 * step) ** 2
    yield point, normal, direction
    for _ in range(count - 1):
        for _ in range(steps):
            target = point + step * direction
            cell, projected = surface.find_closest_cell(target, return_closest_point=True)
            next_normal = normals[cell].astype(float)
            cosine = float(normal @ next_normal)
            displacement = projected - target
            if (cosine < .5 or displacement @ displacement > max_projection_sq
                    or (projected - point) @ direction < .5 * step
                    or (field is not None and not field.contains(projected))):
                return
            # Minimal rotation that takes the old normal onto the next normal.
            direction = unit(direction - (direction @ next_normal) * (normal + next_normal) / (1 + cosine))
            point, normal = projected, next_normal
        yield point, normal, direction


def _walk_center_axis(surface, normals, origin, direction, count, pitch, field, *, fast_preview=False):
    """Yield index and frame for the contacts reached in either direction from center."""
    middle = count // 2
    half_pitch = count % 2 == 0
    intervals_per_pitch = 2 if half_pitch else 1
    steps = PREVIEW_STEPS_PER_PITCH // intervals_per_pitch if fast_preview else SURFACE_STEPS_PER_PITCH
    if not half_pitch:
        yield middle, (*origin, direction)
    for sign in (1, -1):
        path = _walk_surface(surface, normals, origin, sign * direction,
                             middle * intervals_per_pitch + 1, pitch / intervals_per_pitch, field,
                             steps=steps)
        next(path)
        if half_pitch:
            frames = zip(range(middle), (frame for step, frame in enumerate(path) if step % 2 == 0))
        else:
            frames = enumerate(path)
        for offset, (point, normal, tangent) in frames:
            index = middle + offset if sign == 1 and half_pitch else middle + sign * (offset + 1)
            yield index, (point, normal, sign * tangent)


class ArrayTemplate:
    def __init__(self, rows, columns, pitch_mm, prefix="G"):
        self.rows, self.columns = int(rows), int(columns)
        self.pitch_mm = float(pitch_mm)
        self.prefix = str(prefix).strip()
        if not self.prefix or len(self.prefix) > 12 or any(ch.isspace() for ch in self.prefix):
            raise ValueError("触点前缀须为 1–12 个非空白字符")
        if self.rows < 1 or self.columns < 1 or self.rows * self.columns > 128:
            raise ValueError("阵列须包含 1–128 个触点")
        if not math.isfinite(self.pitch_mm) or not 0 < self.pitch_mm <= 30:
            raise ValueError("阵列间距须在 0 到 30 mm 之间")

    @property
    def anchors_needed(self):
        return 2 if self.rows == 1 else 3

    def directions(self, anchors):
        if anchors is None or len(anchors) < self.anchors_needed:
            raise ValueError("缺少阵列首触点或编号方向")
        first, last_col = np.asarray(anchors[:2], dtype=float)
        across = last_col - first
        if np.linalg.norm(across) < 1:
            raise ValueError("首触点与首行末端过近")
        across /= np.linalg.norm(across)
        if self.rows > 1:
            first_column_end = np.asarray(anchors[2], dtype=float)
            down = first_column_end - first
            down -= np.dot(down, across) * across
            if np.linalg.norm(down) < 1:
                raise ValueError("首列方向无法与首行区分")
            down /= np.linalg.norm(down)
        else:
            down = np.zeros(3)
        return first, across, down

    def move(self, anchors, surface, *, point=None, along=0., across_rows=0., degrees=0.):
        """Move the first contact and carry the array orientation along the surface."""
        first, across, down = self.directions(anchors)
        normals = surface.cell_normals
        old_cell = surface.find_closest_cell(first)
        old_normal = unit(normals[old_cell])
        along_row = unit(across - np.dot(across, old_normal) * old_normal)
        along_column = np.cross(old_normal, along_row)
        if np.dot(down, along_column) < 0:
            along_column *= -1
        requested = first + along * along_row + across_rows * along_column if point is None else point
        new_cell, destination = surface.find_closest_cell(requested, return_closest_point=True)
        if point is None and np.linalg.norm(destination - requested) > max(1., abs(along) + abs(across_rows)):
            raise ValueError("目标位置超出当前贴合面的局部范围")
        new_normal = unit(normals[new_cell])
        transport = Rotation.align_vectors(new_normal, old_normal)[0]
        turn = Rotation.from_rotvec(new_normal * np.deg2rad(degrees))
        row_direction, column_direction = (turn * transport).apply([along_row, along_column])
        result = [destination, destination + (self.columns - 1) * self.pitch_mm * row_direction]
        if self.rows > 1:
            result.append(destination + (self.rows - 1) * self.pitch_mm * column_direction)
        return result

    def fit(self, anchors, surface, surface_id, photo_ids, *, field=None):
        first, across, down = self.directions(anchors)
        points = np.asarray([
            first + self.pitch_mm * (column * across + row * down)
            for row in range(self.rows) for column in range(self.columns)
        ])
        cells, snapped = surface.find_closest_cell(points, return_closest_point=True)
        available = np.linalg.norm(snapped - points, axis=1) <= self.pitch_mm * 1.5
        if field is not None:
            available &= [field.contains(point) for point in snapped]
        snapped, available = self.fit_grid(points, snapped, available, surface, field)
        if available[0] and not available.all():
            # Try both traversal orders because curvature can vary by direction.
            normals = surface.cell_normals
            origin = (snapped[0], normals[cells[0]].astype(float))
            grid = np.arange(len(points)).reshape(self.rows, self.columns)
            layouts = [(grid, across, down)]
            if self.rows > 1:
                layouts.append((grid.T, down, across))
            for indices, along, across_rows in layouts:
                seed, reached = self._surface_seed(surface, normals, origin, indices, along, across_rows, field)
                if np.count_nonzero(reached) <= np.count_nonzero(available):
                    continue
                fitted, valid = self.fit_grid(points, seed, reached, surface, field, surface_seed=True)
                if np.count_nonzero(valid) > np.count_nonzero(available):
                    snapped, available = fitted, valid
                    if available.all():
                        break
        shift = np.linalg.norm(snapped - points, axis=1)
        contacts = tuple(
            Contact(
                f"{self.prefix}{index + 1:02}", None, tuple(point.tolist()) if good else None,
                "unavailable", "template" if good else "unavailable",
                surface_id=surface_id if good else None,
            ) for index, (point, good) in enumerate(zip(snapped, available))
        )
        longest = float(np.max(shift[available], initial=0.))
        return Placement(
            contacts, stage="阵列模板 · 待复核", array_shape=(self.rows, self.columns),
            pitch_mm=self.pitch_mm, photo_ids=photo_ids,
            array_anchors_mm=tuple(tuple(map(float, point)) for point in anchors),
            operative_field=asdict(field) if field is not None else None,
        ), longest, spacing_deviation(contacts, self.columns, self.pitch_mm)

    def _surface_seed(self, surface, normals, origin, indices, along, across_rows, field):
        _, normal = origin
        seed = np.zeros((indices.size, 3))
        reached = np.zeros(indices.size, dtype=bool)
        tangent = along - (along @ normal) * normal
        if np.linalg.norm(tangent) < .1:
            return seed, reached
        tangent = unit(tangent)
        cross = np.cross(normal, tangent)
        if cross @ across_rows < 0:
            cross *= -1
        # Rebuild the along direction from the transported cross direction on each row.
        handedness = float(np.cross(cross, normal) @ tangent)
        starts = _walk_surface(surface, normals, origin, cross, len(indices), self.pitch_mm, field)
        for row, (row_point, row_normal, row_cross) in zip(indices, starts):
            row_tangent = unit(np.cross(row_cross, row_normal) * handedness)
            path = _walk_surface(surface, normals, (row_point, row_normal), row_tangent, len(row), self.pitch_mm, field)
            for index, (position, _, _) in zip(row, path):
                seed[index] = position
                reached[index] = True
        return seed, reached

    def fit_from_center(self, center_mm, surface, surface_id, *, row_dir=None, col_dir=None,
                        view_up=None, view_right=None, angle_deg=0., field=None, fast_preview=False):
        """Fit a row-major grid around a surface center and return its transported frame."""
        if field is not None and field.surface_id != surface_id:
            raise ValueError("术野须与阵列使用同一贴合面")
        center, normal, row, col = tangent_frame(
            surface, center_mm, hint_row=row_dir, hint_col=col_dir,
            view_up=view_up, view_right=view_right, angle_deg=angle_deg,
        )
        if field is not None and not field.contains(center):
            raise ValueError("阵列中心超出术野")
        offsets_col = (np.arange(self.columns) - (self.columns - 1) / 2) * self.pitch_mm
        offsets_row = (np.arange(self.rows) - (self.rows - 1) / 2) * self.pitch_mm
        points = (center + offsets_col[None, :, None] * row + offsets_row[:, None, None] * col).reshape(-1, 3)
        surface_normals = surface_cell_normals(surface)

        def projected_seed():
            _, snapped = surface.find_closest_cell(points, return_closest_point=True)
            available = np.linalg.norm(snapped - points, axis=1) <= self.pitch_mm * 1.5
            if field is not None:
                available &= [field.contains(point) for point in snapped]
            return snapped, available

        seed = np.zeros_like(points)
        reached = np.zeros(len(points), dtype=bool)
        for r, (start, start_normal, down) in _walk_center_axis(
            surface, surface_normals, (center, normal), col, self.rows, self.pitch_mm, field, fast_preview=fast_preview,
        ):
            for c, (point, _, _) in _walk_center_axis(
                surface, surface_normals, (start, start_normal), np.cross(down, start_normal),
                self.columns, self.pitch_mm, field, fast_preview=fast_preview,
            ):
                index = r * self.columns + c
                seed[index], reached[index] = point, True
        if fast_preview and not reached.all():
            projection, local = projected_seed()
            if local.sum() > reached.sum():
                seed, reached = projection, local
        snapped, available = self.fit_grid(
            points, seed, reached, surface, field, surface_seed=True,
            iterations=6 if fast_preview else 40, pin_first=False,
        )
        if not fast_preview and not available.all():
            projection, local = projected_seed()
            projection, local = self.fit_grid(points, projection, local, surface, field, pin_first=False)
            if local.sum() > available.sum():
                snapped, available = projection, local

        normals = [None] * len(points)
        if available.any():
            cells = surface.find_closest_cell(snapped[available])
            for index, cell in zip(np.flatnonzero(available), cells):
                normals[index] = tuple(unit(surface_normals[cell]))
        contacts = tuple(
            Contact(
                f"{self.prefix}{index + 1:02}", None, tuple(point) if good else None,
                "unavailable", "template" if good else "unavailable",
                surface_id=surface_id if good else None, normal_mm=normals[index],
            )
            for index, (point, good) in enumerate(zip(snapped, available))
        )
        frame_info = {
            "center_mm": tuple(center), "normal_mm": tuple(normal), "row_dir_mm": tuple(row),
            "col_dir_mm": tuple(col), "angle_deg": normalize_angle(angle_deg),
        }
        shift = float(np.max(np.linalg.norm(snapped[available] - points[available], axis=1), initial=0.))
        return contacts, tuple(normals), frame_info, shift, spacing_deviation(contacts, self.columns, self.pitch_mm)

    def move_from_center(self, prev_center, prev_row_dir, prev_col_dir, surface, surface_id, *,
                         center_mm=None, along_mm=0., across_mm=0., delta_deg=0., field=None, fast_preview=False):
        """Carry orientation by the minimal rotation between the old and new surface normals."""
        center, normal, row, col = tangent_frame(surface, prev_center, hint_row=prev_row_dir, hint_col=prev_col_dir)
        along = finite_number(along_mm, "纵向位移")
        across = finite_number(across_mm, "横向位移")
        requested = center + along * row + across * col if center_mm is None else center_mm
        destination, next_normal, _, _ = tangent_frame(surface, requested)
        transport = Rotation.align_vectors(next_normal, normal)[0]
        return self.fit_from_center(
            destination, surface, surface_id, row_dir=transport.apply(row), col_dir=transport.apply(col),
            angle_deg=delta_deg, field=field, fast_preview=fast_preview,
        )

    def fit_grid(self, points, snapped, available, surface, field, *, surface_seed=False,
                 iterations=40, pin_first=True):
        """Fit edge lengths and bending jointly, with accepted contacts on the mesh."""
        grid = np.arange(len(points)).reshape(self.rows, self.columns)
        top_left, top_right, bottom_left, bottom_right = (
            part.ravel() for part in (grid[:-1, :-1], grid[:-1, 1:], grid[1:, :-1], grid[1:, 1:])
        )
        edges = np.column_stack((
            np.r_[grid[:, :-1].ravel(), grid[:-1].ravel(), top_left, top_right],
            np.r_[grid[:, 1:].ravel(), grid[1:].ravel(), bottom_right, bottom_left],
        ))
        # Compare consecutive directions along the grid and opposite sides of each cell.
        turns = np.vstack((
            np.column_stack([part.ravel() for part in (grid[:, :-2], grid[:, 1:-1], grid[:, 1:-1], grid[:, 2:])]),
            np.column_stack([part.ravel() for part in (grid[:-2], grid[1:-1], grid[1:-1], grid[2:])]),
            np.column_stack((top_left, top_right, bottom_left, bottom_right)),
            np.column_stack((top_left, bottom_left, top_right, bottom_right)),
        ))
        edges = edges[available[edges].all(axis=1)]
        turns = turns[available[turns].all(axis=1)]
        if not len(edges):
            return snapped, available

        left, right = edges.T
        start, end, next_start, next_end = turns.T
        rest_vectors = points[right] - points[left]
        rest_lengths = np.linalg.norm(rest_vectors, axis=1)
        rest_directions = np.divide(rest_vectors, rest_lengths[:, None], out=np.zeros_like(rest_vectors),
                                    where=rest_lengths[:, None] > 0)
        weights = (np.bincount(edges.ravel(), minlength=len(points))
                   + 2. * BEND_WEIGHT * np.bincount(turns.ravel(), minlength=len(points)))
        active = np.flatnonzero(available)
        if pin_first:
            active = active[active != 0]
        min_cosine = math.cos(math.radians(MAX_BEND_DEGREES))
        search_origin = snapped if surface_seed else points
        search_radius = self.pitch_mm * (.5 if surface_seed else 1.5)
        current = snapped.copy()
        best_score = (math.inf, math.inf)
        for step in range(iterations):
            vectors = current[right] - current[left]
            lengths = np.linalg.norm(vectors, axis=1)
            errors = lengths - rest_lengths
            first = current[end] - current[start]
            second = current[next_end] - current[next_start]
            bend = second - first
            cosine = np.einsum("ij,ij->i", first, second) / np.maximum(
                np.linalg.norm(first, axis=1) * np.linalg.norm(second, axis=1), 1.e-12,
            )
            invalid = np.vstack((
                np.tile(edges[np.abs(errors) > MAX_RELATIVE_LENGTH_ERROR * rest_lengths], (1, 2)),
                turns[cosine < min_cosine],
            ))
            score = (len(invalid), float(errors @ errors + BEND_WEIGHT * np.sum(bend ** 2)))
            if score < best_score:
                best, best_invalid, best_score = current, invalid, score
            if score[1] < 1.e-6 or step == iterations - 1:
                break

            # Use the original direction when a projection collapses an edge.
            directions = rest_directions.copy()
            np.divide(vectors, lengths[:, None], out=directions, where=lengths[:, None] > 1.e-12)
            forces = directions * errors[:, None]
            adjustment = np.zeros_like(current)
            np.add.at(adjustment, left, forces)
            np.add.at(adjustment, right, -forces)
            bend *= BEND_WEIGHT
            np.add.at(adjustment, start, -bend)
            np.add.at(adjustment, end, bend)
            np.add.at(adjustment, next_start, bend)
            np.add.at(adjustment, next_end, -bend)
            proposal = current[active] + .7 * adjustment[active] / np.maximum(1., weights[active, None])
            _, projected = surface.find_closest_cell(proposal, return_closest_point=True)
            inside = np.linalg.norm(projected - search_origin[active], axis=1) <= search_radius
            if field is not None:
                inside &= [field.contains(point) for point in projected]
            updated = current.copy()
            updated[active[inside]] = projected[inside]
            if np.max(np.abs(updated - current)) < 1.e-5:
                break
            current = updated

        # Leave incompatible contacts unset, preferring earlier contacts on ties.
        remaining = available.copy()
        while len(best_invalid):
            counts = np.bincount(best_invalid.ravel(), minlength=len(points))
            if pin_first:
                counts[0] = 0
            drop = np.flatnonzero(counts == counts.max())[-1]
            remaining[drop] = False
            best_invalid = best_invalid[remaining[best_invalid].all(axis=1)]
        return best, remaining


def spacing_deviation(contacts, columns, pitch_mm):
    deviations = []
    for index, contact in enumerate(contacts):
        if contact.xyz_mm is None:
            continue
        neighbours = []
        if index % columns:
            neighbours.append(contacts[index - 1])
        if index >= columns:
            neighbours.append(contacts[index - columns])
        deviations.extend(abs(math.dist(contact.xyz_mm, item.xyz_mm) - pitch_mm)
                          for item in neighbours if item.xyz_mm is not None)
    return max(deviations, default=0.)
