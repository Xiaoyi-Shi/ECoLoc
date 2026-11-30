"""Reference MRI slices with caching, physical aspect scaling, and orientation markers."""

from io import BytesIO

import nibabel as nib
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_erosion


# Canonical RAS+ slices after .T[::-1]: (label, axis, top, bottom, left, right)
SLICE_PLANES = (
    ("矢状", 0, "S", "I", "P", "A"),
    ("冠状", 1, "S", "I", "L", "R"),
    ("轴向", 2, "A", "P", "L", "R"),
)


def _draw_orientation_labels(draw, width, height, top, bottom, left, right):
    margin = 4
    positions = (
        (top, width // 2 - 3, margin),
        (bottom, width // 2 - 3, max(margin, height - 14)),
        (left, margin, height // 2 - 5),
        (right, max(margin, width - 11), height // 2 - 5),
    )
    for text, x, y in positions:
        for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            draw.text((x + dx, y + dy), text, fill="#081217")
        draw.text((x, y), text, fill="#d4efe8")


def _plane_axes(label):
    for name, axis, *_ in SLICE_PLANES:
        if name == label:
            first, second = (i for i in range(3) if i != axis)
            return axis, first, second
    raise ValueError("未知的切片方向")


class _SliceGeometry:
    def __init__(self, reference, image=None):
        if image is None:
            image = nib.as_closest_canonical(reference)
        original = nib.orientations.io_orientation(reference.affine)
        canonical = nib.orientations.io_orientation(image.affine)
        self.orientation = nib.orientations.ornt_transform(original, canonical)
        self.shape = tuple(image.shape[:3])
        self.affine = image.affine
        self.inv_affine = np.linalg.inv(self.affine)
        self.spacing = np.asarray(nib.affines.voxel_sizes(image.affine), dtype=float)

    def _voxel_index(self, point):
        point = np.asarray(point, dtype=float)
        if point.shape != (3,) or not np.isfinite(point).all():
            raise ValueError("切片坐标须为有限的三维 RAS 点")
        index = np.rint(nib.affines.apply_affine(self.inv_affine, point))
        if np.any(index < 0) or np.any(index >= self.shape):
            return None
        return index.astype(int)

    def _slice_position(self, label, anchor_ras):
        _, first, second = _plane_axes(label)
        index = self._voxel_index(anchor_ras)
        if index is None:
            raise ValueError("当前切片坐标超出影像范围")
        return index, first, second

    def _slice_indices(self, label, anchor_ras, points_uv):
        index, first, second = self._slice_position(label, anchor_ras)
        try:
            uv = np.asarray(points_uv, dtype=float)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("切片图像坐标须在 0 到 1 之间") from exc
        if (uv.ndim != 2 or uv.shape[1] != 2 or not len(uv)
                or not np.isfinite(uv).all() or np.any((uv < 0) | (uv > 1))):
            raise ValueError("切片图像坐标须在 0 到 1 之间")
        width, height = self.shape[first], self.shape[second]
        pixels = np.minimum((uv * [width, height]).astype(int), [width - 1, height - 1])
        indices = np.tile(index, (len(uv), 1))
        indices[:, first] = pixels[:, 0]
        indices[:, second] = height - 1 - pixels[:, 1]
        return 3 - first - second, indices


class SliceRenderer(_SliceGeometry):
    """Cache canonical MRI data and static masks for fast three-plane inspection."""

    def __init__(self, reference, static_masks=(), *, window=None):
        image = nib.as_closest_canonical(reference)
        super().__init__(reference, image)
        data = np.asarray(image.dataobj, dtype=np.float32)
        valid = np.isfinite(data)
        self.window_range = (float(np.min(data, where=valid, initial=np.inf)),
                             float(np.max(data, where=valid, initial=-np.inf))) if valid.any() else None
        if window is None:
            positive = data[valid & (data > 0)]
            if positive.size:
                low, high = map(float, np.percentile(positive, (1, 99)))
                window = low, max(low + 1e-6, high)
        else:
            try:
                low, high = map(float, window)
            except (ValueError, TypeError, OverflowError) as exc:
                raise ValueError("影像窗口需要两个递增的有限数值") from exc
            if not np.isfinite([low, high]).all() or low >= high:
                raise ValueError("影像窗口需要两个递增的有限数值")
            window = low, high
        self.window = window
        self.intensity = None
        if window is not None and self.window_range is not None:
            low, high = window
            with np.errstate(over="ignore", invalid="ignore"):
                normalized = np.clip((data.astype(np.float64) - low) / (high - low), 0, 1) * 255
            self.intensity = np.where(valid, np.nan_to_num(normalized), 0).astype(np.uint8)
        self.static_masks = tuple(
            (label, nib.orientations.apply_orientation(mask, self.orientation), color)
            for label, mask, color in static_masks
        )
        self._dynamic_cache = {}

    def _reorient_dynamic(self, dynamic_masks):
        result = []
        active = {}
        for label, mask, color in dynamic_masks:
            key = id(mask)
            cached = self._dynamic_cache.get(key)
            if cached is None or cached[0] is not mask:
                oriented = nib.orientations.apply_orientation(mask, self.orientation)
            else:
                oriented = cached[1]
            active[key] = (mask, oriented)
            result.append((label, oriented, color))
        self._dynamic_cache = active
        return result

    def plane_extent_mm(self, label: str) -> tuple[float, float]:
        _, first, second = _plane_axes(label)
        return float(self.shape[first] * self.spacing[first]), float(self.shape[second] * self.spacing[second])

    def point_from_slice(self, label, anchor_ras, u, v):
        """Map a position in the displayed image to the voxel centre on its current plane."""
        _, indices = self._slice_indices(label, anchor_ras, [(u, v)])
        return tuple(map(float, nib.affines.apply_affine(self.affine, indices[0])))

    def step_on_slice(self, label, anchor_ras, step_u, step_v):
        """Move by whole voxels in display directions, clamped to the current plane."""
        index, first, second = self._slice_position(label, anchor_ras)
        try:
            u, v = float(step_u), float(step_v)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("切片步进须为整数") from exc
        if not u.is_integer() or not v.is_integer():
            raise ValueError("切片步进须为整数")
        index[first] = min(max(int(index[first]) + int(u), 0), self.shape[first] - 1)
        index[second] = min(max(int(index[second]) - int(v), 0), self.shape[second] - 1)
        return tuple(map(float, nib.affines.apply_affine(self.affine, index)))

    def render(self, point, dynamic_masks=()):
        """Render three PNGs with the crosshair baked in for image-only callers."""
        return [
            (label, png) for label, png, _, _ in
            self._render_planes(point, dynamic_masks, draw_crosshair=True)
        ]

    def render_view(self, point, dynamic_masks=(), *, previous_point=None, filled_labels=()):
        """Return (label, PNG or None, cursor u, cursor v) for each displayed plane.

        Pass previous_point only when the viewer already holds the planes from
        this renderer with the same masks and fill settings. Planes at the same index omit the PNG.
        """
        return self._render_planes(
            point, dynamic_masks, draw_crosshair=False, previous_point=previous_point, filled_labels=filled_labels,
        )

    def _render_planes(self, point, dynamic_masks, *, draw_crosshair, previous_point=None, filled_labels=()):
        if self.intensity is None:
            return []
        index = self._voxel_index(point)
        if index is None:
            return []
        previous = self._voxel_index(previous_point) if previous_point is not None else None
        aligned = (*self.static_masks, *self._reorient_dynamic(dynamic_masks))
        filled_labels = frozenset(filled_labels)
        slices = []
        for label, axis, top_tag, bottom_tag, left_tag, right_tag in SLICE_PLANES:
            first_axis, second_axis = (i for i in range(3) if i != axis)
            orig_w, orig_h = self.shape[first_axis], self.shape[second_axis]
            u = (index[first_axis] + .5) / orig_w
            v = 1.0 - (index[second_axis] + .5) / orig_h
            if previous is not None and previous[axis] == index[axis]:
                slices.append((label, None, float(u), float(v)))
                continue

            selection = tuple(index[i] if i == axis else slice(None) for i in range(3))
            layer = self.intensity[selection].T[::-1]
            rgb = np.repeat(layer[..., None], 3, axis=-1)
            regions = [(name, mask[selection].T[::-1], color) for name, mask, color in aligned]
            for name, region, color in regions:
                if name in filled_labels:
                    rgb[region] = np.rint(.72 * rgb[region] + .28 * np.asarray(color)).astype(np.uint8)
            for _, region, color in regions:
                rgb[region & ~binary_erosion(region)] = color
            frame = Image.fromarray(np.ascontiguousarray(rgb))
            s_first, s_second = self.spacing[first_axis], self.spacing[second_axis]
            min_s = max(1e-6, min(s_first, s_second))
            scale_x, scale_y = s_first / min_s, s_second / min_s
            target_w = max(1, int(round(orig_w * scale_x)))
            target_h = max(1, int(round(orig_h * scale_y)))
            max_side = max(target_w, target_h)
            if max_side > 512:
                shrink = 512 / max_side
                target_w = max(1, int(round(target_w * shrink)))
                target_h = max(1, int(round(target_h * shrink)))
            if (target_w, target_h) != (orig_w, orig_h):
                frame = frame.resize((target_w, target_h), Image.Resampling.BILINEAR)
            draw = ImageDraw.Draw(frame)
            if draw_crosshair:
                x = int((index[first_axis] + .5) * frame.width / orig_w)
                y = int((orig_h - 1 - index[second_axis] + .5) * frame.height / orig_h)
                draw.line((x - 8, y, x + 8, y), fill="#7af5cb", width=1)
                draw.line((x, y - 8, x, y + 8), fill="#7af5cb", width=1)
            if frame.width >= 48 and frame.height >= 48:
                _draw_orientation_labels(draw, frame.width, frame.height, top_tag, bottom_tag, left_tag, right_tag)
            with BytesIO() as stream:
                frame.save(stream, format="PNG")
                slices.append((label, stream.getvalue(), float(u), float(v)))
        return slices


def reference_slices(reference, point, masks):
    return SliceRenderer(reference, masks).render(point)
