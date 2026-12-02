"""3D VTK/PyVista scene management for the ECoLoc workbench."""

import numpy as np
import pyvista as pv
from vtkmodules.vtkCommonDataModel import vtkPiecewiseFunction
from vtkmodules.vtkCommonMath import vtkMatrix4x4
from vtkmodules.vtkRenderingCore import vtkColorTransferFunction, vtkVolume, vtkVolumeProperty
from vtkmodules.vtkRenderingVolumeOpenGL2 import vtkSmartVolumeMapper

from ecoloc.backend.placement import CONTACT_DIAMETER_MM
from ecoloc.backend.synthetic import surface_height, vessel_curves


PLACEMENT_SURFACE_COLOR = "#38bdf8"
PLACEMENT_SURFACE_OPACITY = .18
TUMOR_COLOR = "#ef4444"
TUMOR_OPACITY = .88
VENTRICLE_COLOR = "#60a5fa"
VENTRICLE_OPACITY = .65
T1_SURFACE_COLOR = "#e5dfd5"
T1_SURFACE_OPACITY = .95
VASCULAR_SURFACE_COLOR = "#ec4899"
VASCULAR_SURFACE_OPACITY = .92
VASCULAR_VOLUME_MODES = ("composite", "mip")


def _hex_to_rgb(color):
    text = str(color or "").strip().lstrip("#")
    if len(text) != 6:
        return (0.925, 0.282, 0.600)
    try:
        return tuple(int(text[i:i + 2], 16) / 255.0 for i in (0, 2, 4))
    except ValueError:
        return (0.925, 0.282, 0.600)


def _apply_volume_color_tf(ctf, color):
    r, g, b = _hex_to_rgb(color)
    ctf.RemoveAllPoints()
    # Low-intensity fine cortical vessels use a rich dark shade for high contrast against pale pial cortex;
    # high-intensity trunks transition smoothly into luminous highlights.
    ctf.AddRGBPoint(0.0, r * 0.35, g * 0.28, b * 0.35)
    ctf.AddRGBPoint(45.0, r * 0.64, g * 0.54, b * 0.64)
    ctf.AddRGBPoint(135.0, r, g, b)
    ctf.AddRGBPoint(215.0, min(1.0, r * 0.72 + 0.28), min(1.0, g * 0.72 + 0.28), min(1.0, b * 0.72 + 0.28))
    ctf.AddRGBPoint(255.0, min(1.0, r * 0.48 + 0.52), min(1.0, g * 0.48 + 0.52), min(1.0, b * 0.48 + 0.52))


def _apply_volume_opacity_tf(pwf, opacity, blend_mode="composite"):
    alpha = max(0.0, min(1.0, float(opacity)))
    pwf.RemoveAllPoints()
    pwf.AddPoint(0.0, 0.0)
    if blend_mode == "mip":
        pwf.AddPoint(1.0, alpha * 0.04)
        pwf.AddPoint(40.0, alpha * 0.22)
        pwf.AddPoint(120.0, alpha * 0.60)
        pwf.AddPoint(210.0, alpha * 0.90)
        pwf.AddPoint(255.0, alpha * 1.00)
    else:
        pwf.AddPoint(1.0, 0.0)
        pwf.AddPoint(28.0, alpha * 0.08)
        pwf.AddPoint(70.0, alpha * 0.24)
        pwf.AddPoint(130.0, alpha * 0.52)
        pwf.AddPoint(200.0, alpha * 0.82)
        pwf.AddPoint(255.0, alpha * 0.96)


def _apply_volume_blend_mode(mapper, prop, blend_mode):
    if blend_mode == "mip":
        mapper.SetBlendModeToMaximumIntensity()
        prop.ShadeOff()
        prop.SetAmbient(0.85)
        prop.SetDiffuse(0.25)
        prop.SetSpecular(0.0)
    else:
        mapper.SetBlendModeToComposite()
        prop.ShadeOn()
        prop.SetAmbient(0.32)
        prop.SetDiffuse(0.70)
        prop.SetSpecular(0.24)
        prop.SetSpecularPower(18.0)

CAMERA_PRESETS = (
    {
        "id": "left",
        "code": "L",
        "label": "左 L",
        "name": "左视",
        "offset": (-1., 0., 0.),
        "up": (0., 0., 1.),
        "axes": "S ↑  P →",
        "title": "左视 (Left, −X) · 上 S ↑  后 P →（保留焦点与缩放）",
    },
    {
        "id": "right",
        "code": "R",
        "label": "右 R",
        "name": "右视",
        "offset": (1., 0., 0.),
        "up": (0., 0., 1.),
        "axes": "S ↑  A →",
        "title": "右视 (Right, +X) · 上 S ↑  前 A →（保留焦点与缩放）",
    },
    {
        "id": "anterior",
        "code": "A",
        "label": "前 A",
        "name": "前视",
        "offset": (0., 1., 0.),
        "up": (0., 0., 1.),
        "axes": "S ↑  L →",
        "title": "前视 (Anterior, +Y) · 上 S ↑  左 L →（保留焦点与缩放）",
    },
    {
        "id": "posterior",
        "code": "P",
        "label": "后 P",
        "name": "后视",
        "offset": (0., -1., 0.),
        "up": (0., 0., 1.),
        "axes": "S ↑  R →",
        "title": "后视 (Posterior, −Y) · 上 S ↑  右 R →（保留焦点与缩放）",
    },
    {
        "id": "superior",
        "code": "S",
        "label": "上 S",
        "name": "上视",
        "offset": (0., 0., 1.),
        "up": (0., 1., 0.),
        "axes": "A ↑  R →",
        "title": "上视/顶视 (Superior, +Z) · 前 A ↑  右 R →（保留焦点与缩放）",
    },
    {
        "id": "inferior",
        "code": "I",
        "label": "下 I",
        "name": "下视",
        "offset": (0., 0., -1.),
        "up": (0., 1., 0.),
        "axes": "A ↑  L →",
        "title": "下视/底视 (Inferior, −Z) · 前 A ↑  左 L →（保留焦点与缩放）",
    },
)
CAMERA_PRESET_LOOKUP = {
    key: preset
    for preset in CAMERA_PRESETS
    for key in (preset["id"], preset["code"].lower())
}


def _finite_vec3(value):
    try:
        arr = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        return None
    if arr.shape != (3,) or not np.isfinite(arr).all():
        return None
    return arr


def _positive_scalar(value):
    if isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if np.isfinite(num) and num > 0 else None


def _align_z_matrix(center, normal, *, scale=1.0):
    """Build a 4x4 vtkMatrix4x4 that rotates local +Z to unit normal and translates to center."""
    n = np.asarray(normal, dtype=float)
    norm = float(np.linalg.norm(n))
    if not np.isfinite(norm) or norm < 1e-8:
        n = np.array([0.0, 0.0, 1.0])
    else:
        n = n / norm
    ref = np.array([0.0, 0.0, 1.0]) if abs(n[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    x_axis = np.cross(ref, n)
    x_norm = float(np.linalg.norm(x_axis))
    x_axis = x_axis / x_norm if x_norm > 1e-8 else np.array([1.0, 0.0, 0.0])
    y_axis = np.cross(n, x_axis)
    s = float(scale)
    mat = vtkMatrix4x4()
    mat.Identity()
    for row in range(3):
        mat.SetElement(row, 0, float(x_axis[row]) * s)
        mat.SetElement(row, 1, float(y_axis[row]) * s)
        mat.SetElement(row, 2, float(n[row]) * s)
        mat.SetElement(row, 3, float(center[row]))
    return mat


def layer_style(layer, synthetic=False):
    if layer.placement_surface:
        return PLACEMENT_SURFACE_COLOR, (layer.opacity if synthetic else PLACEMENT_SURFACE_OPACITY)
    if layer.layer_id in ("tumor", "tumor_surface"):
        return TUMOR_COLOR, TUMOR_OPACITY
    if layer.layer_id in ("ventricles", "ventricles_surface"):
        return VENTRICLE_COLOR, VENTRICLE_OPACITY
    return layer.color, layer.opacity


class Scene:
    def __init__(self, case, placement):
        self.plotter = pv.Plotter(off_screen=True, window_size=(860, 650), lighting="light kit")
        self.plotter.set_background("#0c161c")
        self.layers = {}
        self.layer_meshes = {}
        self.parcellated_layers = set()
        self.volume_layers = {}
        self.imported_placement_surfaces = tuple(layer.layer_id for layer in case.layers if layer.placement_surface)
        for layer in case.layers:
            mesh = layer.mesh
            if layer.layer_id == "tumor" and mesh.n_cells > 0:
                try:
                    mesh = mesh.smooth_taubin(n_iter=20, pass_band=.1)
                except Exception:
                    pass
            if mesh.n_cells > 68000:
                mesh = mesh.decimate(1 - 68000 / mesh.n_cells)
            else:
                mesh = mesh.copy(deep=True)
            color, opacity = layer_style(layer, synthetic=case.synthetic)
            ambient = .16 if not layer.placement_surface else .22
            specular = .22 if not layer.placement_surface else .12
            actor = self.plotter.add_mesh(
                mesh, name=layer.layer_id, color=color, opacity=opacity,
                pickable=layer.pickable, smooth_shading=True,
                ambient=ambient, diffuse=.82, specular=specular, specular_power=24, render=False,
            )
            actor.SetVisibility(layer.visible)
            self.layers[layer.layer_id] = actor
            self.layer_meshes[layer.layer_id] = mesh
        self.pick_layers = {layer.layer_id: layer.mesh for layer in case.layers if layer.pickable}
        if case.synthetic:
            vessels = []
            for width, x, y in vessel_curves():
                points = np.column_stack((x, y, surface_height(x, y) + .18))
                vessels.append(pv.lines_from_points(points).tube(radius=width / 18, n_sides=6))
            self.plotter.add_mesh(
                pv.merge(vessels), color="#496e70", pickable=False, smooth_shading=True, render=False,
            )
        self.contact_shape = pv.Sphere(radius=CONTACT_DIAMETER_MM / 2, theta_resolution=24, phi_resolution=18)
        self.disc_shapes = {}
        self.contacts = {}
        self.contact_is_disc = {}
        self.array_actors = {}
        self.array_meshes = {}
        self.array_silicone_actors = {}
        self.gizmo_actors = {}
        self.gizmo_meshes = {}
        self.gizmo_move_shape = pv.Sphere(radius=2.8, theta_resolution=24, phi_resolution=18).triangulate()
        self.landmark_actor = None
        self.landmark_key = None
        self.field_actor = None
        self.field_key = None
        self.grid_actor = None
        self.grid_key = None
        self.t1_slice_actors = {}
        self.synthetic = case.synthetic
        self.brain_center = np.array([0.0, 0.0, 12.0]) if case.synthetic else np.asarray(self.plotter.center, dtype=float)
        self.sync(placement, False)
        if case.synthetic:
            self.plotter.camera_position = [(0, -14, 195), (0, 0, 12), (0, 1, 0)]
            self.plotter.camera.parallel_scale = 43
        else:
            centre = self.brain_center.copy()
            localized = [contact.xyz_mm for contact in placement.contacts if contact.xyz_mm is not None]
            locus = np.mean(localized, axis=0) if localized else centre + [0, 0, 1]
            direction = locus - centre
            if np.linalg.norm(direction) < 1:
                direction = np.array([0., 0., 1.])
            direction /= np.linalg.norm(direction)
            target = centre
            view_up = (0, 1, 0) if abs(direction[2]) > .85 else (0, 0, 1)
            self.plotter.camera_position = [target + 250 * direction, target, view_up]
            self.plotter.camera.parallel_scale = 69
        self.plotter.enable_parallel_projection()
        self.plotter.renderer.ResetCameraClippingRange()
        self.base_camera = (
            np.array(self.plotter.camera.position),
            np.array(self.plotter.camera.focal_point),
            np.array(self.plotter.camera.up),
            self.plotter.camera.parallel_scale,
        )

    def set_camera_pivot(self, pivot, client_camera=None):
        """Shift camera focal/rotation center to `pivot` while preserving current viewing angle and zoom."""
        target = _finite_vec3(pivot)
        if target is None:
            return None
        camera = self.plotter.camera
        client = client_camera if isinstance(client_camera, dict) else {}
        cur_focal = _finite_vec3(client.get("focalPoint"))
        if cur_focal is None:
            cur_focal = np.asarray(camera.GetFocalPoint(), dtype=float)
        cur_pos = _finite_vec3(client.get("position"))
        if cur_pos is None:
            cur_pos = np.asarray(camera.GetPosition(), dtype=float)
        view_up = _finite_vec3(client.get("viewUp"))
        if view_up is None:
            view_up = np.asarray(camera.GetViewUp(), dtype=float)
        offset = cur_pos - cur_focal
        distance = float(np.linalg.norm(offset))
        if not np.isfinite(distance) or distance < 1e-3:
            base_offset = self.base_camera[0] - self.base_camera[1]
            distance = float(np.linalg.norm(base_offset))
            if not np.isfinite(distance) or distance < 1e-3:
                distance = 250.0
            direction = np.array([0.0, 0.0, 1.0])
        else:
            direction = offset / distance
        parallel_scale = _positive_scalar(client.get("parallelScale"))
        if parallel_scale is None:
            parallel_scale = _positive_scalar(camera.GetParallelScale()) or float(self.base_camera[3])
        if "parallelProjection" in client and isinstance(client["parallelProjection"], (bool, int)):
            parallel_projection = bool(client["parallelProjection"])
        else:
            parallel_projection = bool(camera.GetParallelProjection())
        view_angle = _positive_scalar(client.get("viewAngle"))
        new_pos = target + distance * direction
        camera.SetPosition(*new_pos)
        camera.SetFocalPoint(*target)
        camera.SetViewUp(*view_up)
        camera.SetParallelProjection(parallel_projection)
        camera.SetParallelScale(parallel_scale)
        if view_angle is not None:
            camera.SetViewAngle(view_angle)
        self.plotter.renderer.ResetCameraClippingRange()
        return target.tolist()

    def apply_camera_preset(self, preset_id, client_camera=None, *, pivot_override=None):
        preset = CAMERA_PRESET_LOOKUP.get(str(preset_id or "").strip().lower())
        if preset is None:
            return None
        camera = self.plotter.camera
        client = client_camera if isinstance(client_camera, dict) else {}
        focal = _finite_vec3(pivot_override) if pivot_override is not None else None
        if focal is None:
            focal = _finite_vec3(client.get("focalPoint"))
        if focal is None:
            focal = np.asarray(camera.GetFocalPoint(), dtype=float)
        cur_focal = _finite_vec3(client.get("focalPoint"))
        if cur_focal is None:
            cur_focal = np.asarray(camera.GetFocalPoint(), dtype=float)
        position = _finite_vec3(client.get("position"))
        if position is None:
            position = np.asarray(camera.GetPosition(), dtype=float)
        distance = float(np.linalg.norm(position - cur_focal))
        if not np.isfinite(distance) or distance < 1e-3:
            base_dist = float(np.linalg.norm(self.base_camera[0] - self.base_camera[1]))
            distance = base_dist if np.isfinite(base_dist) and base_dist >= 1e-3 else 250.
        parallel_scale = _positive_scalar(client.get("parallelScale"))
        if parallel_scale is None:
            parallel_scale = _positive_scalar(camera.GetParallelScale()) or float(self.base_camera[3])
        if "parallelProjection" in client and isinstance(client["parallelProjection"], (bool, int)):
            parallel_projection = bool(client["parallelProjection"])
        else:
            parallel_projection = bool(camera.GetParallelProjection())
        view_angle = _positive_scalar(client.get("viewAngle"))
        new_pos = focal + distance * np.asarray(preset["offset"], dtype=float)
        new_up = np.asarray(preset["up"], dtype=float)
        camera.SetPosition(*new_pos)
        camera.SetFocalPoint(*focal)
        camera.SetViewUp(*new_up)
        camera.SetParallelProjection(parallel_projection)
        camera.SetParallelScale(parallel_scale)
        if view_angle is not None:
            camera.SetViewAngle(view_angle)
        self.plotter.renderer.ResetCameraClippingRange()
        return preset, focal.tolist()

    def show_landmarks(self, rows):
        key = tuple((tuple(row["xyz_mm"]), row["holdout"]) for row in rows)
        if key == self.landmark_key:
            return
        self.landmark_key = key
        if self.landmark_actor is not None:
            self.plotter.remove_actor(self.landmark_actor, reset_camera=False, render=False)
            self.landmark_actor = None
        if key:
            marks = pv.PolyData(np.array([pair[0] for pair in key]))
            marks["landmark_color"] = np.array([
                [241, 184, 125] if holdout else [117, 225, 223] for _, holdout in key
            ], dtype=np.uint8)
            self.landmark_actor = self.plotter.add_mesh(
                marks, name="registration-landmarks", style="points", scalars="landmark_color", rgb=True,
                point_size=9, render_points_as_spheres=True, pickable=False, reset_camera=False, render=False,
            )

    def show_operative_field(self, field_dict):
        key = (tuple(field_dict["centre_mm"]), float(field_dict["radius_mm"])) if field_dict else None
        if key == self.field_key:
            return
        self.field_key = key
        if self.field_actor is not None:
            self.plotter.remove_actor(self.field_actor, reset_camera=False, render=False)
            self.field_actor = None
        if key is not None:
            centre, radius = key
            sphere = pv.Sphere(radius=radius, center=centre, theta_resolution=36, phi_resolution=24)
            self.field_actor = self.plotter.add_mesh(
                sphere, name="operative-field", color="#7af5cb", opacity=.14,
                style="wireframe", line_width=1.2, pickable=False, reset_camera=False, render=False,
            )

    def set_t1_slice(self, axis, corners, tcoords, rgb, opacity=.85, visible=True):
        existing = self.t1_slice_actors.pop(axis, None)
        if existing is not None:
            self.plotter.remove_actor(existing, reset_camera=False, render=False)
        if not visible:
            return
        plane = pv.PolyData(
            np.asarray(corners, dtype=np.float32),
            faces=np.array([4, 0, 1, 2, 3], dtype=int),
        )
        plane.active_texture_coordinates = np.asarray(tcoords, dtype=np.float32)
        texture = pv.numpy_to_texture(np.ascontiguousarray(rgb, dtype=np.uint8))
        self.t1_slice_actors[axis] = self.plotter.add_mesh(
            plane, name=f"t1-slice-{axis}", texture=texture, lighting=False,
            opacity=float(opacity), pickable=False, reset_camera=False, render=False,
        )

    def set_t1_slice_opacity(self, opacity):
        value = float(opacity)
        for actor in self.t1_slice_actors.values():
            actor.prop.opacity = value

    def remove_layer(self, layer_id):
        existing = self.layers.pop(layer_id, None)
        self.layer_meshes.pop(layer_id, None)
        self.parcellated_layers.discard(layer_id)
        is_volume = self.volume_layers.pop(layer_id, None) is not None
        if existing is None:
            return
        if is_volume or isinstance(existing, vtkVolume):
            self.plotter.renderer.RemoveViewProp(existing)
        else:
            self.plotter.remove_actor(existing, reset_camera=False, render=False)

    def set_layer_parcellation_mesh(self, layer_id, parcellated_mesh, *, visible=True):
        """Apply a display mesh carrying cell_data['parcellation_rgb'] to an existing surface actor in-place."""
        actor = self.layers.get(layer_id)
        persistent = self.layer_meshes.get(layer_id)
        if actor is None or persistent is None or layer_id in self.volume_layers:
            return False
        persistent.copy_from(parcellated_mesh)
        persistent.Modified()
        mapper = actor.mapper
        mapper.SetScalarModeToUseCellData()
        mapper.SelectColorArray("parcellation_rgb")
        mapper.SetColorModeToDirectScalars()
        mapper.SetScalarVisibility(bool(visible))
        mapper.Modified()
        self.parcellated_layers.add(layer_id)
        return True

    def update_layer_parcellation_rgb(self, layer_id, cell_rgb, *, visible=True):
        """Update cell_data['parcellation_rgb'] on an already parcellated surface in-place."""
        actor = self.layers.get(layer_id)
        persistent = self.layer_meshes.get(layer_id)
        if actor is None or persistent is None or layer_id in self.volume_layers:
            return False
        rgb = np.ascontiguousarray(cell_rgb, dtype=np.uint8)
        if len(rgb) != persistent.n_cells:
            return False
        current = persistent.cell_data.get("parcellation_rgb")
        if current is not None and current.shape == rgb.shape and current.dtype == rgb.dtype:
            current[:] = rgb
        else:
            persistent.cell_data["parcellation_rgb"] = rgb
        vtk_arr = persistent.GetCellData().GetArray("parcellation_rgb")
        if vtk_arr is not None:
            vtk_arr.Modified()
        persistent.GetCellData().Modified()
        persistent.Modified()
        mapper = actor.mapper
        mapper.SetScalarModeToUseCellData()
        mapper.SelectColorArray("parcellation_rgb")
        mapper.SetColorModeToDirectScalars()
        mapper.SetScalarVisibility(bool(visible))
        mapper.Modified()
        self.parcellated_layers.add(layer_id)
        return True

    def set_layer_parcellation_visible(self, layer_id, enabled):
        """Instant <1 ms toggle between cortical parcellation colors and solid surface color."""
        if layer_id not in self.parcellated_layers or layer_id in self.volume_layers:
            return False
        actor = self.layers.get(layer_id)
        if actor is None:
            return False
        mapper = actor.mapper
        mapper.SetScalarVisibility(bool(enabled))
        mapper.Modified()
        return True

    def add_static_layer(
        self, layer_id, mesh, color=T1_SURFACE_COLOR, opacity=T1_SURFACE_OPACITY,
        *, visible=True, wireframe=False, max_faces=68000,
    ):
        self.remove_layer(layer_id)
        display = mesh.decimate(1 - max_faces / mesh.n_cells) if max_faces and mesh.n_cells > max_faces else mesh
        actor = self.plotter.add_mesh(
            display, name=layer_id, color=color, opacity=float(opacity),
            pickable=False, smooth_shading=True, ambient=.16, diffuse=.82,
            specular=.22, specular_power=24, reset_camera=False, render=False,
        )
        actor.SetVisibility(bool(visible))
        if wireframe:
            actor.prop.SetRepresentationToWireframe()
        self.layers[layer_id] = actor
        self.layer_meshes[layer_id] = display

    def add_volume_layer(
        self, layer_id, grid, affine, color=VASCULAR_SURFACE_COLOR, opacity=VASCULAR_SURFACE_OPACITY,
        *, visible=True, blend_mode="composite",
    ):
        mode = blend_mode if blend_mode in VASCULAR_VOLUME_MODES else "composite"
        self.remove_layer(layer_id)
        mapper = vtkSmartVolumeMapper()
        mapper.SetInputData(grid)
        mapper.SetScalarModeToUsePointData()
        mapper.SelectScalarArray("vesselness")
        mapper.SetSampleDistance(0.5)
        mapper.SetAutoAdjustSampleDistances(True)

        ctf = vtkColorTransferFunction()
        _apply_volume_color_tf(ctf, color)
        pwf = vtkPiecewiseFunction()
        _apply_volume_opacity_tf(pwf, opacity, blend_mode=mode)

        prop = vtkVolumeProperty()
        prop.SetColor(ctf)
        prop.SetScalarOpacity(pwf)
        prop.SetScalarOpacityUnitDistance(1.2)
        prop.SetInterpolationTypeToLinear()
        prop.SetIndependentComponents(True)
        _apply_volume_blend_mode(mapper, prop, mode)

        volume = vtkVolume()
        volume.SetMapper(mapper)
        volume.SetProperty(prop)
        volume.SetPickable(False)
        matrix = vtkMatrix4x4()
        arr = np.asarray(affine, dtype=float)
        for row in range(4):
            for col in range(4):
                matrix.SetElement(row, col, float(arr[row, col]))
        volume.SetUserMatrix(matrix)
        volume.SetVisibility(bool(visible))
        self.plotter.renderer.AddVolume(volume)
        self.layers[layer_id] = volume
        self.volume_layers[layer_id] = {
            "grid": grid,
            "affine": arr.copy(),
            "color": color,
            "opacity": float(opacity),
            "blend_mode": mode,
            "mapper": mapper,
            "prop": prop,
            "ctf": ctf,
            "pwf": pwf,
        }

    def set_layer_opacity(self, layer_id, opacity):
        value = float(opacity)
        meta = self.volume_layers.get(layer_id)
        if meta is not None:
            meta["opacity"] = value
            _apply_volume_opacity_tf(meta["pwf"], value, blend_mode=meta["blend_mode"])
            return
        self.layers[layer_id].prop.opacity = value

    def set_layer_color(self, layer_id, color):
        meta = self.volume_layers.get(layer_id)
        if meta is not None:
            meta["color"] = color
            _apply_volume_color_tf(meta["ctf"], color)
            return
        self.layers[layer_id].prop.color = color

    def set_volume_blend_mode(self, layer_id, blend_mode):
        meta = self.volume_layers.get(layer_id)
        if meta is None:
            return False
        mode = blend_mode if blend_mode in VASCULAR_VOLUME_MODES else "composite"
        meta["blend_mode"] = mode
        _apply_volume_blend_mode(meta["mapper"], meta["prop"], mode)
        _apply_volume_opacity_tf(meta["pwf"], meta["opacity"], blend_mode=mode)
        return True

    def set_layer_wireframe(self, layer_id, wireframe):
        if layer_id in self.volume_layers:
            return
        if wireframe:
            self.layers[layer_id].prop.SetRepresentationToWireframe()
        else:
            self.layers[layer_id].prop.SetRepresentationToSurface()

    def _sync_array_links(self, placement, show_links=True):
        if not show_links or not placement.array_shape:
            key = None
        else:
            rows, cols = placement.array_shape
            coords = tuple(contact.xyz_mm for contact in placement.contacts)
            key = (rows, cols, coords)
        if key == self.grid_key:
            return
        self.grid_key = key
        if self.grid_actor is not None:
            self.plotter.remove_actor(self.grid_actor, reset_camera=False, render=False)
            self.grid_actor = None
        if key is None:
            return
        rows, cols, coords = key
        points = []
        lines = []
        index_map = {}
        z_offset = 1.1 if self.synthetic else 0.
        for idx, xyz in enumerate(coords):
            if xyz is not None:
                index_map[idx] = len(points)
                points.append((xyz[0], xyz[1], xyz[2] + z_offset))
        for r in range(rows):
            for c in range(cols):
                i = r * cols + c
                if i not in index_map:
                    continue
                if c + 1 < cols and (i + 1) in index_map:
                    lines.extend((2, index_map[i], index_map[i + 1]))
                if r + 1 < rows and (i + cols) in index_map:
                    lines.extend((2, index_map[i], index_map[i + cols]))
        if not lines:
            return
        mesh = pv.PolyData(np.asarray(points, dtype=float), lines=np.asarray(lines, dtype=int))
        self.grid_actor = self.plotter.add_mesh(
            mesh, name="array-grid-links", color="#9be6d1", opacity=.42, line_width=1.8,
            pickable=False, reset_camera=False, render=False,
        )

    def _disc_shape(self, diameter_mm):
        key = round(float(diameter_mm or 2.3), 2)
        shape = self.disc_shapes.get(key)
        if shape is None:
            # Cylinder oriented along local +Z so _align_z_matrix aligns it flush to the cortex normal.
            shape = pv.Cylinder(
                center=(0.0, 0.0, 0.0), direction=(0.0, 0.0, 1.0),
                radius=max(0.4, key / 2.0), height=0.48, resolution=28, capping=True,
            ).triangulate()
            self.disc_shapes[key] = shape
        return shape

    def clear_electrode_arrays(self):
        for group in self.array_actors.values():
            for actor in group.values():
                self.plotter.remove_actor(actor, reset_camera=False, render=False)
        self.array_actors.clear()
        self.array_meshes.clear()
        self.array_silicone_actors.clear()

    def clear_array_gizmo(self):
        # Hide persistent gizmo actors in-place instead of freeing/reallocating VTK C++ objects
        # (prevents trame_vtk C++ pointer-reuse PROP_CACHE / WebGL buffer collisions during drag).
        for actor in self.gizmo_actors.values():
            actor.SetVisibility(False)

    def _upsert_array_part(self, array_id, part, new_mesh, *, visible, pickable=False, **add_kwargs):
        group = self.array_actors.setdefault(array_id, {})
        meshes = self.array_meshes.setdefault(array_id, {})
        has_geom = new_mesh is not None and new_mesh.n_cells > 0
        actor = group.get(part)
        if not has_geom:
            if actor is not None:
                actor.SetVisibility(False)
                actor.SetPickable(False)
            return None
        if actor is None:
            persistent = new_mesh.copy(deep=True)
            actor = self.plotter.add_mesh(
                persistent,
                name=f"array:{array_id}:{part}",
                pickable=pickable,
                reset_camera=False,
                render=False,
                **add_kwargs,
            )
            group[part] = actor
            meshes[part] = persistent
        else:
            persistent = meshes[part]
            persistent.copy_from(new_mesh)
            persistent.Modified()
            if "color" in add_kwargs:
                actor.prop.color = add_kwargs["color"]
            if "opacity" in add_kwargs:
                actor.prop.opacity = float(add_kwargs["opacity"])
            if "ambient" in add_kwargs:
                actor.prop.ambient = float(add_kwargs["ambient"])
            actor.SetPickable(pickable)
        actor.SetVisibility(bool(visible))
        return actor

    def sync_electrode_arrays(
        self, arrays, visuals_by_id, active_array_id=None, *, editing=False, prune_missing=True,
    ):
        if prune_missing:
            keep_ids = {arr.array_id for arr in arrays if arr.array_id in visuals_by_id}
            for stale_id in list(self.array_actors.keys() - keep_ids):
                for actor in self.array_actors.pop(stale_id).values():
                    self.plotter.remove_actor(actor, reset_camera=False, render=False)
                self.array_meshes.pop(stale_id, None)
                self.array_silicone_actors.pop(stale_id, None)

        for arr in arrays:
            vis = visuals_by_id.get(arr.array_id)
            if vis is None:
                continue
            is_active = arr.array_id == active_array_id
            visible = bool(arr.visible)
            silicone_opacity = max(0.08, min(0.95, float(arr.silicone_opacity)))
            silicone_actor = self._upsert_array_part(
                arr.array_id, "silicone", vis.silicone_mesh,
                visible=visible,
                pickable=(not editing and visible),
                color=arr.silicone_color,
                opacity=silicone_opacity,
                smooth_shading=True,
                ambient=0.30 if is_active else 0.24,
                diffuse=0.68,
                specular=0.58,
                specular_power=48,
            )
            if silicone_actor is not None:
                self.array_silicone_actors[arr.array_id] = silicone_actor
            else:
                self.array_silicone_actors.pop(arr.array_id, None)

            self._upsert_array_part(
                arr.array_id, "tail", vis.lead_tail_mesh,
                visible=visible,
                pickable=False,
                color=arr.silicone_color,
                opacity=min(0.88, silicone_opacity + 0.14),
                smooth_shading=True,
                ambient=0.26,
                diffuse=0.65,
                specular=0.45,
                specular_power=36,
            )
            self._upsert_array_part(
                arr.array_id, "wires", vis.wires_mesh,
                visible=visible,
                pickable=False,
                color="#e2e8f0" if is_active else "#cbd5e1",
                opacity=0.55 if is_active else 0.36,
                line_width=1.4,
            )
            self._upsert_array_part(
                arr.array_id, "marker", vis.first_marker_mesh,
                visible=visible,
                pickable=False,
                color="#fbbf24" if is_active else "#f59e0b",
                opacity=0.96,
                smooth_shading=True,
                ambient=0.50,
                diffuse=0.70,
                specular=0.35,
            )

    def _upsert_gizmo_mesh(self, key, new_mesh, *, visible, **add_kwargs):
        has_geom = visible and new_mesh is not None and new_mesh.n_cells > 0
        actor = self.gizmo_actors.get(key)
        if not has_geom:
            if actor is not None:
                actor.SetVisibility(False)
            return None
        if actor is None:
            persistent = new_mesh.copy(deep=True)
            actor = self.plotter.add_mesh(
                persistent,
                name=f"gizmo:{key}",
                pickable=False,
                reset_camera=False,
                render=False,
                **add_kwargs,
            )
            self.gizmo_actors[key] = actor
            self.gizmo_meshes[key] = persistent
        else:
            persistent = self.gizmo_meshes[key]
            persistent.copy_from(new_mesh)
            persistent.Modified()
        actor.SetVisibility(True)
        return actor

    def sync_array_gizmo(self, gizmo, *, visible=True):
        if not visible or not gizmo:
            self.clear_array_gizmo()
            return
        self._upsert_gizmo_mesh(
            "ring", gizmo.get("ring_mesh"), visible=True,
            color="#f59e0b", opacity=0.86, smooth_shading=True,
            ambient=0.55, diffuse=0.60, specular=0.30,
        )
        self._upsert_gizmo_mesh(
            "axes", gizmo.get("axes_mesh"), visible=True,
            color="#fde047", opacity=0.98, smooth_shading=True,
            ambient=0.60, diffuse=0.65, specular=0.40,
        )
        move_pos = gizmo.get("move_handle_mm")
        move_actor = self.gizmo_actors.get("move")
        if move_pos is not None:
            if move_actor is None:
                move_actor = self.plotter.add_mesh(
                    self.gizmo_move_shape,
                    name="gizmo:move",
                    color="#34d399",
                    opacity=0.95,
                    smooth_shading=True,
                    ambient=0.52,
                    diffuse=0.68,
                    specular=0.48,
                    pickable=False,
                    reset_camera=False,
                    render=False,
                )
                self.gizmo_actors["move"] = move_actor
            move_actor.position = tuple(float(v) for v in move_pos)
            move_actor.SetVisibility(True)
        elif move_actor is not None:
            move_actor.SetVisibility(False)

    def sync(
        self, placement, editing, powers=None, names_to_update=None, show_grid_links=True,
        *, overlap_contacts=(),
    ):
        powers = powers or {}
        overlap_set = set(overlap_contacts or ())
        power_min = min(powers.values(), default=0.)
        power_range = max(powers.values(), default=0.) - power_min
        arrays = getattr(placement, "arrays", ()) or ()
        array_lookup = {arr.array_id: arr for arr in arrays}
        if names_to_update is None:
            names = {contact.name for contact in placement.contacts if contact.xyz_mm is not None}
            for name in self.contacts.keys() - names:
                self.plotter.remove_actor(self.contacts.pop(name), reset_camera=False, render=False)
                self.contact_is_disc.pop(name, None)
            points = placement.contacts
            self._sync_array_links(placement, show_links=(show_grid_links and not arrays))
            self.show_operative_field(placement.operative_field)
        else:
            points = [placement.contact(name) for name in names_to_update]
        for contact in points:
            if contact.xyz_mm is None:
                continue
            arr = array_lookup.get(getattr(contact, "array_id", None))
            normal = getattr(contact, "normal_mm", None)
            use_disc = bool(arr is not None or normal is not None)
            diameter = (
                getattr(contact, "contact_diameter_mm", None)
                or (arr.contact_diameter_mm if arr is not None else None)
                or 2.3
            )
            disc_key = round(float(diameter), 2) if use_disc else None
            if contact.name not in self.contacts or self.contact_is_disc.get(contact.name) != disc_key:
                if contact.name in self.contacts:
                    self.plotter.remove_actor(self.contacts.pop(contact.name), reset_camera=False, render=False)
                shape = self._disc_shape(diameter) if use_disc else self.contact_shape
                self.contacts[contact.name] = self.plotter.add_mesh(
                    shape, name=f"contact:{contact.name}",
                    color="#e5e7eb" if use_disc else "#e8d2a0",
                    smooth_shading=True,
                    ambient=0.36 if use_disc else 0.45,
                    diffuse=0.72 if use_disc else 0.80,
                    specular=0.65 if use_disc else 0.20,
                    specular_power=36 if use_disc else 20,
                    reset_camera=False, render=False,
                )
                self.contact_is_disc[contact.name] = disc_key
            x, y, z = contact.xyz_mm
            actor = self.contacts[contact.name]
            visible = True if arr is None else bool(arr.visible)
            selected = contact.name == placement.selected
            actor.SetVisibility(visible)
            if use_disc:
                lift = 0.12 + 0.5 * (float(arr.silicone_thickness_mm) if arr is not None else 0.65)
                nvec = np.asarray(normal if normal is not None else (0.0, 0.0, 1.0), dtype=float)
                nn = float(np.linalg.norm(nvec))
                nvec = nvec / nn if np.isfinite(nn) and nn > 1e-8 else np.array([0.0, 0.0, 1.0])
                pos = np.array([x, y, z], dtype=float) + lift * nvec
                actor.position = (0.0, 0.0, 0.0)
                actor.scale = (1.0, 1.0, 1.0)
                actor.SetUserMatrix(_align_z_matrix(pos, nvec, scale=(1.18 if selected else 1.0)))
            else:
                if actor.GetUserMatrix() is not None:
                    actor.SetUserMatrix(None)
                actor.position = (x, y, z + 1.1 if self.synthetic else z)
            actor.SetPickable(visible and not editing)
            if selected:
                color = "#7af5cb"
            elif contact.name in overlap_set:
                color = "#fb923c"
            elif contact.name in powers:
                t = (powers[contact.name] - power_min) / power_range if power_range else .5
                color = (.27 + .66 * t, .67 - .20 * t, .78 - .58 * t)
            elif use_disc:
                color = "#64748b" if contact.bad_channel else "#e5e7eb"
            else:
                color = "#a79993" if contact.bad_channel else "#f2d49a"
            actor.prop.color = color
            if not use_disc:
                actor.scale = (1.42,) * 3 if selected else (1,) * 3
