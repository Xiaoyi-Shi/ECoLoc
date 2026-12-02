"""Multi-viewport synchronized 2D/3D preview (`/?ui=multiview`) and Power Analysis tab (`/?ui=power`)."""

import asyncio
from base64 import b64encode
from copy import deepcopy
from pathlib import Path
import time

import numpy as np
import pyvista as pv
from trame.ui.html import DivLayout
from trame.widgets import client, html, vtk
from vtkmodules.vtkCommonDataModel import vtkPiecewiseFunction
from vtkmodules.vtkCommonMath import vtkMatrix4x4
from vtkmodules.vtkRenderingCore import vtkColorTransferFunction, vtkVolume, vtkVolumeProperty
from vtkmodules.vtkRenderingVolumeOpenGL2 import vtkSmartVolumeMapper

from ecoloc.backend.asset_catalog import (
    NATIVE as NATIVE_SPACE, build_asset_slice_renderer, get_case_preview_point,
    transform_view_points,
)
from ecoloc.backend.placement import CONTACT_DIAMETER_MM
from ecoloc.backend.workbench_service import (
    build_array_visuals, build_slice_renderer, create_tumor_mask_editor,
)

from .scene import (
    CAMERA_PRESETS,
    CAMERA_PRESET_LOOKUP,
    VASCULAR_SURFACE_COLOR,
    VASCULAR_SURFACE_OPACITY,
    VASCULAR_VOLUME_MODES,
    _align_z_matrix,
    _apply_volume_blend_mode,
    _apply_volume_color_tf,
    _apply_volume_opacity_tf,
    layer_style,
)


MAX_PANES = 6
PLANE_MODE_TO_LABEL = {
    "sagittal": "矢状",
    "coronal": "冠状",
    "axial": "轴向",
}
PLANE_MODE_TITLES = {
    "3d": "3D 视图",
    "axial": "2D 轴向 (Z)",
    "coronal": "2D 冠状 (Y)",
    "sagittal": "2D 矢状 (X)",
}
# Step 1 voxel along each plane's normal by stepping an orthogonal plane in SliceRenderer.
WHEEL_STEP_ORTHO = {
    "sagittal": ("轴向", 1, 0),
    "coronal": ("轴向", 0, -1),
    "axial": ("矢状", 0, -1),
}


def _png_data_url(png_bytes):
    return f"data:image/png;base64,{b64encode(png_bytes).decode('ascii')}"


class MultiViewPaneScene:
    """Lightweight per-pane 3D VTK scene mirroring layers, volumes, parcellations, and electrodes from main Scene."""

    def __init__(self, wb, pane_id):
        self.wb = wb
        self.pane_id = pane_id
        self.plotter = pv.Plotter(off_screen=True, window_size=(640, 480), lighting="light kit")
        self.plotter.set_background("#0a1318")
        self.populated = False
        self.layer_actors = {}
        self.layer_source_meshes = {}
        self.volume_layers = {}
        self.t1_slice_actors = {}
        self.array_actors = {}
        self.array_meshes = {}
        self.contact_actors = {}
        self.contact_is_disc = {}
        self.disc_shapes = {}
        self.contact_shape = pv.Sphere(radius=CONTACT_DIAMETER_MM / 2, theta_resolution=18, phi_resolution=14)
        self.cursor_shape = pv.Sphere(radius=2.6, theta_resolution=22, phi_resolution=16)
        self.cursor_actor = None
        self.pick_names = {}
        self.view = None
        self.base_camera = None

    def ensure_populated(self, pane_cfg, cursor_xyz):
        first_populate = not self.populated
        if first_populate:
            self._init_cursor_actor()
            self._sync_scene_layers(pane_cfg)
            self._init_camera()
            self.populated = True
        self.apply_config(pane_cfg, cursor_xyz)
        if first_populate and self.view is not None and self.base_camera is not None:
            self.view.update()
            self.view.push_camera(center_of_rotation=self.base_camera[1].tolist())

    def _init_cursor_actor(self):
        if self.cursor_actor is not None:
            return
        self.cursor_actor = self.plotter.add_mesh(
            self.cursor_shape,
            name=f"mv{self.pane_id}:cursor",
            color="#fde047",
            opacity=0.96,
            smooth_shading=True,
            ambient=0.65,
            diffuse=0.55,
            specular=0.45,
            pickable=False,
            reset_camera=False,
            render=False,
        )
        self.cursor_actor.SetVisibility(False)

    def _remove_pane_layer(self, lid):
        actor = self.layer_actors.pop(lid, None)
        self.layer_source_meshes.pop(lid, None)
        was_vol = self.volume_layers.pop(lid, None) is not None
        if actor is None:
            return
        if was_vol or isinstance(actor, vtkVolume):
            self.plotter.renderer.RemoveViewProp(actor)
        else:
            self.plotter.remove_actor(actor, reset_camera=False, render=False)

    def _upsert_volume_layer(self, lid, src_vol, *, visible, opacity_override=None):
        grid = src_vol.get("grid")
        affine = src_vol.get("affine")
        if grid is None or affine is None:
            return
        color = src_vol.get("color", VASCULAR_SURFACE_COLOR)
        raw_opacity = opacity_override if opacity_override is not None else src_vol.get("opacity", VASCULAR_SURFACE_OPACITY)
        opacity = min(1.0, max(0.0, float(raw_opacity)))
        mode = src_vol.get("blend_mode", "composite")
        if mode not in VASCULAR_VOLUME_MODES:
            mode = "composite"

        existing_meta = self.volume_layers.get(lid)
        if existing_meta is not None and existing_meta.get("grid") is grid:
            # Update style / blend mode in-place
            if existing_meta.get("color") != color:
                existing_meta["color"] = color
                _apply_volume_color_tf(existing_meta["ctf"], color)
            if existing_meta.get("blend_mode") != mode:
                existing_meta["blend_mode"] = mode
                _apply_volume_blend_mode(existing_meta["mapper"], existing_meta["prop"], mode)
                _apply_volume_opacity_tf(existing_meta["pwf"], opacity, blend_mode=mode)
                existing_meta["opacity"] = opacity
            elif abs(float(existing_meta.get("opacity", -1.0)) - opacity) > 1e-6:
                existing_meta["opacity"] = opacity
                _apply_volume_opacity_tf(existing_meta["pwf"], opacity, blend_mode=mode)
            self.layer_actors[lid].SetVisibility(bool(visible))
            return

        # Rebuild volume actor (new grid or switched from surface -> volume)
        self._remove_pane_layer(lid)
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
        self.layer_actors[lid] = volume
        self.volume_layers[lid] = {
            "grid": grid,
            "color": color,
            "opacity": opacity,
            "blend_mode": mode,
            "mapper": mapper,
            "prop": prop,
            "ctf": ctf,
            "pwf": pwf,
        }

    def _upsert_surface_layer(
        self, lid, shared_mesh, layer_meta, *, visible, wireframe, show_parc, opacity_override=None,
    ):
        wb = self.wb
        if shared_mesh is None or shared_mesh.n_cells == 0:
            self._remove_pane_layer(lid)
            return

        case_layer = next((item for item in wb.case.layers if item.layer_id == lid), None)
        if layer_meta is not None:
            color = layer_meta.get("color", "#cbd5e1")
            opacity = float(layer_meta.get("opacity", 1.0))
        elif case_layer is not None:
            color, opacity = layer_style(case_layer, synthetic=wb.case.synthetic)
        else:
            color, opacity = VASCULAR_SURFACE_COLOR, VASCULAR_SURFACE_OPACITY
        if opacity_override is not None:
            opacity = min(1.0, max(0.0, float(opacity_override)))

        is_placement = bool(
            (case_layer is not None and case_layer.placement_surface)
            or lid in wb.scene.imported_placement_surfaces
            or lid in wb.envelope_boundaries
        )
        need_rebuild = (
            lid in self.volume_layers
            or lid not in self.layer_actors
            or self.layer_source_meshes.get(lid) is not shared_mesh
        )
        if need_rebuild:
            self._remove_pane_layer(lid)
            ambient = .16 if not is_placement else .22
            specular = .22 if not is_placement else .12
            actor = self.plotter.add_mesh(
                shared_mesh,
                name=f"mv{self.pane_id}:{lid}",
                color=color,
                opacity=opacity,
                pickable=(lid != "vascular-3d-surface"),
                smooth_shading=True,
                ambient=ambient,
                diffuse=.82,
                specular=specular,
                specular_power=24,
                reset_camera=False,
                render=False,
            )
            self.layer_actors[lid] = actor
            self.layer_source_meshes[lid] = shared_mesh
        else:
            actor = self.layer_actors[lid]
            actor.prop.color = color
            actor.prop.opacity = opacity

        if wireframe:
            actor.prop.SetRepresentationToWireframe()
        else:
            actor.prop.SetRepresentationToSurface()

        actor.SetVisibility(bool(visible))
        actor.SetPickable(bool(visible) and lid != "vascular-3d-surface")

        if lid in wb.scene.parcellated_layers:
            mapper = actor.mapper
            mapper.SetScalarModeToUseCellData()
            mapper.SelectColorArray("parcellation_rgb")
            mapper.SetColorModeToDirectScalars()
            mapper.SetScalarVisibility(bool(show_parc and wb.state.parcellation_available))
            mapper.Modified()

    def set_layer_opacity(self, lid, opacity):
        alpha = min(1.0, max(0.0, float(opacity)))
        if lid in self.volume_layers:
            meta = self.volume_layers[lid]
            if abs(float(meta.get("opacity", -1.0)) - alpha) > 1e-6:
                meta["opacity"] = alpha
                _apply_volume_opacity_tf(meta["pwf"], alpha, blend_mode=meta.get("blend_mode", "composite"))
            return True
        actor = self.layer_actors.get(lid)
        if actor is not None:
            actor.prop.opacity = alpha
            return True
        return False

    def _sync_scene_layers(self, pane_cfg):
        wb = self.wb
        visible_layers = set(pane_cfg.get("visible_layers") or ())
        wireframe_layers = set(pane_cfg.get("wireframe_layers") or ())
        layer_opacities = pane_cfg.get("layer_opacities") or {}
        show_parc = bool(pane_cfg.get("show_parcellation", True))
        meta_by_id = {item["id"]: item for item in (wb.state.layers or ())}
        active_ids = set(wb.scene.layers.keys())

        # Prune any layers removed from the main scene
        for stale_id in list(self.layer_actors.keys() - active_ids):
            self._remove_pane_layer(stale_id)

        # Mirror every current layer in the main scene (case layers, vascular surface/volume, T1 surface, derived envelopes)
        ordered_ids = [item["id"] for item in (wb.state.layers or ()) if item["id"] in active_ids]
        for lid in active_ids:
            if lid not in ordered_ids:
                ordered_ids.append(lid)

        for lid in ordered_ids:
            vis = lid in visible_layers
            op_override = layer_opacities.get(lid)
            if lid in wb.scene.volume_layers:
                self._upsert_volume_layer(
                    lid, wb.scene.volume_layers[lid], visible=vis, opacity_override=op_override,
                )
            else:
                shared_mesh = wb.scene.layer_meshes.get(lid)
                self._upsert_surface_layer(
                    lid,
                    shared_mesh,
                    meta_by_id.get(lid),
                    visible=vis,
                    wireframe=(lid in wireframe_layers),
                    show_parc=show_parc,
                    opacity_override=op_override,
                )

    def _init_camera(self):
        pos, focal, up, scale = self.wb.scene.base_camera
        cam = self.plotter.camera
        cam.SetPosition(*pos)
        cam.SetFocalPoint(*focal)
        cam.SetViewUp(*up)
        cam.SetParallelProjection(True)
        cam.SetParallelScale(float(scale))
        self.plotter.renderer.ResetCameraClippingRange()
        self.base_camera = (pos.copy(), focal.copy(), up.copy(), float(scale))

    def apply_config(self, pane_cfg, cursor_xyz):
        self._sync_scene_layers(pane_cfg)
        self.sync_electrodes(show=bool(pane_cfg.get("show_electrodes", True)))
        self.sync_cursor(cursor_xyz, visible=bool(pane_cfg.get("show_cursor", True)))
        self.sync_t1_slices(pane_cfg, cursor_xyz)
        self.refresh_pick_names()

    def refresh_pick_names(self):
        if self.view is None:
            return
        self.pick_names = {
            self.view.get_scene_object_id(actor): lid
            for lid, actor in self.layer_actors.items()
            if lid not in self.volume_layers and (lid in self.wb.scene.pick_layers or lid in self.wb.cortical_layers)
        }

    def sync_cursor(self, xyz, *, visible=True):
        if self.cursor_actor is None:
            return
        if xyz is None or not visible:
            self.cursor_actor.SetVisibility(False)
            return
        self.cursor_actor.position = tuple(float(v) for v in xyz)
        self.cursor_actor.SetVisibility(True)

    def sync_t1_slices(self, pane_cfg, cursor_xyz):
        t1_axes = (
            bool(pane_cfg.get("t1_slice_0", False)),
            bool(pane_cfg.get("t1_slice_1", False)),
            bool(pane_cfg.get("t1_slice_2", False)),
        )
        opacity = float(pane_cfg.get("t1_slice_opacity", 0.85))
        if not any(t1_axes):
            for axis in list(self.t1_slice_actors):
                actor = self.t1_slice_actors.pop(axis)
                self.plotter.remove_actor(actor, reset_camera=False, render=False)
            return
        vol = self.wb._ensure_t1_volume()
        if vol is None or not vol.valid:
            return
        indices = vol.default_indices
        if cursor_xyz is not None:
            mapped = vol.point_to_indices(cursor_xyz)
            if mapped is not None:
                indices = mapped
        for axis in range(3):
            existing = self.t1_slice_actors.pop(axis, None)
            if existing is not None:
                self.plotter.remove_actor(existing, reset_camera=False, render=False)
            if not t1_axes[axis]:
                continue
            idx = min(max(int(indices[axis]), 0), vol.shape[axis] - 1)
            corners, tcoords, rgb = vol.slice_quad(axis, idx)
            plane = pv.PolyData(
                np.asarray(corners, dtype=np.float32),
                faces=np.array([4, 0, 1, 2, 3], dtype=int),
            )
            plane.active_texture_coordinates = np.asarray(tcoords, dtype=np.float32)
            texture = pv.numpy_to_texture(np.ascontiguousarray(rgb, dtype=np.uint8))
            self.t1_slice_actors[axis] = self.plotter.add_mesh(
                plane,
                name=f"mv{self.pane_id}:t1-slice-{axis}",
                texture=texture,
                lighting=False,
                opacity=opacity,
                pickable=False,
                reset_camera=False,
                render=False,
            )

    def _disc_shape(self, diameter_mm):
        key = round(float(diameter_mm or 2.3), 2)
        shape = self.disc_shapes.get(key)
        if shape is None:
            shape = pv.Cylinder(
                center=(0.0, 0.0, 0.0), direction=(0.0, 0.0, 1.0),
                radius=max(0.4, key / 2.0), height=0.48, resolution=20, capping=True,
            ).triangulate()
            self.disc_shapes[key] = shape
        return shape

    def _upsert_array_part(self, array_id, part, new_mesh, *, visible, **add_kwargs):
        group = self.array_actors.setdefault(array_id, {})
        meshes = self.array_meshes.setdefault(array_id, {})
        has_geom = visible and new_mesh is not None and new_mesh.n_cells > 0
        actor = group.get(part)
        if not has_geom:
            if actor is not None:
                actor.SetVisibility(False)
            return
        if actor is None:
            persistent = new_mesh.copy(deep=True)
            actor = self.plotter.add_mesh(
                persistent,
                name=f"mv{self.pane_id}:array:{array_id}:{part}",
                pickable=False,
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
        actor.SetVisibility(True)

    def sync_electrodes(self, *, show=True):
        placement = self.wb.placement
        arrays = getattr(placement, "arrays", ()) or ()
        array_lookup = {arr.array_id: arr for arr in arrays}
        keep_ids = {arr.array_id for arr in arrays} if show else set()
        for stale_id in list(self.array_actors.keys() - keep_ids):
            for actor in self.array_actors.pop(stale_id).values():
                self.plotter.remove_actor(actor, reset_camera=False, render=False)
            self.array_meshes.pop(stale_id, None)
        if show:
            for arr in arrays:
                surf_id = arr.surface_id if arr.surface_id in self.wb.scene.pick_layers else self.wb.placement_surface()
                surf = self.wb.scene.pick_layers.get(surf_id) if surf_id else None
                vis = build_array_visuals(placement, arr.array_id, surface=surf, include_gizmo=False, preview=True)
                arr_vis = bool(arr.visible)
                opacity = max(0.08, min(0.95, float(arr.silicone_opacity)))
                self._upsert_array_part(
                    arr.array_id, "silicone", vis.silicone_mesh, visible=arr_vis,
                    color=arr.silicone_color, opacity=opacity, smooth_shading=True,
                    ambient=0.28, diffuse=0.68, specular=0.48, specular_power=36,
                )
                self._upsert_array_part(
                    arr.array_id, "marker", vis.first_marker_mesh, visible=arr_vis,
                    color="#fbbf24", opacity=0.95, smooth_shading=True,
                    ambient=0.50, diffuse=0.70, specular=0.35,
                )

        localized = {c.name for c in placement.contacts if c.xyz_mm is not None} if show else set()
        for stale_name in list(self.contact_actors.keys() - localized):
            self.plotter.remove_actor(self.contact_actors.pop(stale_name), reset_camera=False, render=False)
            self.contact_is_disc.pop(stale_name, None)
        if not show:
            return
        for contact in placement.contacts:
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
            if contact.name not in self.contact_actors or self.contact_is_disc.get(contact.name) != disc_key:
                if contact.name in self.contact_actors:
                    self.plotter.remove_actor(self.contact_actors.pop(contact.name), reset_camera=False, render=False)
                shape = self._disc_shape(diameter) if use_disc else self.contact_shape
                self.contact_actors[contact.name] = self.plotter.add_mesh(
                    shape,
                    name=f"mv{self.pane_id}:contact:{contact.name}",
                    color="#e5e7eb" if use_disc else "#f2d49a",
                    smooth_shading=True,
                    ambient=0.38, diffuse=0.72, specular=0.55,
                    pickable=False, reset_camera=False, render=False,
                )
                self.contact_is_disc[contact.name] = disc_key
            actor = self.contact_actors[contact.name]
            visible = True if arr is None else bool(arr.visible)
            selected = contact.name == placement.selected
            actor.SetVisibility(visible)
            x, y, z = contact.xyz_mm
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
                actor.position = (x, y, z)
                actor.scale = (1.35,) * 3 if selected else (1.0,) * 3
            actor.prop.color = "#7af5cb" if selected else ("#e5e7eb" if use_disc else "#f2d49a")

    def apply_camera_preset(self, preset_id):
        if preset_id == "reset":
            if self.base_camera is not None:
                pos, focal, up, scale = self.base_camera
                cam = self.plotter.camera
                cam.SetPosition(*pos)
                cam.SetFocalPoint(*focal)
                cam.SetViewUp(*up)
                cam.SetParallelProjection(True)
                cam.SetParallelScale(float(scale))
                self.plotter.renderer.ResetCameraClippingRange()
                return focal.tolist()
            return None
        preset = CAMERA_PRESET_LOOKUP.get(str(preset_id or "").strip().lower())
        if preset is None:
            return None
        cam = self.plotter.camera
        focal = np.asarray(cam.GetFocalPoint(), dtype=float)
        pos = np.asarray(cam.GetPosition(), dtype=float)
        dist = float(np.linalg.norm(pos - focal))
        if not np.isfinite(dist) or dist < 1.0:
            dist = 250.0
        cam.SetPosition(*(focal + dist * np.asarray(preset["offset"], dtype=float)))
        cam.SetFocalPoint(*focal)
        cam.SetViewUp(*preset["up"])
        self.plotter.renderer.ResetCameraClippingRange()
        return focal.tolist()


class MultiViewController:
    """Manages up to 6 independent or linked 2D/3D viewports in the `/?ui=multiview` tab."""

    def __init__(self, wb):
        self.wb = wb
        self.state = wb.state
        self.activated = False
        self.scenes = [MultiViewPaneScene(wb, i) for i in range(MAX_PANES)]
        self._renderer_cache = {}
        self._pane_cursors = {}
        self._pane_2d_last = {}
        self._last_preview_sync = 0.0
        self._last_3d_cursor_sync = 0.0
        self._tumor_editor = None
        self._tumor_edit_rev = 0
        self._tumor_mesh_task = None
        self._tumor_mesh_gen = 0
        self.linked_xyz = self._initial_cursor_xyz()
        self.panes = self._initial_panes()
        self._init_state()

    def _initial_cursor_xyz(self):
        wb = self.wb
        contact = wb.placement.contact(wb.placement.selected)
        if contact.xyz_mm is not None:
            return tuple(float(v) for v in contact.xyz_mm)
        for item in wb.placement.contacts:
            if item.xyz_mm is not None:
                return tuple(float(v) for v in item.xyz_mm)
        if wb.case.reference_image is not None:
            preview = get_case_preview_point(wb.case)
            if preview is not None:
                return tuple(float(v) for v in preview)
        centre = np.asarray(wb.scene.plotter.center, dtype=float)
        if centre.shape == (3,) and np.isfinite(centre).all():
            return tuple(float(v) for v in centre)
        return (0.0, 0.0, 0.0)

    def _default_visible_layers(self):
        layers = [item["id"] for item in (self.state.layers or ()) if item.get("visible", True)]
        if "vascular-3d-surface" in self.wb.scene.layers and "vascular-3d-surface" not in layers:
            layers.append("vascular-3d-surface")
        return layers

    def _default_wireframe_layers(self):
        return [
            item["id"] for item in (self.state.layers or ())
            if item.get("wireframe") and not item.get("is_volume")
        ]

    def _default_modality(self):
        mods = self.state.slice_modalities or []
        return mods[0]["id"] if mods else "reference"

    def _default_overlays(self):
        return list(self.state.slice_overlays or ())

    def _make_pane(
        self,
        pane_id,
        mode="3d",
        *,
        linked=True,
        visible_layers=None,
        wireframe_layers=None,
        layer_opacities=None,
        show_parcellation=None,
        show_electrodes=True,
    ):
        vis = list(visible_layers) if visible_layers is not None else self._default_visible_layers()
        wires = list(wireframe_layers) if wireframe_layers is not None else self._default_wireframe_layers()
        opacities = dict(layer_opacities) if layer_opacities else {}
        parc_flag = bool(self.state.parcellation_enabled) if show_parcellation is None else bool(show_parcellation)
        return {
            "id": pane_id,
            "mode": mode,
            "linked": bool(linked),
            "visible_layers": vis,
            "wireframe_layers": wires,
            "layer_opacities": opacities,
            "show_parcellation": parc_flag,
            "show_electrodes": bool(show_electrodes),
            "show_cursor": True,
            "t1_slice_0": False,
            "t1_slice_1": False,
            "t1_slice_2": False,
            "t1_slice_opacity": 0.85,
            "modality": self._default_modality(),
            "overlays": self._default_overlays(),
            "space": NATIVE_SPACE,
            "window_low": "",
            "window_high": "",
            "u": 0.5,
            "v": 0.5,
            "cursor_text": self._fmt_xyz(self.linked_xyz),
        }

    def _build_six_pane_layout(self):
        """Default 2x3 layout: Top row 3x 3D comparison views; Bottom row Sagittal (X), Coronal (Y), Axial (Z)."""
        all_visible = self._default_visible_layers()
        cortical_ids = set(self.wb.cortical_layers.keys())
        non_cortical = [lid for lid in all_visible if lid not in cortical_ids]
        cortical_plus_vasc = [
            lid for lid in all_visible if lid in cortical_ids or lid == "vascular-3d-surface"
        ]
        # Fall back gracefully when a synthetic or minimal case has no cortical/non-cortical split
        pane1_layers = non_cortical if non_cortical else all_visible
        pane2_layers = cortical_plus_vasc if cortical_plus_vasc else all_visible
        has_2d = self.wb.case.reference_image is not None

        specs = [
            ("3d", all_visible, True),
            ("3d", pane1_layers, True),
            ("3d", pane2_layers, False),
        ]
        if has_2d:
            specs.extend([
                ("sagittal", all_visible, True),
                ("coronal", all_visible, True),
                ("axial", all_visible, True),
            ])
        else:
            specs.extend([
                ("3d", all_visible, True),
                ("3d", pane1_layers, True),
                ("3d", pane2_layers, False),
            ])
        panes = []
        for idx, (mode, vis_layers, show_elec) in enumerate(specs):
            pane = self._make_pane(
                idx,
                mode,
                linked=True,
                visible_layers=vis_layers,
                show_electrodes=show_elec,
            )
            self._pane_cursors[idx] = self.linked_xyz
            panes.append(pane)
        return panes

    def _initial_panes(self):
        if self.wb.case.reference_image is not None:
            return self._build_six_pane_layout()
        panes = []
        for idx in range(2):
            pane = self._make_pane(idx, "3d", linked=True)
            self._pane_cursors[idx] = self.linked_xyz
            panes.append(pane)
        return panes

    @staticmethod
    def _fmt_xyz(xyz):
        if xyz is None:
            return "—"
        return f"{xyz[0]:.1f} / {xyz[1]:.1f} / {xyz[2]:.1f} mm"

    def _init_state(self):
        updates = {
            "mv_panes": deepcopy(self.panes),
            "mv_max_panes": MAX_PANES,
            "mv_linked_cursor_text": self._fmt_xyz(self.linked_xyz),
            "mv_status": "点击「联动」可同步各窗口 3D 视角及 2D↔3D 十字光标定位。",
            "mv_has_2d": self.wb.case.reference_image is not None,
            "mv_brush_panel_open": False,
            "mv_brush_tool": "navigate",
            "mv_brush_radius": 4.0,
            "mv_brush_3d": False,
            "mv_brush_clip_brain": True,
            "mv_scissors_op": "erase_inside",
            "mv_scissors_shape": "freeform",
            "mv_tumor_available": self.wb.case.reference_image is not None,
            "mv_tumor_can_save": bool(self.wb.case.manifest_path and self.wb.case.manifest_path.is_file()),
            "mv_tumor_has_brain": self.wb.case.brain is not None,
            "mv_tumor_has_backup": False,
            "mv_tumor_dirty": False,
            "mv_tumor_can_undo": False,
            "mv_tumor_can_redo": False,
            "mv_tumor_voxels": 0,
            "mv_tumor_volume_ml": 0.0,
            "mv_tumor_busy": False,
        }
        by_id = {p["id"]: p for p in self.panes}
        for i in range(MAX_PANES):
            p = by_id.get(i)
            updates[f"mv_img_{i}"] = ""
            updates[f"mv_pane_active_{i}"] = p is not None
            updates[f"mv_pane_mode_{i}"] = p["mode"] if p is not None else "3d"
            updates[f"mv_pane_linked_{i}"] = bool(p["linked"]) if p is not None else True
            updates[f"mv_pane_u_{i}"] = float(p["u"]) if p is not None else 0.5
            updates[f"mv_pane_v_{i}"] = float(p["v"]) if p is not None else 0.5
            updates[f"mv_pane_cursor_{i}"] = p["cursor_text"] if p is not None else self._fmt_xyz(self.linked_xyz)
            updates[f"mv_pane_ext_w_{i}"] = 200.0
            updates[f"mv_pane_ext_h_{i}"] = 200.0
        self.state.update(updates)

    def _sync_cursor_state(self):
        by_id = {p["id"]: p for p in self.panes}
        self.state.mv_linked_cursor_text = self._fmt_xyz(self.linked_xyz)
        for i in range(MAX_PANES):
            p = by_id.get(i)
            if p is not None:
                self.state[f"mv_pane_u_{i}"] = float(p.get("u", 0.5))
                self.state[f"mv_pane_v_{i}"] = float(p.get("v", 0.5))
                self.state[f"mv_pane_cursor_{i}"] = str(p.get("cursor_text") or self._fmt_xyz(self.linked_xyz))

    def _sync_pane_state(self):
        by_id = {p["id"]: p for p in self.panes}
        self.state.mv_panes = deepcopy(self.panes)
        self.state.dirty("mv_panes")
        self.state.mv_linked_cursor_text = self._fmt_xyz(self.linked_xyz)
        for i in range(MAX_PANES):
            p = by_id.get(i)
            self.state[f"mv_pane_active_{i}"] = p is not None
            if p is not None:
                self.state[f"mv_pane_mode_{i}"] = p["mode"]
                self.state[f"mv_pane_linked_{i}"] = bool(p["linked"])
                self.state[f"mv_pane_u_{i}"] = float(p.get("u", 0.5))
                self.state[f"mv_pane_v_{i}"] = float(p.get("v", 0.5))
                self.state[f"mv_pane_cursor_{i}"] = str(p.get("cursor_text") or self._fmt_xyz(self.linked_xyz))

    def _pane(self, pane_id):
        pid = int(pane_id)
        return next((p for p in self.panes if p["id"] == pid), None)

    def _pane_cursor(self, pane):
        if pane["linked"]:
            return self.linked_xyz
        return self._pane_cursors.get(pane["id"], self.linked_xyz)

    def _renderer_for_pane(self, pane):
        wb = self.wb
        if wb.case.reference_image is None:
            return None
        modality = pane.get("modality") or self._default_modality()
        overlays = tuple(sorted(pane.get("overlays") or ()))
        space = pane.get("space") or NATIVE_SPACE
        low_s = str(pane.get("window_low") or "").strip()
        high_s = str(pane.get("window_high") or "").strip()
        window = None
        if low_s and high_s:
            try:
                low_v, high_v = float(low_s), float(high_s)
                if np.isfinite(low_v) and np.isfinite(high_v) and low_v < high_v:
                    window = (low_v, high_v)
            except ValueError:
                window = None
        method = getattr(wb.case, "active_vascular_method", None)
        use_live_tumor = (
            self._tumor_editor is not None
            and space == NATIVE_SPACE
            and ("tumor" in overlays or wb.case.assets is None)
        )
        static_overlays = tuple(o for o in overlays if o != "tumor") if use_live_tumor else overlays
        rev = self._tumor_edit_rev if (use_live_tumor and wb.case.assets is None) else 0
        key = (id(wb.case), space, modality, static_overlays, window, method, use_live_tumor, rev)
        cached = self._renderer_cache.get(key)
        if cached is not None:
            return cached
        if wb.case.assets is not None:
            renderer = build_asset_slice_renderer(
                wb.case, modality=modality, overlay_ids=static_overlays, window=window, space=space,
            )
        else:
            renderer = build_slice_renderer(wb.case)
        if len(self._renderer_cache) > 16:
            self._renderer_cache.clear()
        self._renderer_cache[key] = renderer
        return renderer

    def _render_2d_panes(self, panes, *, force=False):
        """Batch linked 2D panes sharing the same SliceRenderer so each changed plane is rendered at most once."""
        groups = {}
        dynamic_by_key = {}
        brush_active = str(self.state.mv_brush_tool or "navigate") in ("paint", "erase")
        for pane in panes:
            renderer = self._renderer_for_pane(pane)
            if renderer is None:
                continue
            xyz = self._pane_cursor(pane)
            if xyz is None:
                continue
            space = pane.get("space") or NATIVE_SPACE
            query_xyz = xyz
            if space != NATIVE_SPACE and self.wb.case.assets is not None:
                mapped = transform_view_points(self.wb.case, [xyz], space)
                if mapped and mapped[0] is not None:
                    query_xyz = mapped[0]
            overlays = tuple(pane.get("overlays") or ())
            show_live_tumor = (
                self._tumor_editor is not None
                and space == NATIVE_SPACE
                and self.wb.case.assets is not None
                and "tumor" in overlays
            )
            dyn_key = (space, show_live_tumor, self._tumor_edit_rev if show_live_tumor else 0)
            if dyn_key not in dynamic_by_key:
                dyn = list(self.wb._dynamic_slice_masks(space)) if space == NATIVE_SPACE else []
                if show_live_tumor:
                    dyn.append(("病灶掩膜", self._tumor_editor.mask, (235, 175, 110)))
                dyn_tuple = tuple(dyn)
                mask_sig = tuple((lbl, id(mask), color) for lbl, mask, color in dyn_tuple)
                dynamic_by_key[dyn_key] = (dyn_tuple, mask_sig)
            dyn, mask_sig = dynamic_by_key[dyn_key]
            filled = ("病灶掩膜",) if (brush_active and space == NATIVE_SPACE) else ()
            prev = None if force else self._pane_2d_last.get(pane["id"])
            prev_xyz = (
                prev[3]
                if (prev is not None and prev[0] == id(renderer) and prev[1] == mask_sig and prev[2] == filled)
                else None
            )
            # Group panes with identical renderer, query point, dynamic masks, filled style, and previous point
            gkey = (id(renderer), space, tuple(float(c) for c in query_xyz), mask_sig, filled, prev_xyz)
            groups.setdefault(gkey, (renderer, query_xyz, dyn, mask_sig, filled, prev_xyz, []))[6].append((pane, xyz))

        for renderer, query_xyz, dyn, mask_sig, filled, prev_xyz, items in groups.values():
            slices = renderer.render_view(
                query_xyz, dynamic_masks=dyn, previous_point=prev_xyz, filled_labels=filled,
            )
            by_label = {label: (png, u, v) for label, png, u, v in slices}
            q_tuple = tuple(float(c) for c in query_xyz)
            for pane, xyz in items:
                target_label = PLANE_MODE_TO_LABEL.get(pane["mode"], "轴向")
                entry = by_label.get(target_label)
                if entry is None:
                    continue
                png, u, v = entry
                if png is not None:
                    self.state[f"mv_img_{pane['id']}"] = _png_data_url(png)
                pane["u"] = float(u)
                pane["v"] = float(v)
                pane["cursor_text"] = self._fmt_xyz(xyz)
                try:
                    ext_w, ext_h = renderer.plane_extent_mm(target_label)
                    self.state[f"mv_pane_ext_w_{pane['id']}"] = float(ext_w)
                    self.state[f"mv_pane_ext_h_{pane['id']}"] = float(ext_h)
                except ValueError:
                    pass
                self._pane_2d_last[pane["id"]] = (id(renderer), mask_sig, filled, q_tuple)

    def _render_2d_pane(self, pane, *, force=True):
        self._render_2d_panes([pane], force=force)

    def _render_3d_pane(self, pane, *, update_view=True):
        scene = self.scenes[pane["id"]]
        xyz = self._pane_cursor(pane)
        pane["cursor_text"] = self._fmt_xyz(xyz)
        scene.ensure_populated(pane, xyz)
        if update_view and scene.view is not None:
            scene.view.update()

    def _render_3d_cursor_only(self, pane, *, update_view=True):
        """Fast path for cursor/2D-scrubbing updates: move the cursor sphere without rebuilding layers or electrode meshes."""
        scene = self.scenes[pane["id"]]
        if not scene.populated:
            self._render_3d_pane(pane, update_view=update_view)
            return
        xyz = self._pane_cursor(pane)
        pane["cursor_text"] = self._fmt_xyz(xyz)
        show_cursor = bool(pane.get("show_cursor", True))
        scene.sync_cursor(xyz, visible=show_cursor)
        has_t1 = bool(pane.get("t1_slice_0") or pane.get("t1_slice_1") or pane.get("t1_slice_2"))
        if has_t1:
            scene.sync_t1_slices(pane, xyz)
        if update_view and scene.view is not None and (show_cursor or has_t1):
            scene.view.update()

    def _render_pane(self, pane, *, update_view=True):
        if pane["mode"] == "3d":
            self._render_3d_pane(pane, update_view=update_view)
        else:
            self._render_2d_pane(pane)

    def init_multiview(self):
        self.activated = True
        self._pane_2d_last.clear()
        panes_2d = [p for p in self.panes if p["mode"] != "3d"]
        for pane in self.panes:
            if pane["mode"] == "3d":
                self._render_3d_pane(pane, update_view=True)
        if panes_2d:
            self._render_2d_panes(panes_2d, force=True)
        self._sync_pane_state()

    def on_placement_updated(self, *, preview_throttle=False):
        if not self.activated:
            return
        if preview_throttle:
            now = time.monotonic()
            if now - self._last_preview_sync < 0.085:
                return
            self._last_preview_sync = now
        for pane in self.panes:
            if pane["mode"] == "3d" and self.scenes[pane["id"]].populated:
                self.scenes[pane["id"]].sync_electrodes(show=bool(pane.get("show_electrodes", True)))
                if self.scenes[pane["id"]].view is not None:
                    self.scenes[pane["id"]].view.update()

    def on_parcellation_updated(self, *, enabled=None):
        if enabled is not None:
            for pane in self.panes:
                pane["show_parcellation"] = bool(enabled)
        if not self.activated:
            self._sync_pane_state()
            return
        for pane in self.panes:
            if pane["mode"] == "3d" and self.scenes[pane["id"]].populated:
                self._render_3d_pane(pane, update_view=True)
        self._sync_pane_state()

    def on_layers_updated(self, *, added_layer_ids=(), replaced_ids=None, invalidate_2d=False):
        """Real-time sync when main workbench changes vascular threshold/mode/depth, layer color/opacity, T1, or envelopes."""
        active_ids = set(self.wb.scene.layers.keys())
        vol_ids = set(self.wb.scene.volume_layers.keys())
        added = tuple(added_layer_ids or ())
        replaced = dict(replaced_ids or {})

        for pane in self.panes:
            vis = list(pane.get("visible_layers") or ())
            wires = list(pane.get("wireframe_layers") or ())
            opacities = dict(pane.get("layer_opacities") or {})
            for old_id, new_id in replaced.items():
                if old_id in vis:
                    vis = [new_id if x == old_id else x for x in vis]
                if old_id in wires:
                    wires = [new_id if x == old_id else x for x in wires]
                if old_id in opacities:
                    opacities[new_id] = opacities.pop(old_id)
            for lid in added:
                if lid in active_ids and lid not in vis:
                    vis.append(lid)
            # Prune removed layers and strip wireframe from volume layers
            pane["visible_layers"] = [lid for lid in dict.fromkeys(vis) if lid in active_ids]
            pane["wireframe_layers"] = [
                lid for lid in dict.fromkeys(wires) if lid in active_ids and lid not in vol_ids
            ]
            pane["layer_opacities"] = {
                lid: val for lid, val in opacities.items() if lid in active_ids
            }

        if invalidate_2d:
            self._renderer_cache.clear()
            self._pane_2d_last.clear()

        if not self.activated:
            self._sync_pane_state()
            return

        panes_2d = []
        for pane in self.panes:
            if pane["mode"] == "3d":
                if self.scenes[pane["id"]].populated:
                    self._render_3d_pane(pane, update_view=True)
            elif invalidate_2d:
                panes_2d.append(pane)
        if panes_2d:
            self._render_2d_panes(panes_2d, force=True)
        self._sync_pane_state()

    def add_pane(self, mode="3d"):
        if len(self.panes) >= MAX_PANES:
            self.state.mv_status = f"最多同时平铺 {MAX_PANES} 个视图窗口。"
            return
        used = {p["id"] for p in self.panes}
        next_id = next(i for i in range(MAX_PANES) if i not in used)
        if mode != "3d" and self.wb.case.reference_image is None:
            mode = "3d"
        pane = self._make_pane(next_id, mode, linked=True)
        self._pane_cursors[next_id] = self.linked_xyz
        self.panes.append(pane)
        self.activated = True
        self._render_pane(pane, update_view=True)
        self._sync_pane_state()
        self.state.mv_status = f"已新增窗口 #{next_id + 1}（{PLANE_MODE_TITLES.get(mode, mode)}）。"

    def remove_pane(self, pane_id):
        if len(self.panes) <= 1:
            self.state.mv_status = "至少保留 1 个预览窗口。"
            return
        pid = int(pane_id)
        self.panes = [p for p in self.panes if p["id"] != pid]
        self._pane_2d_last.pop(pid, None)
        self._sync_pane_state()
        self.state.mv_status = f"已关闭窗口 #{pid + 1}。"

    def apply_preset(self, preset):
        has_2d = self.wb.case.reference_image is not None
        if preset == "six":
            self.panes = self._build_six_pane_layout()
        else:
            if preset == "quad" and has_2d:
                modes = ("3d", "sagittal", "coronal", "axial")
            elif preset == "dual3d":
                modes = ("3d", "3d")
            else:
                modes = ("3d",)
            self.panes = []
            for idx, mode in enumerate(modes):
                pane = self._make_pane(idx, mode, linked=True)
                self._pane_cursors[idx] = self.linked_xyz
                self.panes.append(pane)
        self.activated = True
        self._pane_2d_last.clear()
        panes_2d = [p for p in self.panes if p["mode"] != "3d"]
        for pane in self.panes:
            if pane["mode"] == "3d":
                self._render_3d_pane(pane, update_view=True)
        if panes_2d:
            self._render_2d_panes(panes_2d, force=True)
        self._sync_pane_state()
        self.state.mv_status = f"已切换至 {len(self.panes)} 窗口布局。"

    def set_pane_mode(self, pane_id, mode):
        pane = self._pane(pane_id)
        if pane is None or mode not in PLANE_MODE_TITLES:
            return
        if mode != "3d" and self.wb.case.reference_image is None:
            self.state.mv_status = "当前病例缺少三维参考 MRI，无法切换为 2D 切面。"
            return
        pane["mode"] = mode
        self._pane_2d_last.pop(pane["id"], None)
        self.activated = True
        self._render_pane(pane, update_view=True)
        self._sync_pane_state()

    def toggle_pane_link(self, pane_id):
        pane = self._pane(pane_id)
        if pane is None:
            return
        pane["linked"] = not pane["linked"]
        if pane["linked"]:
            self._pane_cursors[pane["id"]] = self.linked_xyz
            self._render_pane(pane, update_view=True)
            self.state.mv_status = f"窗口 #{pane['id'] + 1} 已开启联动同步。"
        else:
            self._pane_cursors[pane["id"]] = self.linked_xyz
            self.state.mv_status = f"窗口 #{pane['id'] + 1} 已切换为独立视角。"
        self._sync_pane_state()

    def toggle_pane_layer(self, pane_id, layer_id, visible):
        pane = self._pane(pane_id)
        if pane is None:
            return
        layers = list(pane.get("visible_layers") or ())
        if bool(visible):
            if layer_id not in layers:
                layers.append(layer_id)
        else:
            layers = [item for item in layers if item != layer_id]
        pane["visible_layers"] = layers
        if pane["mode"] == "3d":
            self._render_3d_pane(pane, update_view=True)
        self._sync_pane_state()

    def toggle_pane_layer_wireframe(self, pane_id, layer_id):
        pane = self._pane(pane_id)
        if pane is None or layer_id in self.wb.scene.volume_layers:
            return
        wires = list(pane.get("wireframe_layers") or ())
        if layer_id in wires:
            wires = [item for item in wires if item != layer_id]
        else:
            wires.append(layer_id)
        pane["wireframe_layers"] = wires
        if pane["mode"] == "3d":
            self._render_3d_pane(pane, update_view=True)
        self._sync_pane_state()

    def set_pane_layer_opacity(self, pane_id, layer_id, opacity):
        pane = self._pane(pane_id)
        if pane is None or not layer_id:
            return
        try:
            value = round(min(1.0, max(0.0, float(opacity))), 2)
        except (TypeError, ValueError):
            return
        pane.setdefault("layer_opacities", {})[str(layer_id)] = value
        if pane["mode"] == "3d":
            scene = self.scenes[pane["id"]]
            if scene.populated and scene.set_layer_opacity(str(layer_id), value):
                if scene.view is not None:
                    scene.view.update()
            else:
                self._render_3d_pane(pane, update_view=True)
        self._sync_pane_state()

    def set_pane_option(self, pane_id, key, value):
        pane = self._pane(pane_id)
        if pane is None:
            return
        allowed = {
            "show_parcellation", "show_electrodes", "show_cursor",
            "t1_slice_0", "t1_slice_1", "t1_slice_2", "t1_slice_opacity",
            "modality", "space", "window_low", "window_high",
        }
        if key not in allowed:
            return
        if key == "t1_slice_opacity":
            try:
                value = min(1.0, max(0.15, float(value)))
            except (TypeError, ValueError):
                return
        elif key in ("show_parcellation", "show_electrodes", "show_cursor", "t1_slice_0", "t1_slice_1", "t1_slice_2"):
            value = bool(value)
        pane[key] = value
        self._render_pane(pane, update_view=True)
        self._sync_pane_state()

    def toggle_pane_overlay(self, pane_id, overlay_id, enabled):
        pane = self._pane(pane_id)
        if pane is None:
            return
        overlays = list(pane.get("overlays") or ())
        if bool(enabled):
            if overlay_id not in overlays:
                overlays.append(overlay_id)
        else:
            overlays = [item for item in overlays if item != overlay_id]
        pane["overlays"] = overlays
        if pane["mode"] != "3d":
            self._render_2d_pane(pane)
        self._sync_pane_state()

    def apply_pane_camera_preset(self, pane_id, preset_id):
        pane = self._pane(pane_id)
        if pane is None or pane["mode"] != "3d":
            return
        scene = self.scenes[pane["id"]]
        scene.ensure_populated(pane, self._pane_cursor(pane))
        focal = scene.apply_camera_preset(preset_id)
        if focal is not None and scene.view is not None:
            scene.view.push_camera(center_of_rotation=focal)
            if pane["linked"]:
                for other in self.panes:
                    if other["id"] != pane["id"] and other["mode"] == "3d" and other["linked"]:
                        oscene = self.scenes[other["id"]]
                        oscene.ensure_populated(other, self._pane_cursor(other))
                        ofocal = oscene.apply_camera_preset(preset_id)
                        if ofocal is not None and oscene.view is not None:
                            oscene.view.push_camera(center_of_rotation=ofocal)

    def _propagate_cursor(self, source_pane, new_xyz, *, dragging=False):
        xyz = tuple(float(v) for v in new_xyz)
        self._pane_cursors[source_pane["id"]] = xyz
        if source_pane["linked"]:
            self.linked_xyz = xyz
            targets = [p for p in self.panes if p["linked"]]
            for pane in targets:
                self._pane_cursors[pane["id"]] = xyz
        else:
            targets = [source_pane]

        panes_2d = [p for p in targets if p["mode"] != "3d"]
        panes_3d = [p for p in targets if p["mode"] == "3d"]

        if panes_2d:
            self._render_2d_panes(panes_2d, force=False)

        update_3d_view = True
        if dragging:
            now = time.monotonic()
            if now - self._last_3d_cursor_sync < 0.11:
                update_3d_view = False
            else:
                self._last_3d_cursor_sync = now
        else:
            self._last_3d_cursor_sync = time.monotonic()

        for pane in panes_3d:
            self._render_3d_cursor_only(pane, update_view=update_3d_view)

        if dragging:
            self._sync_cursor_state()
        else:
            self._sync_pane_state()

    def click_2d(self, pane_id, u, v, dragging=False):
        pane = self._pane(pane_id)
        if pane is None or pane["mode"] == "3d":
            return
        renderer = self._renderer_for_pane(pane)
        if renderer is None:
            return
        label = PLANE_MODE_TO_LABEL.get(pane["mode"], "轴向")
        anchor = self._pane_cursor(pane)
        space = pane.get("space") or NATIVE_SPACE
        query_anchor = anchor
        if space != NATIVE_SPACE and self.wb.case.assets is not None:
            mapped = transform_view_points(self.wb.case, [anchor], space)
            if mapped and mapped[0] is not None:
                query_anchor = mapped[0]
        try:
            u_clamped = min(max(float(u), 0.0), 1.0)
            v_clamped = min(max(float(v), 0.0), 1.0)
            next_xyz = renderer.point_from_slice(label, query_anchor, u_clamped, v_clamped)
            if space != NATIVE_SPACE and self.wb.case.assets is not None:
                pane["u"] = u_clamped
                pane["v"] = v_clamped
                self._render_2d_pane(pane, force=False)
                self._sync_cursor_state() if dragging else self._sync_pane_state()
                return
        except ValueError as exc:
            self.state.mv_status = f"切片定位失败：{exc}"
            return
        self._propagate_cursor(pane, next_xyz, dragging=bool(dragging))

    def wheel_2d(self, pane_id, delta):
        pane = self._pane(pane_id)
        if pane is None or pane["mode"] == "3d":
            return
        renderer = self._renderer_for_pane(pane)
        if renderer is None:
            return
        raw = int(delta)
        if raw == 0:
            return
        step = max(-10, min(10, raw))
        ortho_label, du, dv = WHEEL_STEP_ORTHO.get(pane["mode"], ("矢状", 0, -1))
        anchor = self._pane_cursor(pane)
        try:
            next_xyz = renderer.step_on_slice(ortho_label, anchor, du * step, dv * step)
        except ValueError:
            return
        self._propagate_cursor(pane, next_xyz, dragging=False)

    def click_3d(self, pane_id, event):
        pane = self._pane(pane_id)
        if pane is None or pane["mode"] != "3d" or not isinstance(event, dict):
            return
        world = event.get("worldPosition")
        if not world or len(world) != 3:
            return
        try:
            pt = np.asarray(world, dtype=float)
            if not np.isfinite(pt).all():
                return
        except (TypeError, ValueError):
            return
        scene = self.scenes[pane["id"]]
        rid = event.get("remoteId")
        layer_id = scene.pick_names.get(rid)
        if layer_id is not None:
            src_mesh = self.wb.scene.pick_layers.get(layer_id)
            if src_mesh is None and layer_id in self.wb.cortical_layers:
                src_mesh = self.wb.cortical_layers[layer_id].mesh
            if src_mesh is not None and src_mesh.n_cells > 0:
                _, snapped = src_mesh.find_closest_cell(pt, return_closest_point=True)
                pt = np.asarray(snapped, dtype=float)
        self._propagate_cursor(pane, tuple(float(v) for v in pt))
        self.state.mv_status = f"3D 定位点：{self._fmt_xyz(pt)}（已同步所有联动窗口）。"

    def focus_selected_contact(self):
        contact = self.wb.placement.contact(self.wb.placement.selected)
        if contact.xyz_mm is None:
            self.state.mv_status = f"当前触点 {contact.name} 尚未定位。"
            return
        xyz = tuple(float(v) for v in contact.xyz_mm)
        self.linked_xyz = xyz
        linked = [p for p in self.panes if p["linked"]]
        for pane in linked:
            self._pane_cursors[pane["id"]] = xyz
        panes_2d = [p for p in linked if p["mode"] != "3d"]
        if panes_2d:
            self._render_2d_panes(panes_2d, force=False)
        for pane in linked:
            if pane["mode"] == "3d":
                self._render_3d_cursor_only(pane, update_view=True)
        self._sync_pane_state()
        self.state.mv_status = f"已聚焦当前触点 {contact.name}（{self._fmt_xyz(xyz)}）。"

    def sync_electrodes_now(self):
        self.activated = True
        self._pane_2d_last.clear()
        panes_2d = [p for p in self.panes if p["mode"] != "3d"]
        for pane in self.panes:
            if pane["mode"] == "3d":
                self._render_3d_pane(pane, update_view=True)
        if panes_2d:
            self._render_2d_panes(panes_2d, force=True)
        self._sync_pane_state()
        self.state.mv_status = "已同步主工作台最新电极与图层状态。"

    # ── Interactive 2D/3D Tumor Mask Brush Editor ────────────────────────────

    def _ensure_tumor_editor(self):
        if self._tumor_editor is None:
            self._tumor_editor = create_tumor_mask_editor(self.wb.case)
        return self._tumor_editor

    def _sync_tumor_status(self, info=None):
        if info is None and self._tumor_editor is not None:
            info = self._tumor_editor.status()
        if not info:
            return
        self.state.update({
            "mv_tumor_available": bool(info.get("available", True)),
            "mv_tumor_can_save": bool(info.get("can_save", False)),
            "mv_tumor_has_brain": bool(info.get("has_brain_mask", False)),
            "mv_tumor_has_backup": bool(info.get("has_auto_backup", False)),
            "mv_tumor_dirty": bool(info.get("dirty", False)),
            "mv_tumor_can_undo": bool(info.get("can_undo", False)),
            "mv_tumor_can_redo": bool(info.get("can_redo", False)),
            "mv_tumor_voxels": int(info.get("voxels", 0)),
            "mv_tumor_volume_ml": round(float(info.get("volume_ml", 0.0)), 2),
        })

    def _refresh_all_2d_after_tumor_edit(self):
        self._tumor_edit_rev += 1
        self._pane_2d_last.clear()
        panes_2d = [p for p in self.panes if p["mode"] != "3d"]
        if panes_2d:
            self._render_2d_panes(panes_2d, force=True)
        self._sync_cursor_state()

    def _schedule_tumor_mesh_sync(self, *, delay_s=0.25):
        editor = self._tumor_editor
        if editor is None:
            return
        self._tumor_mesh_gen += 1
        gen = self._tumor_mesh_gen
        if self._tumor_mesh_task is not None and not self._tumor_mesh_task.done():
            self._tumor_mesh_task.cancel()
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            # Synchronous test context: update immediately
            updated = editor.updated_case(self.wb.case)
            mesh = editor.build_tumor_mesh()
            self.wb.apply_edited_tumor(updated, mesh, invalidate_mni=False)
            return

        async def _worker():
            try:
                if delay_s > 0:
                    await asyncio.sleep(delay_s)
                if gen != self._tumor_mesh_gen:
                    return
                mesh = await asyncio.to_thread(editor.build_tumor_mesh)
                if gen != self._tumor_mesh_gen:
                    return
                updated = editor.updated_case(self.wb.case)
                self.wb.apply_edited_tumor(updated, mesh, invalidate_mni=False)
                self.state.flush()
            except asyncio.CancelledError:
                return
            except Exception as exc:
                self.state.mv_status = f"刷新三维病灶模型失败：{exc}"
                self.state.flush()

        self._tumor_mesh_task = loop.create_task(_worker())

    def toggle_brush_panel(self):
        if not self.state.mv_has_2d:
            self.state.mv_status = "当前病例缺少三维参考 MRI，无法使用 2D 病灶画笔。"
            return
        opening = not bool(self.state.mv_brush_panel_open)
        if opening:
            try:
                editor = self._ensure_tumor_editor()
                self._sync_tumor_status(editor.status())
            except (ValueError, OSError) as exc:
                self.state.mv_status = f"初始化病灶编辑器失败：{exc}"
                return
            # Make sure tumor overlay is visible on native 2D panes when editing starts
            for pane in self.panes:
                if pane["mode"] != "3d" and (pane.get("space") or NATIVE_SPACE) == NATIVE_SPACE:
                    overlays = list(pane.get("overlays") or ())
                    if "tumor" not in overlays:
                        overlays.append("tumor")
                        pane["overlays"] = overlays
            self.state.mv_brush_panel_open = True
            self.state.mv_brush_tool = "paint"
            self.state.mv_status = "已开启病灶画笔：左键在 2D 切面涂抹/擦除，滚轮翻层，[ / ] 调半径。"
        else:
            self.state.mv_brush_panel_open = False
            self.state.mv_brush_tool = "navigate"
            self.state.mv_status = "已收起病灶修整工具并切回浏览定位模式。"
        self._pane_2d_last.clear()
        panes_2d = [p for p in self.panes if p["mode"] != "3d"]
        if panes_2d:
            self._render_2d_panes(panes_2d, force=True)
        self._sync_pane_state()

    def set_brush_tool(self, tool):
        val = str(tool or "navigate").strip().lower()
        if val not in ("navigate", "paint", "erase", "scissors"):
            return
        if val in ("paint", "erase", "scissors"):
            try:
                editor = self._ensure_tumor_editor()
                self._sync_tumor_status(editor.status())
            except (ValueError, OSError) as exc:
                self.state.mv_status = f"初始化病灶编辑器失败：{exc}"
                return
        prev = str(self.state.mv_brush_tool or "navigate")
        self.state.mv_brush_tool = val
        prev_2d_brush = prev in ("paint", "erase")
        next_2d_brush = val in ("paint", "erase")
        if prev_2d_brush != next_2d_brush:
            self._pane_2d_last.clear()
            panes_2d = [p for p in self.panes if p["mode"] != "3d"]
            if panes_2d:
                self._render_2d_panes(panes_2d, force=True)
        labels = {
            "navigate": "浏览定位模式（可自由旋转 3D 视角与点击定位）",
            "paint": "病灶画笔（补全，用于 2D 切面）",
            "erase": "病灶橡皮擦（擦除，用于 2D 切面）",
            "scissors": "3D 剪刀（仅用于 3D 视图窗格：左键套索/框选裁剪，按 Esc 切回旋转）",
        }
        self.state.mv_status = f"已切换至：{labels[val]}。"

    def set_scissors_op(self, op):
        val = str(op or "erase_inside").strip().lower()
        if val not in ("erase_inside", "erase_outside"):
            return
        self.state.mv_scissors_op = val
        self.state.mv_status = (
            "3D 剪刀模式：裁掉框内区域。" if val == "erase_inside" else "3D 剪刀模式：仅保留框内区域（裁掉框外）。"
        )

    def set_scissors_shape(self, shape):
        val = str(shape or "freeform").strip().lower()
        if val not in ("freeform", "rect"):
            return
        self.state.mv_scissors_shape = val
        self.state.mv_status = "3D 剪刀形状：自由套索。" if val == "freeform" else "3D 剪刀形状：矩形框。"

    def tumor_scissors_3d(self, pane_id, polygon_uv, camera, viewport_size):
        pane = self._pane(pane_id)
        if pane is None or pane["mode"] != "3d":
            self.state.mv_status = "3D 剪刀仅支持在 3D 视图窗格中使用。"
            return
        if str(self.state.mv_brush_tool or "navigate") != "scissors":
            return
        if not isinstance(polygon_uv, (list, tuple)) or len(polygon_uv) < 3:
            return
        if not isinstance(camera, dict):
            self.state.mv_status = "无法获取当前 3D 视图相机参数，请重试。"
            return
        op = str(self.state.mv_scissors_op or "erase_inside")
        try:
            editor = self._ensure_tumor_editor()
            before = editor.status()["voxels"]
            info = editor.apply_scissors_3d(
                polygon_uv,
                camera,
                viewport_size,
                operation=op,
            )
        except (ValueError, OSError) as exc:
            self.state.mv_status = f"3D 剪刀裁剪失败：{exc}"
            return
        removed = before - info["voxels"]
        self._sync_tumor_status(info)
        if removed > 0:
            self._refresh_all_2d_after_tumor_edit()
            self._schedule_tumor_mesh_sync(delay_s=0.0)
            self.state.mv_status = (
                f"3D 剪刀裁剪完成：移除 {removed:,} 体素（当前病灶 {info['volume_ml']:.2f} mL，可 Ctrl+Z 撤销）。"
            )
        else:
            self.state.mv_status = "3D 剪刀框选区域内未命中可裁剪的病灶体素。"

    def set_brush_radius(self, radius):
        try:
            val = round(min(20.0, max(0.5, float(radius))) * 2.0) / 2.0
        except (TypeError, ValueError):
            return
        self.state.mv_brush_radius = val

    def step_brush_radius(self, delta):
        try:
            step = float(delta)
        except (TypeError, ValueError):
            return
        self.set_brush_radius(float(self.state.mv_brush_radius or 4.0) + step)

    def set_brush_3d(self, enabled):
        flag = bool(enabled)
        self.state.mv_brush_3d = flag
        self.state.mv_status = "已切换为 3D 球形笔刷（同时作用于相邻切层）。" if flag else "已切换为 2D 平面笔刷（仅作用于当前切层）。"

    def set_brush_clip_brain(self, enabled):
        flag = bool(enabled)
        self.state.mv_brush_clip_brain = flag
        self.state.mv_status = "已开启脑掩膜内裁剪（防止涂出颅外）。" if flag else "已关闭脑掩膜内裁剪。"

    def tumor_stroke(self, pane_id, points_uv):
        pane = self._pane(pane_id)
        if pane is None or pane["mode"] == "3d":
            return
        tool = str(self.state.mv_brush_tool or "navigate")
        if tool not in ("paint", "erase"):
            return
        space = pane.get("space") or NATIVE_SPACE
        if space != NATIVE_SPACE:
            self.state.mv_status = "MNI 1 mm 为只读预览空间，请切回原始定位空间后再使用画笔。"
            return
        if not isinstance(points_uv, (list, tuple)) or not points_uv:
            return
        try:
            editor = self._ensure_tumor_editor()
            plane_label = PLANE_MODE_TO_LABEL.get(pane["mode"], "轴向")
            anchor = self._pane_cursor(pane)
            info = editor.apply_stroke(
                plane_label,
                anchor,
                points_uv,
                radius_mm=float(self.state.mv_brush_radius or 4.0),
                mode=tool,
                brush_3d=bool(self.state.mv_brush_3d),
                clip_brain=bool(self.state.mv_brush_clip_brain),
            )
        except (ValueError, OSError) as exc:
            self.state.mv_status = f"画笔修整失败：{exc}"
            return
        self._sync_tumor_status(info)
        self._refresh_all_2d_after_tumor_edit()
        self._schedule_tumor_mesh_sync(delay_s=0.25)
        action = "涂抹" if tool == "paint" else "擦除"
        self.state.mv_status = f"已完成{action}（当前病灶 {info['volume_ml']:.2f} mL · {info['voxels']:,} 体素）。"

    def tumor_fill_holes(self):
        try:
            editor = self._ensure_tumor_editor()
            before = editor.status()["voxels"]
            info = editor.fill_holes(fill_3d=True)
        except (ValueError, OSError) as exc:
            self.state.mv_status = f"孔洞填充失败：{exc}"
            return
        added = info["voxels"] - before
        self._sync_tumor_status(info)
        self._refresh_all_2d_after_tumor_edit()
        self._schedule_tumor_mesh_sync(delay_s=0.1)
        self.state.mv_status = (
            f"孔洞填充完成：新增 {added:,} 体素（当前 {info['volume_ml']:.2f} mL）。"
            if added > 0 else "未发现可填充的内部封闭孔洞。"
        )

    def tumor_keep_largest(self):
        try:
            editor = self._ensure_tumor_editor()
            before = editor.status()["voxels"]
            info = editor.keep_largest_component()
        except (ValueError, OSError) as exc:
            self.state.mv_status = f"保留最大连通域失败：{exc}"
            return
        removed = before - info["voxels"]
        self._sync_tumor_status(info)
        self._refresh_all_2d_after_tumor_edit()
        self._schedule_tumor_mesh_sync(delay_s=0.1)
        self.state.mv_status = (
            f"已保留最大连通域：移除 {removed:,} 孤立体素（当前 {info['volume_ml']:.2f} mL）。"
            if removed > 0 else "当前病灶已是单一连通区域，无需清理。"
        )

    def tumor_undo(self):
        if self._tumor_editor is None:
            return
        info = self._tumor_editor.undo()
        self._sync_tumor_status(info)
        self._refresh_all_2d_after_tumor_edit()
        self._schedule_tumor_mesh_sync(delay_s=0.15)
        self.state.mv_status = f"已撤销一步病灶修改（当前 {info['volume_ml']:.2f} mL）。"

    def tumor_redo(self):
        if self._tumor_editor is None:
            return
        info = self._tumor_editor.redo()
        self._sync_tumor_status(info)
        self._refresh_all_2d_after_tumor_edit()
        self._schedule_tumor_mesh_sync(delay_s=0.15)
        self.state.mv_status = f"已重做一步病灶修改（当前 {info['volume_ml']:.2f} mL）。"

    def tumor_restore_auto(self):
        try:
            editor = self._ensure_tumor_editor()
            info = editor.restore_auto()
        except (ValueError, OSError) as exc:
            self.state.mv_status = f"恢复自动分割原版失败：{exc}"
            return
        self._sync_tumor_status(info)
        self._refresh_all_2d_after_tumor_edit()
        self._schedule_tumor_mesh_sync(delay_s=0.1)
        self.state.mv_status = (
            f"已载入自动分割原版（{info['volume_ml']:.2f} mL），如需写回磁盘请点击「保存掩膜」。"
            if info.get("dirty") else f"当前已与磁盘中的自动分割原版一致（{info['volume_ml']:.2f} mL）。"
        )

    async def tumor_save(self):
        if self.state.mv_tumor_busy:
            return
        try:
            editor = self._ensure_tumor_editor()
        except (ValueError, OSError) as exc:
            self.state.mv_status = f"保存失败：{exc}"
            return
        if not editor.can_save:
            self.state.mv_status = "当前病例非病例包清单来源，无法直接写回磁盘（内存中的 3D/2D 预览已更新）。"
            return
        if self._tumor_mesh_task is not None and not self._tumor_mesh_task.done():
            self._tumor_mesh_task.cancel()
        self.state.mv_tumor_busy = True
        self.state.mv_status = "正在原子保存病灶掩膜、备份原版并同步 3D/MNI 资产…"
        self.state.flush()
        try:
            updated_case, info = await asyncio.to_thread(editor.save, self.wb.case)
            mesh = await asyncio.to_thread(editor.build_tumor_mesh)
        except (ValueError, OSError) as exc:
            self.state.mv_tumor_busy = False
            self.state.mv_status = f"保存病灶掩膜失败：{exc}"
            self.state.flush()
            return
        self.state.mv_tumor_busy = False
        self._sync_tumor_status(info)
        self.wb.apply_edited_tumor(updated_case, mesh, invalidate_mni=True)
        self._refresh_all_2d_after_tumor_edit()
        self._sync_pane_state()
        self.state.mv_status = (
            f"已保存病灶掩膜（{info['volume_ml']:.2f} mL · {info['voxels']:,} 体素；原始自动分割已保留为 *.auto.nii.gz）。"
        )
        self.state.flush()


def build_multiview_ui(wb):
    mv = wb.multiview
    wb.server.controller.trigger("ecoloc_mv_init")(mv.init_multiview)
    wb.server.controller.trigger("ecoloc_mv_click_2d")(mv.click_2d)
    wb.server.controller.trigger("ecoloc_mv_wheel_2d")(mv.wheel_2d)
    wb.server.controller.trigger("ecoloc_mv_click_3d")(mv.click_3d)
    wb.server.controller.trigger("ecoloc_mv_toggle_layer")(mv.toggle_pane_layer)
    wb.server.controller.trigger("ecoloc_mv_toggle_wireframe")(mv.toggle_pane_layer_wireframe)
    wb.server.controller.trigger("ecoloc_mv_layer_opacity")(mv.set_pane_layer_opacity)
    wb.server.controller.trigger("ecoloc_mv_toggle_link")(mv.toggle_pane_link)
    wb.server.controller.trigger("ecoloc_mv_toggle_overlay")(mv.toggle_pane_overlay)
    wb.server.controller.trigger("ecoloc_mv_set_option")(mv.set_pane_option)
    wb.server.controller.trigger("ecoloc_mv_camera_preset")(mv.apply_pane_camera_preset)
    wb.server.controller.trigger("ecoloc_mv_tumor_stroke")(mv.tumor_stroke)
    wb.server.controller.trigger("ecoloc_mv_tumor_scissors")(mv.tumor_scissors_3d)
    wb.server.controller.trigger("ecoloc_mv_brush_tool")(mv.set_brush_tool)
    wb.server.controller.trigger("ecoloc_mv_brush_step")(mv.step_brush_radius)
    wb.server.controller.trigger("ecoloc_mv_tumor_undo")(mv.tumor_undo)
    wb.server.controller.trigger("ecoloc_mv_tumor_redo")(mv.tumor_redo)

    with DivLayout(wb.server, template_name="multiview"):
        client.Style(Path(__file__).with_name("workbench.css").read_text(encoding="utf-8"))
        client.Script(
            "(() => {"
            "  let mvSyncingCam = false;"
            "  let mvCamTimer = null;"
            "  let mvDragPane = null;"
            "  const mvGetView = (id, refsA, refsB) => {"
            "    const key = 'mv_view_' + id;"
            "    const a = refsA && refsA[key];"
            "    if (a && typeof a.getCamera === 'function') return a;"
            "    const b = refsB && refsB[key];"
            "    if (b && typeof b.getCamera === 'function') return b;"
            "    if (Array.isArray(a) && a[0] && typeof a[0].getCamera === 'function') return a[0];"
            "    if (Array.isArray(b) && b[0] && typeof b[0].getCamera === 'function') return b[0];"
            "    return null;"
            "  };"
            "  const mvCloneCam = (cam) => {"
            "    if (!cam || !Array.isArray(cam.position) || !Array.isArray(cam.focalPoint)) return null;"
            "    const out = {"
            "      position: cam.position.slice(0, 3),"
            "      focalPoint: cam.focalPoint.slice(0, 3),"
            "      viewUp: Array.isArray(cam.viewUp) ? cam.viewUp.slice(0, 3) : [0, 0, 1],"
            "      parallelProjection: Boolean(cam.parallelProjection),"
            "    };"
            "    if (Number.isFinite(cam.parallelScale)) out.parallelScale = cam.parallelScale;"
            "    if (Number.isFinite(cam.viewAngle)) out.viewAngle = cam.viewAngle;"
            "    if (Array.isArray(cam.centerOfRotation)) out.centerOfRotation = cam.centerOfRotation.slice(0, 3);"
            "    return out;"
            "  };"
            "  const mvReadCam = (view) => {"
            "    try {"
            "      if (!view || typeof view.getCamera !== 'function') return null;"
            "      return mvCloneCam(view.getCamera());"
            "    } catch (_) { return null; }"
            "  };"
            "  const mvWriteCam = (view, cam) => {"
            "    try {"
            "      if (!view || typeof view.setCamera !== 'function' || !cam) return;"
            "      view.setCamera(mvCloneCam(cam));"
            "    } catch (_) {}"
            "  };"
            "  window.__ecolocMvSync3DCameras = (srcId, refsA, refsB, panes) => {"
            "    if (mvSyncingCam || !Array.isArray(panes)) return;"
            "    const srcPane = panes.find((p) => p.id === srcId);"
            "    if (!srcPane || !srcPane.linked || srcPane.mode !== '3d') return;"
            "    const cam = mvReadCam(mvGetView(srcId, refsA, refsB));"
            "    if (!cam) return;"
            "    mvSyncingCam = true;"
            "    try {"
            "      for (const p of panes) {"
            "        if (p.id === srcId || !p.linked || p.mode !== '3d') continue;"
            "        mvWriteCam(mvGetView(p.id, refsA, refsB), cam);"
            "      }"
            "    } finally { mvSyncingCam = false; }"
            "  };"
            "  window.__ecolocMvAlignToLeader = (targetId, refsA, refsB, panes) => {"
            "    if (!Array.isArray(panes)) return;"
            "    setTimeout(() => {"
            "      const leader = panes.find((p) => p.id !== targetId && p.linked && p.mode === '3d');"
            "      if (!leader) return;"
            "      const cam = mvReadCam(mvGetView(leader.id, refsA, refsB));"
            "      if (!cam) return;"
            "      mvSyncingCam = true;"
            "      try { mvWriteCam(mvGetView(targetId, refsA, refsB), cam); }"
            "      finally { mvSyncingCam = false; }"
            "    }, 60);"
            "  };"
            "  window.__ecolocMvScheduleCamSync = (srcId, refsA, refsB, panes) => {"
            "    if (mvSyncingCam || mvCamTimer) return;"
            "    mvCamTimer = requestAnimationFrame(() => {"
            "      mvCamTimer = null;"
            "      window.__ecolocMvSync3DCameras(srcId, refsA, refsB, panes);"
            "    });"
            "  };"
            "  window.__ecolocMv2DContainBox = (img) => {"
            "    if (!img) return null;"
            "    const rect = img.getBoundingClientRect();"
            "    if (!(rect.width > 1 && rect.height > 1)) return null;"
            "    const nw = Number(img.naturalWidth || 0);"
            "    const nh = Number(img.naturalHeight || 0);"
            "    let ox = 0, oy = 0, dw = rect.width, dh = rect.height;"
            "    if (nw > 0 && nh > 0) {"
            "      const scale = Math.min(rect.width / nw, rect.height / nh);"
            "      dw = nw * scale;"
            "      dh = nh * scale;"
            "      ox = (rect.width - dw) / 2;"
            "      oy = (rect.height - dh) / 2;"
            "    }"
            "    return { rect, ox, oy, dw, dh };"
            "  };"
            "  window.__ecolocMvLayout2D = (img) => {"
            "    const box = window.__ecolocMv2DContainBox(img);"
            "    if (!box) return;"
            "    const frame = img.closest ? img.closest('.mv-2d-frame') : img.parentElement;"
            "    const overlay = frame && frame.querySelector ? frame.querySelector('.mv-2d-crosshair-box') : null;"
            "    if (!overlay) return;"
            "    overlay.style.left = box.ox + 'px';"
            "    overlay.style.top = box.oy + 'px';"
            "    overlay.style.width = box.dw + 'px';"
            "    overlay.style.height = box.dh + 'px';"
            "    const canvas = overlay.querySelector ? overlay.querySelector('.mv-2d-paint-canvas') : null;"
            "    if (canvas) {"
            "      const cw = Math.max(1, Math.round(box.dw));"
            "      const ch = Math.max(1, Math.round(box.dh));"
            "      if (canvas.width !== cw || canvas.height !== ch) {"
            "        canvas.width = cw;"
            "        canvas.height = ch;"
            "      }"
            "    }"
            "  };"
            "  const mvRelayoutAll2D = () => {"
            "    document.querySelectorAll('.mv-2d-img').forEach((img) => window.__ecolocMvLayout2D(img));"
            "  };"
            "  window.addEventListener('resize', () => requestAnimationFrame(mvRelayoutAll2D));"
            "  if (typeof ResizeObserver !== 'undefined') {"
            "    const mvRo = new ResizeObserver(() => requestAnimationFrame(mvRelayoutAll2D));"
            "    const attachRo = () => {"
            "      const grid = document.getElementById('mv-grid');"
            "      if (grid) { mvRo.observe(grid); mvRelayoutAll2D(); }"
            "      else setTimeout(attachRo, 120);"
            "    };"
            "    attachRo();"
            "  }"
            "  window.__ecolocMv2DUV = (el, clientX, clientY) => {"
            "    const img = el && el.querySelector ? el.querySelector('.mv-2d-img') : null;"
            "    const box = window.__ecolocMv2DContainBox(img);"
            "    if (!box || !(box.dw > 1 && box.dh > 1)) return null;"
            "    const u = Math.min(1, Math.max(0, (clientX - (box.rect.left + box.ox)) / box.dw));"
            "    const v = Math.min(1, Math.max(0, (clientY - (box.rect.top + box.oy)) / box.dh));"
            "    return [u, v];"
            "  };"
            "  let mv2DInFlight = false;"
            "  let mv2DPending = null;"
            "  let mvWheelInFlight = false;"
            "  let mvWheelPending = null;"
            "  const mvMoveLocalCrosshair = (el, u, v) => {"
            "    const cross = el && el.querySelector ? el.querySelector('.mv-2d-crosshair') : null;"
            "    if (!cross) return;"
            "    cross.style.left = (u * 100) + '%';"
            "    cross.style.top = (v * 100) + '%';"
            "  };"
            "  const mvFlush2D = () => {"
            "    if (mv2DInFlight || !mv2DPending) return;"
            "    const job = mv2DPending;"
            "    mv2DPending = null;"
            "    mv2DInFlight = true;"
            "    const finish = () => { mv2DInFlight = false; if (mv2DPending) mvFlush2D(); };"
            "    try {"
            "      const ret = job.trigger('ecoloc_mv_click_2d', [job.paneId, job.u, job.v, job.dragging]);"
            "      if (ret && typeof ret.then === 'function') ret.then(finish, finish);"
            "      else setTimeout(finish, 24);"
            "    } catch (_) { finish(); }"
            "  };"
            "  const mvEnqueue2D = (paneId, u, v, dragging, triggerFn) => {"
            "    const finalDrag = mv2DPending && !mv2DPending.dragging && mv2DPending.paneId === paneId ? false : dragging;"
            "    mv2DPending = { paneId, u, v, dragging: finalDrag, trigger: triggerFn };"
            "    mvFlush2D();"
            "  };"
            "  const mvFlushWheel = () => {"
            "    if (mvWheelInFlight || !mvWheelPending) return;"
            "    const job = mvWheelPending;"
            "    mvWheelPending = null;"
            "    if (!job.delta) return;"
            "    mvWheelInFlight = true;"
            "    const finish = () => { mvWheelInFlight = false; if (mvWheelPending) mvFlushWheel(); };"
            "    try {"
            "      const ret = job.trigger('ecoloc_mv_wheel_2d', [job.paneId, job.delta]);"
            "      if (ret && typeof ret.then === 'function') ret.then(finish, finish);"
            "      else setTimeout(finish, 24);"
            "    } catch (_) { finish(); }"
            "  };"
            "  let mvBrushStroke = null;"
            "  const mvDrawBrushDot = (ctx, x, y, rx, ry, mode) => {"
            "    ctx.fillStyle = mode === 'erase' ? 'rgba(240, 138, 132, 0.45)' : 'rgba(242, 180, 109, 0.45)';"
            "    ctx.beginPath();"
            "    ctx.ellipse(x, y, Math.max(1.5, rx), Math.max(1.5, ry), 0, 0, Math.PI * 2);"
            "    ctx.fill();"
            "  };"
            "  const mvDrawBrushSeg = (ctx, x0, y0, x1, y1, rx, ry, mode) => {"
            "    const dist = Math.hypot(x1 - x0, y1 - y0);"
            "    const step = Math.max(1.5, Math.min(rx, ry) * 0.45);"
            "    const n = Math.max(1, Math.ceil(dist / step));"
            "    for (let i = 1; i <= n; i++) {"
            "      const t = i / n;"
            "      mvDrawBrushDot(ctx, x0 + (x1 - x0) * t, y0 + (y1 - y0) * t, rx, ry, mode);"
            "    }"
            "  };"
            "  const mvUpdateBrushCursor = (el, clientX, clientY, tool, radiusMm, extW, extH, space) => {"
            "    const cursor = el && el.querySelector ? el.querySelector('.mv-2d-brush-cursor') : null;"
            "    if (!cursor) return null;"
            "    const active = (tool === 'paint' || tool === 'erase') && (!space || space === 'native_space');"
            "    if (!active) { cursor.style.display = 'none'; return null; }"
            "    const img = el.querySelector('.mv-2d-img');"
            "    const box = window.__ecolocMv2DContainBox(img);"
            "    if (!box || !(box.dw > 1 && box.dh > 1)) { cursor.style.display = 'none'; return null; }"
            "    const u = Math.min(1, Math.max(0, (clientX - (box.rect.left + box.ox)) / box.dw));"
            "    const v = Math.min(1, Math.max(0, (clientY - (box.rect.top + box.oy)) / box.dh));"
            "    const ew = Number(extW) > 1 ? Number(extW) : 200;"
            "    const eh = Number(extH) > 1 ? Number(extH) : 200;"
            "    const rad = Math.max(0.5, Number(radiusMm) || 4);"
            "    const rx = (rad / ew) * box.dw;"
            "    const ry = (rad / eh) * box.dh;"
            "    cursor.style.display = 'block';"
            "    cursor.style.left = (u * 100) + '%';"
            "    cursor.style.top = (v * 100) + '%';"
            "    cursor.style.width = Math.max(6, rx * 2) + 'px';"
            "    cursor.style.height = Math.max(6, ry * 2) + 'px';"
            "    cursor.classList.toggle('is-erase', tool === 'erase');"
            "    return { u, v, box, rx, ry };"
            "  };"
            "  window.__ecolocMv2DPointerLeave = (el) => {"
            "    const cursor = el && el.querySelector ? el.querySelector('.mv-2d-brush-cursor') : null;"
            "    if (cursor) cursor.style.display = 'none';"
            "  };"
            "  window.__ecolocMv2DPointerDown = (e, paneId, triggerFn, tool, radiusMm, extW, extH, space) => {"
            "    if (!e || e.button !== 0) return;"
            "    const img = e.currentTarget && e.currentTarget.querySelector ? e.currentTarget.querySelector('.mv-2d-img') : null;"
            "    if (img) window.__ecolocMvLayout2D(img);"
            "    const isBrush = (tool === 'paint' || tool === 'erase') && (!space || space === 'native_space');"
            "    if (isBrush) {"
            "      const info = mvUpdateBrushCursor(e.currentTarget, e.clientX, e.clientY, tool, radiusMm, extW, extH, space);"
            "      if (!info) return;"
            "      e.preventDefault();"
            "      const canvas = e.currentTarget.querySelector('.mv-2d-paint-canvas');"
            "      const ctx = canvas ? canvas.getContext('2d') : null;"
            "      if (ctx) {"
            "        ctx.clearRect(0, 0, canvas.width, canvas.height);"
            "        mvDrawBrushDot(ctx, info.u * canvas.width, info.v * canvas.height, info.rx, info.ry, tool);"
            "      }"
            "      mvBrushStroke = {"
            "        id: paneId, el: e.currentTarget, trigger: triggerFn, mode: tool,"
            "        canvas, ctx, rx: info.rx, ry: info.ry, points: [[info.u, info.v]],"
            "      };"
            "      try { e.currentTarget.setPointerCapture(e.pointerId); } catch (_) {}"
            "      return;"
            "    }"
            "    const uv = window.__ecolocMv2DUV(e.currentTarget, e.clientX, e.clientY);"
            "    if (!uv) return;"
            "    e.preventDefault();"
            "    mvMoveLocalCrosshair(e.currentTarget, uv[0], uv[1]);"
            "    mvDragPane = { id: paneId, el: e.currentTarget, trigger: triggerFn, last: performance.now() };"
            "    try { e.currentTarget.setPointerCapture(e.pointerId); } catch (_) {}"
            "    mvEnqueue2D(paneId, uv[0], uv[1], true, triggerFn);"
            "  };"
            "  window.__ecolocMv2DPointerMove = (e, paneId, triggerFn, tool, radiusMm, extW, extH, space) => {"
            "    const info = mvUpdateBrushCursor(e.currentTarget, e.clientX, e.clientY, tool, radiusMm, extW, extH, space);"
            "    if (mvBrushStroke && mvBrushStroke.id === paneId) {"
            "      const uv = info ? [info.u, info.v] : window.__ecolocMv2DUV(e.currentTarget, e.clientX, e.clientY);"
            "      if (!uv) return;"
            "      const pts = mvBrushStroke.points;"
            "      const last = pts[pts.length - 1];"
            "      if (Math.hypot(uv[0] - last[0], uv[1] - last[1]) < 0.0012) return;"
            "      pts.push(uv);"
            "      if (mvBrushStroke.ctx && mvBrushStroke.canvas) {"
            "        const cw = mvBrushStroke.canvas.width, ch = mvBrushStroke.canvas.height;"
            "        mvDrawBrushSeg(mvBrushStroke.ctx, last[0] * cw, last[1] * ch, uv[0] * cw, uv[1] * ch, mvBrushStroke.rx, mvBrushStroke.ry, mvBrushStroke.mode);"
            "      }"
            "      return;"
            "    }"
            "    if (!mvDragPane || mvDragPane.id !== paneId) return;"
            "    const uv = window.__ecolocMv2DUV(e.currentTarget, e.clientX, e.clientY);"
            "    if (!uv) return;"
            "    mvMoveLocalCrosshair(e.currentTarget, uv[0], uv[1]);"
            "    mvEnqueue2D(paneId, uv[0], uv[1], true, triggerFn);"
            "  };"
            "  window.__ecolocMv2DPointerUp = (e, paneId, triggerFn) => {"
            "    if (mvBrushStroke && mvBrushStroke.id === paneId) {"
            "      const stroke = mvBrushStroke;"
            "      mvBrushStroke = null;"
            "      if (stroke.ctx && stroke.canvas) {"
            "        stroke.ctx.clearRect(0, 0, stroke.canvas.width, stroke.canvas.height);"
            "      }"
            "      if (stroke.points.length) {"
            "        stroke.trigger('ecoloc_mv_tumor_stroke', [paneId, stroke.points]);"
            "      }"
            "      return;"
            "    }"
            "    if (!mvDragPane || mvDragPane.id !== paneId) return;"
            "    const uv = window.__ecolocMv2DUV(e.currentTarget, e.clientX, e.clientY);"
            "    mvDragPane = null;"
            "    if (uv) {"
            "      mvMoveLocalCrosshair(e.currentTarget, uv[0], uv[1]);"
            "      mv2DPending = { paneId, u: uv[0], v: uv[1], dragging: false, trigger: triggerFn };"
            "      mvFlush2D();"
            "    }"
            "  };"
            "  window.__ecolocMvRegisterKeys = (triggerFn) => {"
            "    if (window.__ecolocMvKeysBound) return;"
            "    window.__ecolocMvKeysBound = true;"
            "    window.addEventListener('keydown', (e) => {"
            "      const bar = document.getElementById('mv-brush-bar');"
            "      if (!bar || bar.style.display === 'none') return;"
            "      const tag = (e.target && e.target.tagName || '').toUpperCase();"
            "      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;"
            "      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') {"
            "        e.preventDefault();"
            "        triggerFn(e.shiftKey ? 'ecoloc_mv_tumor_redo' : 'ecoloc_mv_tumor_undo');"
            "      } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'y') {"
            "        e.preventDefault();"
            "        triggerFn('ecoloc_mv_tumor_redo');"
            "      } else if (e.key === '[') {"
            "        e.preventDefault();"
            "        triggerFn('ecoloc_mv_brush_step', [-1.0]);"
            "      } else if (e.key === ']') {"
            "        e.preventDefault();"
            "        triggerFn('ecoloc_mv_brush_step', [1.0]);"
            "      } else if (e.key === 's' || e.key === 'S') {"
            "        if (!e.ctrlKey && !e.metaKey && !e.altKey) {"
            "          e.preventDefault();"
            "          triggerFn('ecoloc_mv_brush_tool', ['scissors']);"
            "        }"
            "      } else if (e.key === 'Escape') {"
            "        triggerFn('ecoloc_mv_brush_tool', ['navigate']);"
            "      }"
            "    });"
            "  };"
            "  let mvScissors = null;"
            "  const mvScissorsRect = (canvas) => {"
            "    const stage = canvas && canvas.parentElement;"
            "    const vtkCanvas = stage && stage.querySelector ? stage.querySelector('canvas:not(.mv-3d-scissors-canvas)') : null;"
            "    return (vtkCanvas || canvas || stage).getBoundingClientRect();"
            "  };"
            "  const mvDrawScissors = (s) => {"
            "    if (!s || !s.ctx || !s.canvas) return;"
            "    const ctx = s.ctx, cw = s.canvas.width, ch = s.canvas.height;"
            "    ctx.clearRect(0, 0, cw, ch);"
            "    const isKeep = s.op === 'erase_outside';"
            "    ctx.strokeStyle = isKeep ? 'rgba(122, 245, 203, 0.96)' : 'rgba(248, 113, 113, 0.96)';"
            "    ctx.fillStyle = isKeep ? 'rgba(122, 245, 203, 0.16)' : 'rgba(248, 113, 113, 0.18)';"
            "    ctx.lineWidth = 2;"
            "    ctx.setLineDash([6, 4]);"
            "    ctx.beginPath();"
            "    if (s.shape === 'rect') {"
            "      const p0 = s.px[0], p1 = s.px[s.px.length - 1];"
            "      const x = Math.min(p0[0], p1[0]), y = Math.min(p0[1], p1[1]);"
            "      const w = Math.abs(p1[0] - p0[0]), h = Math.abs(p1[1] - p0[1]);"
            "      ctx.rect(x, y, w, h);"
            "      ctx.fill();"
            "      ctx.stroke();"
            "    } else if (s.px.length >= 2) {"
            "      ctx.moveTo(s.px[0][0], s.px[0][1]);"
            "      for (let i = 1; i < s.px.length; i++) ctx.lineTo(s.px[i][0], s.px[i][1]);"
            "      ctx.closePath();"
            "      ctx.fill();"
            "      ctx.stroke();"
            "    }"
            "    ctx.setLineDash([]);"
            "  };"
            "  window.__ecolocMv3DScissorsDown = (e, paneId, refsA, refsB, triggerFn, op, shape) => {"
            "    if (!e || e.button !== 0) return;"
            "    const canvas = e.currentTarget;"
            "    const rect = mvScissorsRect(canvas);"
            "    if (!rect || !(rect.width > 4 && rect.height > 4)) return;"
            "    e.preventDefault();"
            "    const cw = Math.max(1, Math.round(rect.width));"
            "    const ch = Math.max(1, Math.round(rect.height));"
            "    if (canvas.width !== cw || canvas.height !== ch) { canvas.width = cw; canvas.height = ch; }"
            "    const x = e.clientX - rect.left;"
            "    const y = e.clientY - rect.top;"
            "    const u = x / rect.width;"
            "    const v = y / rect.height;"
            "    mvScissors = {"
            "      id: paneId, canvas, ctx: canvas.getContext('2d'), rect, refsA, refsB,"
            "      trigger: triggerFn, op: op || 'erase_inside', shape: shape || 'freeform',"
            "      px: [[x, y]], uv: [[u, v]],"
            "    };"
            "    mvDrawScissors(mvScissors);"
            "    try { canvas.setPointerCapture(e.pointerId); } catch (_) {}"
            "  };"
            "  window.__ecolocMv3DScissorsMove = (e, paneId) => {"
            "    if (!mvScissors || mvScissors.id !== paneId || !e) return;"
            "    e.preventDefault();"
            "    const rect = mvScissors.rect;"
            "    const x = e.clientX - rect.left;"
            "    const y = e.clientY - rect.top;"
            "    const u = x / rect.width;"
            "    const v = y / rect.height;"
            "    if (mvScissors.shape === 'rect') {"
            "      mvScissors.px = [mvScissors.px[0], [x, y]];"
            "      mvScissors.uv = [mvScissors.uv[0], [u, v]];"
            "    } else {"
            "      const last = mvScissors.px[mvScissors.px.length - 1];"
            "      if (Math.hypot(x - last[0], y - last[1]) < 3) return;"
            "      mvScissors.px.push([x, y]);"
            "      mvScissors.uv.push([u, v]);"
            "    }"
            "    mvDrawScissors(mvScissors);"
            "  };"
            "  window.__ecolocMv3DScissorsCancel = (paneId) => {"
            "    if (!mvScissors || (paneId != null && mvScissors.id !== paneId)) return;"
            "    if (mvScissors.ctx && mvScissors.canvas) {"
            "      mvScissors.ctx.clearRect(0, 0, mvScissors.canvas.width, mvScissors.canvas.height);"
            "    }"
            "    mvScissors = null;"
            "  };"
            "  window.__ecolocMv3DScissorsUp = (e, paneId) => {"
            "    if (!mvScissors || mvScissors.id !== paneId) return;"
            "    const s = mvScissors;"
            "    mvScissors = null;"
            "    if (s.ctx && s.canvas) s.ctx.clearRect(0, 0, s.canvas.width, s.canvas.height);"
            "    let poly = null;"
            "    if (s.shape === 'rect') {"
            "      if (s.px.length >= 2) {"
            "        const dx = Math.abs(s.px[1][0] - s.px[0][0]);"
            "        const dy = Math.abs(s.px[1][1] - s.px[0][1]);"
            "        if (dx >= 4 && dy >= 4) {"
            "          const u0 = s.uv[0][0], v0 = s.uv[0][1], u1 = s.uv[1][0], v1 = s.uv[1][1];"
            "          poly = [[u0, v0], [u1, v0], [u1, v1], [u0, v1]];"
            "        }"
            "      }"
            "    } else if (s.uv.length >= 3) {"
            "      poly = s.uv;"
            "      if (poly.length > 160) {"
            "        const step = poly.length / 160;"
            "        const sampled = [];"
            "        for (let i = 0; i < 160; i++) sampled.push(poly[Math.floor(i * step)]);"
            "        poly = sampled;"
            "      }"
            "    }"
            "    if (!poly) return;"
            "    const cam = mvReadCam(mvGetView(paneId, s.refsA, s.refsB));"
            "    if (!cam) return;"
            "    s.trigger('ecoloc_mv_tumor_scissors', [paneId, poly, cam, [s.rect.width, s.rect.height]]);"
            "  };"
            "  const mvOpacityInFlight = {};"
            "  const mvOpacityPending = {};"
            "  const mvFlushOpacity = (key) => {"
            "    if (mvOpacityInFlight[key] || !mvOpacityPending[key]) return;"
            "    const job = mvOpacityPending[key];"
            "    delete mvOpacityPending[key];"
            "    mvOpacityInFlight[key] = true;"
            "    const finish = () => { mvOpacityInFlight[key] = false; if (mvOpacityPending[key]) mvFlushOpacity(key); };"
            "    try {"
            "      const ret = job.trigger('ecoloc_mv_layer_opacity', [job.paneId, job.layerId, job.val]);"
            "      if (ret && typeof ret.then === 'function') ret.then(finish, finish);"
            "      else setTimeout(finish, 24);"
            "    } catch (_) { finish(); }"
            "  };"
            "  window.__ecolocMvSetOpacity = (e, paneId, layerId, triggerFn) => {"
            "    if (!e || !e.target) return;"
            "    const val = Math.min(1, Math.max(0, Number(e.target.value)));"
            "    if (!Number.isFinite(val)) return;"
            "    const box = e.target.parentElement;"
            "    const badge = box && box.querySelector ? box.querySelector('.mv-opacity-val') : null;"
            "    if (badge) badge.textContent = Math.round(val * 100) + '%';"
            "    const key = paneId + ':' + layerId;"
            "    mvOpacityPending[key] = { paneId, layerId, val, trigger: triggerFn };"
            "    mvFlushOpacity(key);"
            "  };"
            "  window.__ecolocMv2DWheel = (e, paneId, triggerFn) => {"
            "    if (!e) return;"
            "    e.preventDefault();"
            "    const dir = e.deltaY < 0 ? 1 : -1;"
            "    if (mvWheelPending && mvWheelPending.paneId === paneId) {"
            "      mvWheelPending.delta = Math.max(-10, Math.min(10, mvWheelPending.delta + dir));"
            "    } else {"
            "      mvWheelPending = { paneId, delta: dir, trigger: triggerFn };"
            "    }"
            "    mvFlushWheel();"
            "  };"
            "})();"
        )
        with html.Div(classes="mv-app", id="multiview-app"):
            with html.Header(classes="topbar mv-topbar"):
                with html.Div(classes="wordmark"):
                    with html.Span(classes="logo", raw_attrs=['aria-hidden="true"']):
                        for _ in range(4):
                            html.I()
                    html.Span("ECoLoc · 多窗口预览")
                    html.Span(wb.case.label, classes="demo-label")
                    html.Span("联动光标 RAS+ {{ mv_linked_cursor_text }}", classes="summary-chip mono", id="mv-cursor-readout")
                with html.Div(classes="topbar-actions"):
                    html.Button(
                        "+ 添加 3D 窗口", id="mv-add-3d", type="button", classes="primary-soft",
                        disabled=("mv_panes.length >= mv_max_panes",),
                        click=(mv.add_pane, "['3d']"),
                    )
                    if wb.case.reference_image is not None:
                        html.Button(
                            "+ 添加 2D 切面", id="mv-add-2d", type="button", classes="quiet",
                            disabled=("mv_panes.length >= mv_max_panes",),
                            click=(mv.add_pane, "['axial']"),
                        )
                        html.Button(
                            "四视图 (3D+三切面)", id="mv-preset-quad", type="button", classes="quiet",
                            click=(mv.apply_preset, "['quad']"),
                        )
                        html.Button(
                            "{{ mv_tumor_dirty ? '病灶画笔 ●' : '病灶画笔' }}",
                            id="mv-brush-toggle",
                            type="button",
                            classes="quiet",
                            v_bind_class=("mv_brush_panel_open ? 'primary-soft' : ''",),
                            click=mv.toggle_brush_panel,
                            title="开启/收起 2D 切面病灶掩膜修整画笔工具栏",
                        )
                    html.Button(
                        "双 3D 对比", id="mv-preset-dual3d", type="button", classes="quiet",
                        click=(mv.apply_preset, "['dual3d']"),
                    )
                    html.Button(
                        "六视图 (2×3)", id="mv-preset-six", type="button", classes="quiet",
                        click=(mv.apply_preset, "['six']"),
                    )
                    html.Button(
                        "聚焦当前触点", id="mv-focus-contact", type="button", classes="quiet",
                        click=mv.focus_selected_contact,
                    )
                    html.Button(
                        "同步最新电极", id="mv-sync-electrodes", type="button", classes="quiet",
                        click=mv.sync_electrodes_now,
                    )
                    html.A("主工作台", href="/", classes="quiet", id="mv-back-main")

            with html.Div(classes="mv-brush-bar", id="mv-brush-bar", v_show=("mv_brush_panel_open",)):
                with html.Div(classes="mv-brush-group"):
                    with html.Div(classes="mv-tool-seg", raw_attrs=['role="group"', 'aria-label="病灶画笔工具"']):
                        html.Button(
                            "浏览定位",
                            id="mv-tool-navigate",
                            type="button",
                            classes="mv-tool-btn",
                            v_bind_class=("mv_brush_tool === 'navigate' ? 'active' : ''",),
                            click=(mv.set_brush_tool, "['navigate']"),
                        )
                        html.Button(
                            "画笔补全",
                            id="mv-tool-paint",
                            type="button",
                            classes="mv-tool-btn is-paint",
                            v_bind_class=("mv_brush_tool === 'paint' ? 'active' : ''",),
                            click=(mv.set_brush_tool, "['paint']"),
                        )
                        html.Button(
                            "橡皮擦除",
                            id="mv-tool-erase",
                            type="button",
                            classes="mv-tool-btn is-erase",
                            v_bind_class=("mv_brush_tool === 'erase' ? 'active' : ''",),
                            click=(mv.set_brush_tool, "['erase']"),
                        )
                        html.Button(
                            "3D 剪刀",
                            id="mv-tool-scissors",
                            type="button",
                            classes="mv-tool-btn is-scissors",
                            v_bind_class=("mv_brush_tool === 'scissors' ? 'active' : ''",),
                            click=(mv.set_brush_tool, "['scissors']"),
                            title="仅用于 3D 视图窗格：套索或矩形框选裁掉大块病灶掩膜（快捷键 S，按 Esc 切回旋转）",
                        )
                    with html.Div(classes="mv-brush-subopts", v_show=("mv_brush_tool !== 'scissors'",)):
                        with html.Label(classes="mv-brush-radius"):
                            html.Span("半径")
                            html.Input(
                                id="mv-brush-radius-slider",
                                type="range",
                                min=0.5,
                                max=20.0,
                                step=0.5,
                                value=("mv_brush_radius",),
                                input=(mv.set_brush_radius, "[$event.target.value]"),
                                change=(mv.set_brush_radius, "[$event.target.value]"),
                            )
                            html.Span("{{ mv_brush_radius }} mm", classes="mono")
                        with html.Label(
                            classes="mv-brush-toggle",
                            v_bind_class=("mv_brush_3d ? 'active' : ''",),
                            title="开启后画笔以 3D 球形同时修整相邻切层；关闭则仅修整当前 2D 切层",
                        ):
                            html.Input(
                                id="mv-brush-3d-cb",
                                type="checkbox",
                                checked=("mv_brush_3d",),
                                change=(mv.set_brush_3d, "[$event.target.checked]"),
                            )
                            html.Span("3D 球形")
                        with html.Label(
                            classes="mv-brush-toggle",
                            v_if=("mv_tumor_has_brain",),
                            v_bind_class=("mv_brush_clip_brain ? 'active' : ''",),
                            title="涂抹时限制在脑掩膜内，避免涂出颅外",
                        ):
                            html.Input(
                                id="mv-brush-clip-cb",
                                type="checkbox",
                                checked=("mv_brush_clip_brain",),
                                change=(mv.set_brush_clip_brain, "[$event.target.checked]"),
                            )
                            html.Span("限脑内")
                    with html.Div(
                        classes="mv-brush-subopts",
                        id="mv-scissors-opts",
                        v_show=("mv_brush_tool === 'scissors'",),
                    ):
                        with html.Div(classes="mv-tool-seg", raw_attrs=['role="group"', 'aria-label="3D 剪刀操作"']):
                            html.Button(
                                "裁掉框内",
                                id="mv-scissors-op-inside",
                                type="button",
                                classes="mv-tool-btn is-erase",
                                v_bind_class=("mv_scissors_op === 'erase_inside' ? 'active' : ''",),
                                click=(mv.set_scissors_op, "['erase_inside']"),
                                title="裁掉框选轮廓内的所有病灶体素",
                            )
                            html.Button(
                                "仅留框内",
                                id="mv-scissors-op-outside",
                                type="button",
                                classes="mv-tool-btn",
                                v_bind_class=("mv_scissors_op === 'erase_outside' ? 'active' : ''",),
                                click=(mv.set_scissors_op, "['erase_outside']"),
                                title="仅保留框选轮廓内的病灶体素，一键裁掉外部杂块",
                            )
                        with html.Div(classes="mv-tool-seg", raw_attrs=['role="group"', 'aria-label="3D 剪刀形状"']):
                            html.Button(
                                "自由套索",
                                id="mv-scissors-shape-freeform",
                                type="button",
                                classes="mv-tool-btn",
                                v_bind_class=("mv_scissors_shape === 'freeform' ? 'active' : ''",),
                                click=(mv.set_scissors_shape, "['freeform']"),
                            )
                            html.Button(
                                "矩形框",
                                id="mv-scissors-shape-rect",
                                type="button",
                                classes="mv-tool-btn",
                                v_bind_class=("mv_scissors_shape === 'rect' ? 'active' : ''",),
                                click=(mv.set_scissors_shape, "['rect']"),
                            )

                with html.Div(classes="mv-brush-group"):
                    html.Button(
                        "孔洞填充",
                        id="mv-tumor-fill-holes",
                        type="button",
                        classes="quiet",
                        disabled=("mv_tumor_busy",),
                        click=mv.tumor_fill_holes,
                        title="填充三维病灶掩膜内部封闭空洞",
                    )
                    html.Button(
                        "最大连通域",
                        id="mv-tumor-keep-largest",
                        type="button",
                        classes="quiet",
                        disabled=("mv_tumor_busy",),
                        click=mv.tumor_keep_largest,
                        title="仅保留体积最大的 26 连通病灶区域，清除孤立噪点",
                    )
                    html.Button(
                        "撤销",
                        id="mv-tumor-undo",
                        type="button",
                        classes="quiet",
                        disabled=("!mv_tumor_can_undo || mv_tumor_busy",),
                        click=mv.tumor_undo,
                    )
                    html.Button(
                        "重做",
                        id="mv-tumor-redo",
                        type="button",
                        classes="quiet",
                        disabled=("!mv_tumor_can_redo || mv_tumor_busy",),
                        click=mv.tumor_redo,
                    )
                    html.Button(
                        "恢复原版",
                        id="mv-tumor-restore",
                        type="button",
                        classes="quiet",
                        disabled=("!mv_tumor_has_backup || mv_tumor_busy",),
                        click=mv.tumor_restore_auto,
                        title="恢复到自动分割原版掩膜（支持撤销）",
                    )
                    html.Span(
                        "病灶 {{ mv_tumor_volume_ml }} mL · {{ mv_tumor_voxels }} 体素",
                        id="mv-tumor-metrics",
                        classes="mv-brush-metrics mono",
                    )
                    html.Button(
                        "{{ mv_tumor_busy ? '保存中…' : (mv_tumor_dirty ? '保存掩膜' : '已保存') }}",
                        id="mv-tumor-save",
                        type="button",
                        classes="primary",
                        disabled=("!mv_tumor_can_save || !mv_tumor_dirty || mv_tumor_busy",),
                        click=mv.tumor_save,
                        title="原子写入病灶掩膜，首次保存自动保留 *.auto.nii.gz 原版备份并同步 3D/MNI",
                    )

            with html.Main(
                classes="mv-grid",
                id="mv-grid",
                v_bind_class=("'mv-count-' + mv_panes.length",),
            ):
                for pid in range(MAX_PANES):
                    pane_expr = f"(mv_panes.find(p => p.id === {pid}) || {{}})"
                    with html.Section(
                        classes="mv-pane panel",
                        id=f"mv-pane-{pid}",
                        v_if=(f"mv_pane_active_{pid}",),
                        v_bind_class=(f"mv_pane_linked_{pid} ? 'is-linked' : 'is-unlinked'",),
                    ):
                        with html.Div(classes="mv-pane-head"):
                            with html.Div(classes="mv-pane-head-left"):
                                html.Span(f"#{pid + 1}", classes="mv-pane-idx mono")
                                with html.Select(
                                    id=f"mv-mode-{pid}",
                                    classes="mv-mode-select",
                                    raw_attrs=[f':value="mv_pane_mode_{pid}"'],
                                    change=(mv.set_pane_mode, f"[{pid}, $event.target.value]"),
                                ):
                                    html.Option("3D 视图", value="3d")
                                    if wb.case.reference_image is not None:
                                        html.Option("2D 矢状 (X)", value="sagittal")
                                        html.Option("2D 冠状 (Y)", value="coronal")
                                        html.Option("2D 轴向 (Z)", value="axial")
                                with html.Details(classes="mv-layer-menu", id=f"mv-layers-{pid}"):
                                    html.Summary("图层设置", classes="mv-layer-trigger")
                                    with html.Div(classes="mv-layer-popover"):
                                        with html.Div(v_if=(f"mv_pane_mode_{pid} === '3d'",), classes="mv-layer-section"):
                                            html.Span("三维图层显示、透明度与线框", classes="mv-popover-title")
                                            layer_op_expr = (
                                                f"(({pane_expr}.layer_opacities && {pane_expr}.layer_opacities[layer.id] != null) "
                                                f"? {pane_expr}.layer_opacities[layer.id] "
                                                f": (layer.opacity != null ? layer.opacity : 1))"
                                            )
                                            with html.Div(classes="mv-layer-list"):
                                                with html.Div(
                                                    v_for="layer in layers",
                                                    key=("layer.id",),
                                                    classes="mv-layer-item",
                                                    v_bind_class=(
                                                        f"({pane_expr}.visible_layers || []).includes(layer.id) ? '' : 'is-hidden-layer'",
                                                    ),
                                                ):
                                                    with html.Label(classes="mv-check-row mv-layer-check"):
                                                        html.Input(
                                                            type="checkbox",
                                                            checked=(f"({pane_expr}.visible_layers || []).includes(layer.id)",),
                                                            raw_attrs=[
                                                                f'@change="trigger(\'ecoloc_mv_toggle_layer\', [{pid}, layer.id, $event.target.checked])"',
                                                            ],
                                                        )
                                                        html.Span("{{ layer.label }}")
                                                    with html.Div(classes="mv-layer-controls"):
                                                        html.Input(
                                                            type="range",
                                                            min=0,
                                                            max=1,
                                                            step=0.05,
                                                            classes="mv-opacity-slider",
                                                            title="独立调整该图层在本窗口的不透明度",
                                                            raw_attrs=[
                                                                f':value="{layer_op_expr}"',
                                                                ':aria-label="layer.label + \' 不透明度\'"',
                                                                f'@input="window.__ecolocMvSetOpacity($event, {pid}, layer.id, trigger)"',
                                                                f'@change="window.__ecolocMvSetOpacity($event, {pid}, layer.id, trigger)"',
                                                            ],
                                                        )
                                                        html.Span(
                                                            f"{{{{ Math.round(({layer_op_expr}) * 100) }}}}%",
                                                            classes="mv-opacity-val mono",
                                                        )
                                                        html.Button(
                                                            "线框",
                                                            type="button",
                                                            v_if=("!layer.is_volume",),
                                                            classes="mv-wire-btn",
                                                            v_bind_class=(
                                                                f"({pane_expr}.wireframe_layers || []).includes(layer.id) ? 'active' : ''",
                                                            ),
                                                            raw_attrs=[
                                                                f':aria-pressed="({pane_expr}.wireframe_layers || []).includes(layer.id)"',
                                                                f'@click.stop="trigger(\'ecoloc_mv_toggle_wireframe\', [{pid}, layer.id])"',
                                                            ],
                                                            title="独立切换该图层在本窗口的线框显示",
                                                        )
                                                        html.Span(
                                                            "连续",
                                                            v_else=True,
                                                            classes="mv-vol-pill",
                                                            title="当前为三维连续体渲染模式",
                                                        )
                                            with html.Div(classes="mv-layer-divider"):
                                                html.Span("叠加与辅助", classes="mv-popover-title")
                                                with html.Label(classes="mv-check-row", v_if=("parcellation_available",)):
                                                    html.Input(
                                                        type="checkbox",
                                                        checked=(f"Boolean({pane_expr}.show_parcellation)",),
                                                        raw_attrs=[
                                                            f'@change="trigger(\'ecoloc_mv_set_option\', [{pid}, \'show_parcellation\', $event.target.checked])"',
                                                        ],
                                                    )
                                                    html.Span("皮层脑区着色 (.annot)")
                                                with html.Label(classes="mv-check-row"):
                                                    html.Input(
                                                        type="checkbox",
                                                        checked=(f"Boolean({pane_expr}.show_electrodes)",),
                                                        raw_attrs=[
                                                            f'@change="trigger(\'ecoloc_mv_set_option\', [{pid}, \'show_electrodes\', $event.target.checked])"',
                                                        ],
                                                    )
                                                    html.Span("ECoG 电极与触点")
                                                with html.Label(classes="mv-check-row"):
                                                    html.Input(
                                                        type="checkbox",
                                                        checked=(f"Boolean({pane_expr}.show_cursor)",),
                                                        raw_attrs=[
                                                            f'@change="trigger(\'ecoloc_mv_set_option\', [{pid}, \'show_cursor\', $event.target.checked])"',
                                                        ],
                                                    )
                                                    html.Span("联动光标小球体")
                                            if wb.has_t1_3d:
                                                with html.Div(classes="mv-layer-divider"):
                                                    html.Span("三维 T1 切面", classes="mv-popover-title")
                                                    with html.Div(classes="mv-t1-row"):
                                                        for axis, axis_lbl in ((0, "矢状 X"), (1, "冠状 Y"), (2, "轴向 Z")):
                                                            with html.Label(classes="mv-check-row"):
                                                                html.Input(
                                                                    type="checkbox",
                                                                    checked=(f"Boolean({pane_expr}.t1_slice_{axis})",),
                                                                    raw_attrs=[
                                                                        f'@change="trigger(\'ecoloc_mv_set_option\', [{pid}, \'t1_slice_{axis}\', $event.target.checked])"',
                                                                    ],
                                                                )
                                                                html.Span(axis_lbl)
                                                    t1_op_expr = f"({pane_expr}.t1_slice_opacity != null ? {pane_expr}.t1_slice_opacity : 0.85)"
                                                    with html.Label(classes="mv-t1-opacity-row"):
                                                        html.Span("切面透明度")
                                                        html.Input(
                                                            type="range",
                                                            min=0.15,
                                                            max=1.0,
                                                            step=0.05,
                                                            classes="mv-opacity-slider",
                                                            raw_attrs=[
                                                                f':value="{t1_op_expr}"',
                                                                'aria-label="三维 T1 切面不透明度"',
                                                                f'@input="trigger(\'ecoloc_mv_set_option\', [{pid}, \'t1_slice_opacity\', Number($event.target.value)])"',
                                                                f'@change="trigger(\'ecoloc_mv_set_option\', [{pid}, \'t1_slice_opacity\', Number($event.target.value)])"',
                                                            ],
                                                        )
                                                        html.Span(
                                                            f"{{{{ Math.round(({t1_op_expr}) * 100) }}}}%",
                                                            classes="mv-opacity-val mono",
                                                        )
                                            with html.Div(classes="mv-layer-divider"):
                                                html.Span("视角快捷预设", classes="mv-popover-title")
                                                with html.Div(classes="mv-cam-row"):
                                                    for preset in CAMERA_PRESETS:
                                                        html.Button(
                                                            preset["code"],
                                                            type="button",
                                                            classes="mv-mini-btn",
                                                            title=preset["name"],
                                                            raw_attrs=[
                                                                f'@click="trigger(\'ecoloc_mv_camera_preset\', [{pid}, \'{preset["id"]}\'])"',
                                                            ],
                                                        )
                                                    html.Button(
                                                        "重置",
                                                        type="button",
                                                        classes="mv-mini-btn",
                                                        raw_attrs=[
                                                            f'@click="trigger(\'ecoloc_mv_camera_preset\', [{pid}, \'reset\'])"',
                                                        ],
                                                    )
                                        with html.Div(v_else=True, classes="mv-layer-section"):
                                            html.Span("二维切面图层", classes="mv-popover-title")
                                            with html.Label(classes="compact-field", v_if=("slice_modalities.length",)):
                                                html.Span("影像模态")
                                                with html.Select(
                                                    raw_attrs=[
                                                        f':value="{pane_expr}.modality || \'reference\'"',
                                                        f'@change="trigger(\'ecoloc_mv_set_option\', [{pid}, \'modality\', $event.target.value])"',
                                                    ],
                                                ):
                                                    html.Option(
                                                        "{{ mod.label }}",
                                                        v_for="mod in slice_modalities",
                                                        key=("mod.id",), value=("mod.id",),
                                                    )
                                            with html.Label(classes="compact-field", v_if=("slice_spaces.length > 1",)):
                                                html.Span("坐标空间")
                                                with html.Select(
                                                    raw_attrs=[
                                                        f':value="{pane_expr}.space || \'native_space\'"',
                                                        f'@change="trigger(\'ecoloc_mv_set_option\', [{pid}, \'space\', $event.target.value])"',
                                                    ],
                                                ):
                                                    html.Option(
                                                        "{{ sp.label }}",
                                                        v_for="sp in slice_spaces",
                                                        key=("sp.id",), value=("sp.id",),
                                                    )
                                            with html.Div(classes="mv-layer-divider", v_if=("slice_overlay_options.length",)):
                                                html.Span("叠加掩膜", classes="mv-popover-title")
                                                with html.Div(classes="mv-layer-list"):
                                                    with html.Label(
                                                        v_for="ov in slice_overlay_options",
                                                        key=("ov.id",),
                                                        classes="mv-check-row",
                                                    ):
                                                        html.Input(
                                                            type="checkbox",
                                                            checked=(f"({pane_expr}.overlays || []).includes(ov.id)",),
                                                            raw_attrs=[
                                                                f'@change="trigger(\'ecoloc_mv_toggle_overlay\', [{pid}, ov.id, $event.target.checked])"',
                                                            ],
                                                        )
                                                        html.Span("{{ ov.label }}")
                            with html.Div(classes="mv-pane-head-right"):
                                html.Button(
                                    f"{{{{ mv_pane_linked_{pid} ? '🔗 联动' : '独立' }}}}",
                                    id=f"mv-link-{pid}",
                                    type="button",
                                    classes="mv-link-btn",
                                    v_bind_class=(f"mv_pane_linked_{pid} ? 'is-linked' : ''",),
                                    raw_attrs=[
                                        f':aria-pressed="mv_pane_linked_{pid}"',
                                        f'@click="(!mv_pane_linked_{pid} && mv_pane_mode_{pid} === \'3d\' && window.__ecolocMvAlignToLeader({pid}, trame.refs, $refs, mv_panes)); trigger(\'ecoloc_mv_toggle_link\', [{pid}])"',
                                    ],
                                    title="开启后与其他已联动窗口同步 3D 视角与 2D↔3D 光标坐标",
                                )
                                html.Button(
                                    "×",
                                    id=f"mv-close-{pid}",
                                    type="button",
                                    classes="mv-close-btn",
                                    v_if=("mv_panes.length > 1",),
                                    title="关闭此窗口",
                                    click=(mv.remove_pane, f"[{pid}]"),
                                )

                        with html.Div(
                            classes="mv-pane-body mv-stage-3d",
                            v_show=(f"mv_pane_mode_{pid} === '3d'",),
                            raw_attrs=[
                                f'@pointermove="$event.buttons && window.__ecolocMvScheduleCamSync({pid}, trame.refs, $refs, mv_panes)"',
                                f'@pointerup="window.__ecolocMvSync3DCameras({pid}, trame.refs, $refs, mv_panes)"',
                                f'@wheel="window.__ecolocMvScheduleCamSync({pid}, trame.refs, $refs, mv_panes)"',
                            ],
                        ):
                            mv.scenes[pid].view = vtk.VtkLocalView(
                                mv.scenes[pid].plotter.render_window,
                                ref=f"mv_view_{pid}",
                                picking_modes=("mv_pick_modes", ["click"]),
                                interactor_events=("mv_interactor_events", ["Animation", "Interaction", "MouseWheel", "EndAnimation"]),
                                Animation=f"window.__ecolocMvScheduleCamSync({pid}, trame.refs, $refs, mv_panes)",
                                Interaction=f"window.__ecolocMvScheduleCamSync({pid}, trame.refs, $refs, mv_panes)",
                                MouseWheel=f"window.__ecolocMvScheduleCamSync({pid}, trame.refs, $refs, mv_panes)",
                                EndAnimation=f"window.__ecolocMvSync3DCameras({pid}, trame.refs, $refs, mv_panes)",
                                click=(mv.click_3d, f"[{pid}, $event]"),
                            )
                            html.Canvas(
                                classes="mv-3d-scissors-canvas",
                                v_show=("mv_brush_tool === 'scissors'",),
                                raw_attrs=[
                                    f'@pointerdown.stop="window.__ecolocMv3DScissorsDown($event, {pid}, trame.refs, $refs, trigger, mv_scissors_op, mv_scissors_shape)"',
                                    f'@pointermove.stop="window.__ecolocMv3DScissorsMove($event, {pid})"',
                                    f'@pointerup.stop="window.__ecolocMv3DScissorsUp($event, {pid})"',
                                    f'@pointercancel.stop="window.__ecolocMv3DScissorsCancel({pid})"',
                                    '@contextmenu.prevent',
                                ],
                            )
                            html.Span(
                                "{{ mv_scissors_op === 'erase_outside' ? '✂ 3D 剪刀 · 仅留框内（左键框选 · Esc 旋转）' : '✂ 3D 剪刀 · 裁掉框内（左键框选 · Esc 旋转）' }}",
                                classes="mv-scissors-hud",
                                v_show=("mv_brush_tool === 'scissors'",),
                            )
                            html.Span(
                                f"{{{{ mv_pane_cursor_{pid} }}}}",
                                classes="mv-pane-hud mono",
                            )
                        with html.Div(
                            classes="mv-pane-body mv-stage-2d",
                            v_show=(f"mv_pane_mode_{pid} !== '3d'",),
                            v_bind_class=(
                                f"((mv_brush_tool === 'paint' || mv_brush_tool === 'erase') && ({pane_expr}.space || 'native_space') === 'native_space') ? 'is-brushing' : ''",
                            ),
                            raw_attrs=[
                                f'@pointerdown="window.__ecolocMv2DPointerDown($event, {pid}, trigger, mv_brush_tool, mv_brush_radius, mv_pane_ext_w_{pid}, mv_pane_ext_h_{pid}, {pane_expr}.space || \'native_space\')"',
                                f'@pointermove="window.__ecolocMv2DPointerMove($event, {pid}, trigger, mv_brush_tool, mv_brush_radius, mv_pane_ext_w_{pid}, mv_pane_ext_h_{pid}, {pane_expr}.space || \'native_space\')"',
                                f'@pointerup="window.__ecolocMv2DPointerUp($event, {pid}, trigger)"',
                                f'@pointercancel="window.__ecolocMv2DPointerUp($event, {pid}, trigger)"',
                                f'@pointerleave="window.__ecolocMv2DPointerLeave($event.currentTarget)"',
                                f'@wheel.prevent="window.__ecolocMv2DWheel($event, {pid}, trigger)"',
                            ],
                        ):
                            with html.Div(classes="mv-2d-frame", v_if=(f"mv_img_{pid}",)):
                                html.Img(
                                    src=(f"mv_img_{pid}",),
                                    alt=f"窗口 {pid + 1} 切面",
                                    classes="mv-2d-img",
                                    draggable="false",
                                    raw_attrs=['@load="window.__ecolocMvLayout2D($event.target)"'],
                                )
                                with html.Div(classes="mv-2d-crosshair-box"):
                                    with html.Div(
                                        classes="mv-2d-crosshair",
                                        style=(
                                            f"{{ left: (mv_pane_u_{pid} * 100) + '%', "
                                            f"top: (mv_pane_v_{pid} * 100) + '%' }}",
                                        ),
                                    ):
                                        html.Span(classes="mv-cross-h")
                                        html.Span(classes="mv-cross-v")
                                    html.Canvas(classes="mv-2d-paint-canvas")
                                    html.Div(classes="mv-2d-brush-cursor")
                            html.Span(
                                f"{{{{ mv_pane_cursor_{pid} }}}}",
                                classes="mv-pane-hud mono",
                            )
                            html.Button(
                                "载入切片预览",
                                type="button",
                                classes="primary-soft mv-init-btn",
                                v_if=(f"!mv_img_{pid}",),
                                click=mv.init_multiview,
                            )

            with html.Footer(classes="statusbar mv-statusbar"):
                with html.Div(classes="status"):
                    html.Span(classes="status-dot", raw_attrs=['aria-hidden="true"'])
                    html.Span("{{ mv_status }}")
                html.Span(
                    "提示：2D 切面支持拖拽十字光标与滚轮翻层；3D 窗口点击皮层表面同步定位 2D 切面。",
                    classes="field-label",
                )
        # Automatically initialize multiview panes and bind brush shortcuts once Vue mounts
        client.ClientTriggers(mounted="trigger('ecoloc_mv_init'); window.__ecolocMvRegisterKeys && window.__ecolocMvRegisterKeys(trigger)")


def build_power_ui(wb):
    """Dedicated new-tab page (`/?ui=power`) for Spatial & Real-Time Power Analysis."""
    from .views import build_analysis_controls, build_replay_controls

    with DivLayout(wb.server, template_name="power"):
        client.Style(Path(__file__).with_name("workbench.css").read_text(encoding="utf-8"))
        with html.Div(classes="power-app", id="power-analysis-app"):
            with html.Header(classes="topbar"):
                with html.Div(classes="wordmark"):
                    with html.Span(classes="logo", raw_attrs=['aria-hidden="true"']):
                        for _ in range(4):
                            html.I()
                    html.Span("ECoLoc · 实时功率分析")
                    html.Span(wb.case.label, classes="demo-label")
                    html.Span(wb.case.case_id + " / {{ active_placement }}", classes="mono header-id")
                with html.Div(classes="topbar-actions"):
                    html.A("多窗口预览 ↗", href="/?ui=multiview", target="_blank", rel="noopener", classes="quiet")
                    html.A("返回主工作台", href="/", classes="primary-soft", id="power-back-main")
            with html.Main(classes="power-shell"):
                with html.Section(classes="panel power-hero-card"):
                    with html.Div(classes="panel-head"):
                        html.H2("空间距离与实时功率分析工作区")
                        html.Span("{{ review_progress }}", classes="summary-chip mono")
                    with html.Div(classes="power-hero-body"):
                        html.P(
                            "本页面为独立的实时功率分析与空间统计标签页（与主工作台电极定位实时共享状态）。"
                            "下方保留现有掩膜距离、频段功率散点与原始信号回放功能，后续可按需求扩展实时频谱与通道流视图。",
                            classes="field-label",
                        )
                with html.Section(classes="panel analysis-panel", raw_attrs=['aria-label="空间与功率分析"']):
                    with html.Div(classes="panel-head"):
                        html.H2("空间距离与频段功率分析")
                    with html.Div(classes="tab-pane"):
                        build_analysis_controls(wb)
                if wb.recording is not None:
                    with html.Section(classes="panel analysis-panel", raw_attrs=['aria-label="原始信号回放"']):
                        with html.Div(classes="panel-head"):
                            html.H2("原始信号回放与频谱窗口")
                        with html.Div(classes="tab-pane"):
                            build_replay_controls(wb)
            with html.Footer(classes="statusbar"):
                with html.Div(classes="status", role="status", v_bind_class=("message_kind",)):
                    html.Span(classes="status-dot", raw_attrs=['aria-hidden="true"'])
                    html.Span("{{ message }}")
                with html.Div(classes="download-area", v_if=("downloads.length",)):
                    html.A("{{ file.name }}", v_for="file in downloads", key=("file.name",),
                           href=("file.url",), download=("file.name",))
