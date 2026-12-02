"""Run the local ECoLoc trame workbench."""

import argparse
import asyncio
from base64 import b64encode
from dataclasses import asdict, replace
import math
from pathlib import Path
import re
from urllib.parse import urlsplit, urlunsplit

import numpy as np
from trame.app import get_server

from ecoloc.backend.analysis import (
    AnalysisConfig, build_fields, export_analysis_table, read_analysis, read_power_table,
    record_analysis, spatial_metrics,
)
from ecoloc.backend.asset_catalog import (
    MNI as MNI_SPACE, NATIVE as NATIVE_SPACE, build_asset_slice_renderer, get_case_assets,
    get_case_preview_point, get_saved_vascular_surface, select_vascular_method,
    transform_view_points,
)
from ecoloc.backend.case import fsaverage_case, load_braintrace, load_manifest, synthetic_case
from ecoloc.backend.placement import Contact, Placement, export_coordinates, export_photo_coordinates
from ecoloc.backend.project import BRAIN_TUMOR_ENVELOPE, Project, ProjectStore, envelope_id
from ecoloc.backend.registration import (
    Landmark, OperativeField, calibration_from_dict, calibration_payload,
    load_photo_calibrations, project_to_surface,
)
from ecoloc.backend.signals import Recording, compute_powers, mapped_interval, read_channel_mapping
from ecoloc.backend.template import ArrayTemplate
from ecoloc.backend.workbench_service import (
    DEFAULT_ENVELOPE, ELECTRODE_PRESETS, build_array_visuals, build_slice_renderer,
    build_t1_3d_surface, build_t1_brain_surface, build_t1_volume_3d,
    build_vascular_3d_surface, build_vascular_continuous_volume,
    build_vascular_search_surface, compute_array_preview, compute_contact_regions,
    compute_overlay_camera, derive_envelope_surface, detect_array_overlaps,
    duplicate_electrode_array, get_parcellation_legend, get_vascular_search_info,
    get_vascular_volume_info, has_t1_brain_surface, has_tumor_placement_surface,
    import_external_coordinates, import_localization_into_project,
    load_surface_annot_file, load_vascular_volume, next_array_prefix,
    place_electrode_array, prepare_parcellated_surface, recolor_parcellated_surface,
    remove_electrode_array, solve_photo_registration, transform_electrode_array,
    update_electrode_array_props, validate_envelope_parameters, validate_signal_window,
)

from .multiview import MultiViewController, build_multiview_ui, build_power_ui
from .scene import (
    PLACEMENT_SURFACE_COLOR, PLACEMENT_SURFACE_OPACITY,
    T1_SURFACE_COLOR, T1_SURFACE_OPACITY,
    VASCULAR_SURFACE_COLOR, VASCULAR_SURFACE_OPACITY, Scene, layer_style,
)
from .views import build_ui


MAX_HISTORY = 80
HEX_COLOR = re.compile(r"^#[0-9a-fA-F]{6}$")
T1_SURFACE_LAYER_ID = "t1-3d-surface"
VASCULAR_LAYER_ID = "vascular-3d-surface"
NEED_ENVELOPE = "新触点需要可见的包络面。请打开包络面图层，或导入已对齐的贴合面。"
SLICE_PLANE_KEYS = {
    "矢状": ("sagittal", "slice_url_sagittal"),
    "冠状": ("coronal", "slice_url_coronal"),
    "轴向": ("axial", "slice_url_axial"),
}
SLICE_URL_STATE_KEYS = tuple(url_key for _, url_key in SLICE_PLANE_KEYS.values())


def data_url(content, mime_type):
    return f"data:{mime_type};base64,{b64encode(content).decode('ascii')}"


def _localize_home(url):
    if not url:
        return url
    parts = urlsplit(str(url))
    if parts.path in ("", "/"):
        return urlunsplit((parts.scheme, parts.netloc, "/localize", parts.query, parts.fragment))
    return str(url)


class Workbench:
    def __init__(self, case, workspace, power_table=None, calibration_file=None,
                 recording=None, channel_file=None, coordinates=(), coordinate_frame=None, localizations=(),
                 photo_calibrations=(), import_home=None, server=None):
        self.server = server or get_server(client_type="vue3")
        self.state = self.server.state
        self.workspace = Path(workspace)
        self.import_home = _localize_home(import_home)
        self.case = case
        self.has_distances = bool(case.masks or case.measurement_surfaces)
        self.has_tumor_mask = any(item.label == "病灶掩膜" for item in case.masks)
        self.store = ProjectStore(self.workspace, case)
        self.project = Project((case.placement,))
        self.saved = None
        self.active_photo = ""
        self.photo_urls = {photo.photo_id: data_url(photo.png, "image/png") for photo in case.photos}
        self.history = []
        self.redo_stack = []
        self.distance_fields = {}
        self.analysis_config = AnalysisConfig()
        self.analysis_rows = []
        self.powers = ()
        self.power_window = ""
        self.band = "hfa"
        self.scatter_structure = ""
        self.power_table = power_table
        self.external_powers = ()
        self.recording = recording
        self.channel_mapping = ()
        self.playing = False
        self.signal_generation = 0
        self.signal_placement_id = None
        self.calibrations = {}
        supplied_calibrations = load_photo_calibrations(case.photos, calibration_file, photo_calibrations)
        self.supplied_calibration_payloads = {
            key: calibration_payload(case.photo(key), parameters) for key, parameters in supplied_calibrations.items()
        }
        self.project = self.merge_supplied_calibrations(self.project)
        self.pnp = None
        self.overlay_pose = None
        self.overlay_landmarks = []
        self.pending_landmark_uv = None
        self.envelope_boundaries = {}
        self.template = None
        self.template_anchors = []
        self.template_layer = None
        self.array_preview = None
        self.slice_renderer = None
        self._slice_renderer_key = None
        self.slice_generation = 0
        self._slice_epoch = 0
        self._acked_slice_client_seq = 0
        self._displayed_slice_state = None
        self._slice_anchor_point = None
        self._slice_anchor_space = NATIVE_SPACE
        self._slice_cursor_point = None
        self._slice_cursor_space = NATIVE_SPACE
        self._slice_browse_worker_active = False
        self._slice_browse_gen = 0
        self._pending_slice_browse = None
        self.t1_volume = None
        self.t1_full_surface = None
        self.t1_brain_surface = None
        self.has_t1_3d = case.reference_image is not None
        self.has_t1_brain = has_t1_brain_surface(case)
        self.has_tumor_placement = has_tumor_placement_surface(case)
        self.vascular_info = get_vascular_volume_info(case)
        self.has_vascular_3d = self.vascular_info is not None
        self.has_vascular_continuous = bool(
            self.vascular_info and self.vascular_info.get("continuous_available")
        )
        self.vascular_search_info = get_vascular_search_info(case)
        self.has_vascular_search = self.vascular_search_info is not None
        outward_max = (
            float(self.vascular_search_info.get("outward_max") or 0.)
            if self.vascular_search_info else 0.
        )
        self.has_vascular_outward = outward_max > 0.
        self._applied_vascular_threshold = None
        self._applied_vascular_depth = None
        self._applied_vascular_outward = 0.
        self._vascular_generation = 0
        self._vascular_worker_active = False
        self._pending_vascular_request = None
        self.show_grid_links = True
        self.array_silicone_names = {}
        self._gizmo_drag_base = None
        self._place_array_spec = None
        self.cortical_layers = self._discover_cortical_layers(case)
        self.parcellations = {}
        for layer_id, layer in self.cortical_layers.items():
            annots = getattr(layer, "parcellations", ()) or ()
            if annots:
                self.parcellations[layer_id] = {parc.atlas_id: parc for parc in annots}
        self._parcellation_cache = {}
        self._applied_parcellation_atlas = ""
        self._applied_parcellation_palette = "muted"
        self._contact_regions = {}
        parcellation_atlases = self._available_parcellation_atlases()
        parcellation_available = bool(parcellation_atlases)
        default_atlas = parcellation_atlases[0]["id"] if parcellation_atlases else ""
        parcellation_layer_options = [
            {
                "id": layer_id,
                "label": layer.label,
                "hemisphere": self._infer_layer_hemisphere(layer),
            }
            for layer_id, layer in self.cortical_layers.items()
        ]
        default_import_layer = next(
            (opt["id"] for opt in parcellation_layer_options if "皮层" in opt["label"] or "pial" in opt["id"].lower()),
            parcellation_layer_options[0]["id"] if parcellation_layer_options else "",
        )

        asset_summary = get_case_assets(case)
        slice_modalities = list(asset_summary.get("modalities") or (
            [{"id": "reference", "label": "参考影像", "source_kind": "unknown"}]
            if case.reference_image is not None else []
        ))
        slice_spaces = list(asset_summary.get("spaces") or (
            [{"id": NATIVE_SPACE, "label": "原始定位空间"}]
            if case.reference_image is not None else []
        ))
        slice_overlay_options = list(asset_summary.get("overlays") or self._legacy_overlay_options(case))
        default_overlays = [
            item["id"] for item in slice_overlay_options
            if item["id"] in ("brain", "tumor", "vascular", "ventricles")
        ]
        vascular_methods = list(asset_summary.get("vascular_methods") or [])
        active_vascular_method = (
            asset_summary.get("active_vascular_method")
            or getattr(case, "active_vascular_method", None)
            or (vascular_methods[0]["id"] if vascular_methods else "")
        )

        # Mount local static endpoints for exports and analysis files (avoids base64 bloat in WebSocket state).
        (self.workspace / "exports").mkdir(parents=True, exist_ok=True)
        (self.workspace / "analysis").mkdir(parents=True, exist_ok=True)
        self.server.serve["__ecoloc_exports"] = str((self.workspace / "exports").resolve())
        self.server.serve["__ecoloc_analysis"] = str((self.workspace / "analysis").resolve())

        default_tab = (
            "slices" if case.reference_image is not None else
            "analysis" if (self.has_distances or power_table or recording or self.saved_analyses()) else
            "replay" if recording else ""
        )
        initial_layers = self._organize_layers([
            {
                "id": layer.layer_id,
                "label": layer.label,
                "color": layer_style(layer, synthetic=case.synthetic)[0],
                "opacity": layer_style(layer, synthetic=case.synthetic)[1],
                "visible": layer.visible,
                "wireframe": False,
            }
            for layer in case.layers
        ])
        initial_visible_layers = sum(1 for item in initial_layers if item["visible"])
        initial_axis_hint = "初始视角 · A ↑  R →" if case.synthetic else f"初始聚焦 · {case.frame_id}"

        self.state.update({
            "trame__title": "ECoLoc · 触点定位工作台",
            "editing": False,
            "mode_banner": "",
            "mode_tone": "info",
            "scene_mode_label": "浏览与选点",
            "scene_mode_tone": "muted",
            "camera_preset": "",
            "camera_axis_hint": initial_axis_hint,
            "default_axis_hint": f"自由视角 · {case.frame_id}",
            "pivot_on_electrode": False,
            "message": ("已载入病例。请在「新建网格或条带」中设置阵列。"
                        if self.import_home else "已载入病例。点击已定位触点或左侧编号开始。"),
            "message_kind": "info",
            "downloads": [],
            "export_dir": "",
            "left_tab": "arrays",
            "scene_param_tab": "layers",
            "selected": self.placement.selected,
            "contacts": [],
            "contact_grid_rows": self.placement.array_shape[0] if self.placement.array_shape else 0,
            "contact_grid_cols": self.placement.array_shape[1] if self.placement.array_shape else 0,
            "detail": {},
            "save_state": "",
            "save_tone": "muted",
            "can_reopen": False,
            "can_undo": False,
            "can_redo": False,
            "placements": [],
            "revisions": [],
            "revision_id": "",
            "active_placement": self.project.active,
            "photos": [],
            "active_photo": "",
            "photo_url": "",
            "photo_aspect": "4/3",
            "photo_subtitle": "缺少术野照片",
            "placement_note": "",
            "review_progress": "",
            "metric_labels": [],
            "busy_distance": False,
            "template_message": "",
            "template_prefix": "G",
            "template_rows": 4,
            "template_columns": 8,
            "template_pitch": 10.0,
            "template_diameter": 2.3,
            "template_thickness": 0.65,
            "array_presets": list(ELECTRODE_PRESETS),
            "selected_array_preset": ELECTRODE_PRESETS[0]["id"] if ELECTRODE_PRESETS else "",
            "placing_array": False,
            "electrode_arrays": [],
            "active_array_id": "",
            "active_array": None,
            "array_gizmo": None,
            "array_drag_mode": "camera",
            "array_overlap_warning": "",
            "adjusting_array": False,
            "array_can_apply": False,
            "array_can_adjust": False,
            "array_adjustment": "",
            "busy_envelope": False,
            "analysis_state": "",
            "analysis_config_id": self.analysis_config.config_id,
            "analysis_files": [],
            "analysis_file": "",
            "scatter": [],
            "scatter_axis": "",
            "scatter_extent": "",
            "scatter_structures": [],
            "scatter_structure": "",
            "power_legend": "",
            "power_windows": [],
            "power_window": "",
            "power_band": "hfa",
            "overlay": False,
            "overlay_opacity": .42,
            "registration_marks": [],
            "registration_summary": "",
            "landmark_mode": "",
            "landmark_holdout": False,
            "landmark_rows": [],
            "landmark_markers": [],
            "pnp_can_apply": False,
            "pnp_candidate": "",
            "field_label": "",
            "field_centre_mode": False,
            "signal_start": 0.,
            "signal_length": min(recording.duration, 5.) if recording else 5.,
            "signal_status": "",
            "signal_span": "",
            "signal_mapped": False,
            "signal_busy": False,
            "signal_playing": False,
            "layers": initial_layers,
            "layers_summary": f"{initial_visible_layers}/{len(initial_layers)} 可见" if initial_layers else "0 图层",
            "show_grid_links": True,
            "has_cortical_layers": bool(self.cortical_layers),
            "parcellation_available": parcellation_available,
            "parcellation_enabled": parcellation_available,
            "parcellation_atlases": parcellation_atlases,
            "parcellation_atlas": default_atlas,
            "parcellation_palette": "muted",
            "parcellation_highlight": "",
            "parcellation_filter": "",
            "parcellation_legend": [],
            "parcellation_layer_options": parcellation_layer_options,
            "parcellation_import_layer": default_import_layer,
            "parcellation_import_path": "",
            "has_vascular_3d": self.has_vascular_3d,
            "has_vascular_continuous": self.has_vascular_continuous,
            "vascular_render_mode": "surface",
            "has_vascular_search": self.has_vascular_search,
            "has_vascular_outward": self.has_vascular_outward,
            "vascular_3d_busy": False,
            "vascular_loaded": False,
            "vascular_methods": vascular_methods,
            "vascular_method": active_vascular_method,
            "vascular_threshold": self.vascular_info["default"] if self.vascular_info else .2,
            "vascular_min": self.vascular_info["min"] if self.vascular_info else 0.,
            "vascular_max": self.vascular_info["max"] if self.vascular_info else 1.,
            "vascular_step": self.vascular_info["step"] if self.vascular_info else .01,
            "vascular_data_range": (
                f'{self.vascular_info["data_min"]:g}–{self.vascular_info["data_max"]:g}'
                if self.vascular_info else ""
            ),
            "vascular_search_depth": self.vascular_search_info["default"] if self.vascular_search_info else 10.,
            "vascular_search_min": self.vascular_search_info["min"] if self.vascular_search_info else .5,
            "vascular_search_max": self.vascular_search_info["max"] if self.vascular_search_info else 50.,
            "vascular_search_step": self.vascular_search_info["step"] if self.vascular_search_info else .5,
            "vascular_search_limited": (
                bool(self.vascular_search_info.get("limited")) if self.vascular_search_info else False
            ),
            "vascular_outward_mm": 0.,
            "vascular_outward_min": 0.,
            "vascular_outward_max": outward_max if self.has_vascular_outward else 5.,
            "vascular_outward_step": .5,
            "vascular_stats": "",
            "has_t1_3d": self.has_t1_3d,
            "has_t1_brain": self.has_t1_brain,
            "has_tumor_placement": self.has_tumor_placement,
            "envelope_close": DEFAULT_ENVELOPE[0],
            "envelope_smooth": DEFAULT_ENVELOPE[1],
            "envelope_include_tumor": False,
            "envelope_options": [],
            "active_envelope": "",
            "automatic_envelope_label": "自动 / 原始贴合面",
            "t1_3d_busy": False,
            "t1_surface_loaded": False,
            "t1_brain_only": False,
            "t1_slices_ready": False,
            "t1_slice_0": False,
            "t1_slice_1": False,
            "t1_slice_2": False,
            "t1_idx_0": 0,
            "t1_idx_1": 0,
            "t1_idx_2": 0,
            "t1_max_0": 1,
            "t1_max_1": 1,
            "t1_max_2": 1,
            "t1_mm_0": "",
            "t1_mm_1": "",
            "t1_mm_2": "",
            "t1_slice_opacity": .85,
            "t1_follow_contact": True,
            "placement_surface_id": "",
            "placement_surface_label": "",
            "slice_images": [],
            "slice_url_sagittal": "",
            "slice_url_coronal": "",
            "slice_url_axial": "",
            "slice_labels": "",
            "slice_modalities": slice_modalities,
            "slice_modality": slice_modalities[0]["id"] if slice_modalities else "reference",
            "slice_modality_source": self._format_source_kind(
                slice_modalities[0].get("source_kind") if slice_modalities else "unknown"
            ),
            "slice_spaces": slice_spaces,
            "slice_space": NATIVE_SPACE,
            "slice_overlay_options": slice_overlay_options,
            "slice_overlays": default_overlays,
            "slice_window_low": "",
            "slice_window_high": "",
            "slice_window_applied": "",
            "slice_point_label": "",
            "slice_cursor_label": "",
            "slice_browsing": False,
            "auto_slices": False,
            "active_tab": default_tab,
            "has_analysis_tab": bool(self.has_distances or power_table or recording or self.saved_analyses()),
        })
        if self.store.exists():
            self.reopen()
        for directory in localizations:
            self.import_localization(directory)
        for path in coordinates:
            self.project = import_external_coordinates(self.project, case, path, coordinate_frame)
        self.restore_photo_selection()
        if power_table is not None:
            self.external_powers = self.powers = read_power_table(power_table, self.project.placements)
        if recording is not None:
            self.channel_mapping = read_channel_mapping(channel_file, self.project.placements, recording)

        self.scene = Scene(case, self.placement)
        self._apply_parcellation_visuals(update_view=False)
        self.restore_calibrations()
        self.restore_envelopes()
        self._init_vascular_surface()
        self.multiview = MultiViewController(self)
        self.build_ui()
        self.refresh()

    def build_ui(self):
        build_ui(self)
        build_multiview_ui(self)
        build_power_ui(self)

    def import_localization(self, directory):
        self.project = import_localization_into_project(self.project, self.case, directory)

    @property
    def placement(self):
        return self.project.placement

    def report(self, message, kind="info"):
        self.state.message = message
        self.state.message_kind = kind

    def _compute_mode_banner(self):
        if self.state.landmark_mode == "photo":
            kind = "留出" if self.state.landmark_holdout else "拟合"
            return f"地标配对（{kind}）· 第 1/2 步：在左侧术野照片上点选解剖地标", "accent"
        if self.state.landmark_mode == "scene":
            kind = "留出" if self.state.landmark_holdout else "拟合"
            return f"地标配对（{kind}）· 第 2/2 步：在右侧三维皮层上点选同一解剖地标", "accent"
        if self.state.field_centre_mode:
            return "术野范围限定 · 在三维包络面上点选术野中心", "accent"
        if self.state.adjusting_array:
            return "整体调整阵列 · 点击包络面移动首触点或使用步进微调，确认后点击「应用摆位」", "warn"
        if self.state.placing_array:
            return "单击放置 ECoG 电极 · 在三维默认贴合面单击 1 次落位（放置 1 片后自动退出，可直接拖球/拖环调整）", "accent"
        if self.template:
            step = len(self.template_anchors) + 1
            total = self.template.anchors_needed
            return f"新建阵列（第 {step}/{total} 点）· {self.state.template_message}", "accent"
        if self.state.overlay:
            return "照片叠加对齐 · 调整相机滑块使照片与皮层对齐，开启标注后可直接点选反投影", "accent"
        if self.state.editing:
            return f"重新标注模式（当前触点 {self.placement.selected}）· 点击照片或三维包络面更新坐标", "accent"
        return "", "info"

    def _compute_scene_mode(self):
        if self.state.landmark_mode == "photo":
            return "地标配对 1/2 · 点选照片", "accent"
        if self.state.landmark_mode == "scene":
            return "地标配对 2/2 · 点选三维皮层", "accent"
        if self.state.field_centre_mode:
            return "限定术野 · 点选包络面中心", "accent"
        if self.state.adjusting_array:
            return "整体调整阵列 · 预览中", "warn"
        if self.state.placing_array:
            return "单击放置 ECoG 电极", "accent"
        if self.template:
            step = len(self.template_anchors) + 1
            return f"新建阵列 ({step}/{self.template.anchors_needed})", "accent"
        if self.state.overlay:
            return ("照片叠加对齐 · 可点选标注" if self.state.editing else "照片叠加对齐"), "accent"
        if self.state.editing:
            return f"重新标注 · {self.placement.selected}", "accent"
        return "浏览与选点", "muted"

    def _sync_mode_indicators(self):
        banner, tone = self._compute_mode_banner()
        self.state.mode_banner = banner
        self.state.mode_tone = tone
        scene_label, scene_tone = self._compute_scene_mode()
        self.state.scene_mode_label = scene_label
        self.state.scene_mode_tone = scene_tone

    def _layer_slot(self, item):
        layer_id = str(item.get("id") or "")
        label = str(item.get("label") or "")
        scene = getattr(self, "scene", None)
        if scene is not None:
            imported_placement = set(getattr(scene, "imported_placement_surfaces", ()))
        else:
            imported_placement = {layer.layer_id for layer in self.case.layers if layer.placement_surface}
        if (
            layer_id in imported_placement
            or label.startswith("默认贴合面")
            or (not imported_placement and layer_id.startswith("envelope-"))
        ):
            return "layer-slot-c1r1", (0, 0)
        if layer_id in ("lh-pial", "cortex-lh.pial") or "左半球皮层" in label:
            return "layer-slot-c2r1", (0, 1)
        if layer_id in ("rh-pial", "cortex-rh.pial") or "右半球皮层" in label:
            return "layer-slot-c3r1", (0, 2)
        if layer_id in ("tumor", "tumor_surface") or "病灶" in label:
            return "layer-slot-c1r2", (1, 0)
        if layer_id == "cortex-lh.white" or "左半球白质" in label or "左半球灰白质" in label:
            return "layer-slot-c2r2", (1, 1)
        if layer_id == "cortex-rh.white" or "右半球白质" in label or "右半球灰白质" in label:
            return "layer-slot-c3r2", (1, 2)
        if layer_id in ("vascular", "vascular_surface", VASCULAR_LAYER_ID) or "血管" in label:
            return "layer-slot-c1r3", (2, 0)
        if layer_id in ("ventricles", "ventricles_surface") or "脑室" in label:
            return "layer-slot-c2r3", (2, 1)
        return "", (3, 0)

    def _organize_layers(self, items):
        used_slots = set()
        decorated = []
        for idx, item in enumerate(items):
            slot, rank = self._layer_slot(item)
            if slot and slot in used_slots:
                slot, rank = "", (3, idx)
            elif slot:
                used_slots.add(slot)
            else:
                rank = (3, idx)
            decorated.append((rank, idx, {**item, "slot": slot}))
        decorated.sort(key=lambda entry: (entry[0], entry[1]))
        return [entry[2] for entry in decorated]

    def _sync_layers_summary(self):
        layers = list(self.state.layers or ())
        visible_count = sum(1 for item in layers if item.get("visible", True))
        self.state.layers_summary = f"{visible_count}/{len(layers)} 可见" if layers else "0 图层"

    def refresh(self, selection_only=False, previous=None):
        contact = self.placement.contact(self.placement.selected)
        photos = list(self.case.photos)
        if self.active_photo not in {photo.photo_id for photo in photos}:
            self.active_photo = next(iter(self.placement.photo_ids), photos[0].photo_id if photos else "")
        photo = self.case.photo(self.active_photo)
        self.state.photos = [{"id": item.photo_id, "label": item.label} for item in photos]
        if not photos and self.state.left_tab == "photo":
            self.state.left_tab = "contacts"
        self.state.active_photo = self.active_photo
        self.state.photo_calibrated = self.active_photo in self.calibrations
        self.state.photo_url = self.photo_urls.get(self.active_photo, "")
        self.state.selected = contact.name
        if not selection_only:
            arrays_for_grid = getattr(self.placement, "arrays", ()) or ()
            active_arr = None
            if arrays_for_grid:
                active_id = getattr(self.placement, "active_array_id", None) or arrays_for_grid[0].array_id
                active_arr = next((a for a in arrays_for_grid if a.array_id == active_id), arrays_for_grid[0])
            if active_arr is not None:
                self.state.contact_grid_rows = int(active_arr.rows)
                self.state.contact_grid_cols = int(active_arr.cols)
                grid_contacts = [self.placement.contact(name) for name in active_arr.contact_names]
            else:
                shape = self.placement.array_shape
                self.state.contact_grid_rows = shape[0] if shape else 0
                self.state.contact_grid_cols = shape[1] if shape else 0
                grid_contacts = list(self.placement.contacts)
            self.state.contacts = [
                {
                    "name": item.name,
                    "located": item.xyz_mm is not None,
                    "reviewed": item.reviewed,
                    "bad": item.bad_channel,
                    "locked": item.locked,
                    "occluded": item.occluded,
                }
                for item in grid_contacts
            ]
            self.state.photo_markers = []
        point = None
        if photo:
            width, height = photo.size
            self.state.photo_aspect = f"{width}/{height}"
            attached = photo.photo_id in self.placement.photo_ids
            self.state.photo_attached = attached
            state = "" if attached else " · 待关联"
            self.state.photo_subtitle = f"{photo.label} · {width} × {height} px{state}"
            point = self.photo_point(contact) if attached else None
            if not selection_only:
                markers = []
                for item in self.placement.contacts if attached else ():
                    uv = self.photo_point(item)
                    if uv is not None and not item.occluded:
                        markers.append({"name": item.name, "left": (uv[0] + .5) / width * 100,
                                        "top": (uv[1] + .5) / height * 100})
                self.state.photo_markers = markers
        else:
            self.state.photo_subtitle = "未加载术野照片"
            self.state.photo_aspect = "4/3"
            self.state.photo_attached = False
        if not selection_only:
            self._recompute_contact_regions()
        region_info = self._contact_regions.get(contact.name)
        sources = {"manual": "人工点选", "synthetic": "合成坐标", "imported": "导入坐标",
                   "template": "阵列贴合建议", "overlay": "叠加辅助估计", "pnp": "PnP 辅助估计",
                   "unavailable": "待定位"}
        self.state.detail = {
            "photo": ", ".join(f"{value:.1f}" for value in point) if point is not None else "—",
            "xyz": [f"{coordinate:.2f}" for coordinate in contact.xyz_mm] if contact.xyz_mm is not None else ["—"],
            "source": sources[contact.position_source],
            "surface": contact.surface_id or "",
            "anatomy": region_info["label"] if region_info else "",
            "anatomy_color": region_info["color"] if region_info else "",
            "anatomy_distance_mm": region_info["distance_mm"] if region_info else "",
            "locked": contact.locked,
            "occluded": contact.occluded,
            "bad_channel": contact.bad_channel,
            "reviewed": contact.reviewed,
        }
        field = self.placement.operative_field
        self.state.field_label = f'{field["surface_id"]} · 半径 {field["radius_mm"]:g} mm' if field else ""
        if not selection_only:
            self.refresh_landmarks(photo)
        self.refresh_registration_candidate(contact)
        powers = self.refresh_analysis(contact)
        self.state.placements = [{"id": item.placement_id, "label": f"{item.placement_id} · {item.stage or '摆位'}"}
                                 for item in self.project.placements]
        self.state.active_placement = self.project.active
        self.refresh_signal_span()
        self.state.stage = self.placement.stage
        self.state.recorded_at = self.placement.recorded_at
        self.state.cable_exit = self.placement.cable_exit
        total_contacts = len(self.placement.contacts)
        located_count = sum(item.xyz_mm is not None for item in self.placement.contacts)
        reviewed_count = sum(item.reviewed for item in self.placement.contacts)
        self.state.placement_note = f"{total_contacts} 个触点"
        if self.placement.array_shape:
            rows, cols = self.placement.array_shape
            self.state.placement_note += f" · {rows} × {cols} 阵列"
        if self.placement.pitch_mm:
            self.state.placement_note += f" · {self.placement.pitch_mm:g} mm"
        self.state.review_progress = f"已定位 {located_count}/{total_contacts} · 已复核 {reviewed_count}/{total_contacts}"
        self.state.array_can_adjust = self.array_anchors() is not None
        if self.saved is None:
            self.state.save_state, self.state.save_tone = "未保存", "muted"
        elif self.saved == self.project:
            self.state.save_state, self.state.save_tone = "已保存", "ok"
        else:
            self.state.save_state, self.state.save_tone = "有未保存修改", "warn"
        self.state.can_reopen = self.store.exists()
        self.state.can_undo = bool(self.history)
        self.state.can_redo = bool(self.redo_stack)
        self._sync_mode_indicators()
        self._sync_layers_summary()
        if not selection_only:
            self.state.analysis_files = [item.name for item in self.saved_analyses()]
            if self.state.analysis_file not in self.state.analysis_files:
                self.state.analysis_file = self.state.analysis_files[0] if self.state.analysis_files else ""
            self.state.has_analysis_tab = bool(
                self.has_distances or self.power_table or self.recording or self.state.analysis_files
            )
        self.state.revisions = [item.name for item in self.store.revisions()]
        if self.state.revision_id not in self.state.revisions:
            self.state.revision_id = self.state.revisions[0] if self.state.revisions else ""
        displayed = self.placement
        if self.array_preview is not None:
            displayed = self.array_preview.select(contact.name)
        overlaps = detect_array_overlaps(displayed) if getattr(displayed, "arrays", ()) else []
        overlap_array_ids = {item["array_a"] for item in overlaps} | {item["array_b"] for item in overlaps}
        overlap_contacts = set()
        for item in overlaps:
            for pair in item.get("contacts", ()):
                if isinstance(pair, str):
                    overlap_contacts.add(pair)
                else:
                    overlap_contacts.update(pair)
        if overlaps:
            min_dist = min(float(item["min_distance_mm"]) for item in overlaps)
            self.state.array_overlap_warning = (
                f"检测到 {len(overlaps)} 处电极接近/重叠（最小触点距 {min_dist:.1f} mm），冲突触点已橙色高亮"
            )
        else:
            self.state.array_overlap_warning = ""
        arrays = getattr(displayed, "arrays", ()) or ()
        active_array_id = getattr(displayed, "active_array_id", None) or (arrays[0].array_id if arrays else "")
        array_cards = []
        active_array_dict = None
        for arr in arrays:
            loc_cnt = sum(
                1 for cname in arr.contact_names
                if displayed.contact(cname).xyz_mm is not None
            )
            card = {
                "id": arr.array_id,
                "name": arr.name,
                "prefix": arr.prefix,
                "kind": arr.kind,
                "rows": arr.rows,
                "cols": arr.cols,
                "pitch_mm": arr.pitch_mm,
                "contact_diameter_mm": arr.contact_diameter_mm,
                "silicone_thickness_mm": arr.silicone_thickness_mm,
                "silicone_color": arr.silicone_color,
                "silicone_opacity": arr.silicone_opacity,
                "cable_edge": arr.cable_edge,
                "visible": arr.visible,
                "locked": arr.locked,
                "spec": f"{arr.rows}×{arr.cols} · {arr.pitch_mm:g}mm ({loc_cnt}/{len(arr.contact_names)})",
                "has_overlap": arr.array_id in overlap_array_ids,
            }
            array_cards.append(card)
            if arr.array_id == active_array_id:
                active_array_dict = card
        self.state.electrode_arrays = array_cards
        self.state.active_array_id = active_array_id if active_array_dict else ""
        self.state.active_array = active_array_dict

        active_gizmo_payload = None
        if not selection_only or arrays:
            visuals_by_id = {}
            active_gizmo = None
            allow_gizmo = (
                not self.state.editing
                and not self.state.overlay
                and not self.state.placing_array
                and not self.state.adjusting_array
            )
            for arr in arrays:
                surf_id = arr.surface_id if arr.surface_id in self.scene.pick_layers else self.placement_surface()
                surf = self.scene.pick_layers.get(surf_id) if surf_id else None
                want_gizmo = bool(allow_gizmo and arr.array_id == active_array_id and arr.visible and not arr.locked)
                vis = build_array_visuals(displayed, arr.array_id, surface=surf, include_gizmo=want_gizmo)
                visuals_by_id[arr.array_id] = vis
                if want_gizmo and vis.gizmo:
                    active_gizmo = vis.gizmo
            self.scene.sync_electrode_arrays(
                arrays, visuals_by_id, active_array_id=active_array_id, editing=self.state.editing,
            )
            self.scene.sync_array_gizmo(active_gizmo, visible=bool(active_gizmo))
            if active_gizmo:
                active_gizmo_payload = {
                    "array_id": active_array_id,
                    "center_mm": list(active_gizmo["center_mm"]),
                    "normal_mm": list(active_gizmo["normal_mm"]),
                    "row_dir_mm": list(active_gizmo["row_dir_mm"]),
                    "col_dir_mm": list(active_gizmo["col_dir_mm"]),
                    "move_handle_mm": list(active_gizmo["move_handle_mm"]),
                    "rotate_handle_mm": list(active_gizmo["rotate_handle_mm"]),
                    "ring_radius_mm": float(active_gizmo["ring_radius_mm"]),
                    "ring_points_mm": list(active_gizmo.get("ring_points_mm") or ()),
                }
        self.state.array_gizmo = active_gizmo_payload
        self.scene.sync(
            displayed, self.state.editing, powers,
            [previous, contact.name] if selection_only else None,
            show_grid_links=self.show_grid_links,
            overlap_contacts=overlap_contacts,
        )
        if not selection_only or arrays:
            self.sync_surface_picking()
            self.actor_names = {self.view.get_scene_object_id(actor): name for name, actor in self.scene.contacts.items()}
            self.array_silicone_names = {
                self.view.get_scene_object_id(actor): aid
                for aid, actor in self.scene.array_silicone_actors.items()
            }
            self.surface_names = {self.view.get_scene_object_id(self.scene.layers[name]): name
                                  for name in self.scene.pick_layers}
        self.view.update()
        if hasattr(self, "multiview"):
            self.multiview.on_placement_updated()

    def select(self, name):
        contact_arr = getattr(self.placement.contact(name), "array_id", None) if any(
            c.name == name for c in self.placement.contacts
        ) else None
        cur_active_arr = getattr(self.placement, "active_array_id", None)
        arr_changed = bool(contact_arr and contact_arr != cur_active_arr)
        if name != self.placement.selected or arr_changed:
            previous = self.placement.selected
            updated = self.placement.select(name)
            if contact_arr and hasattr(updated, "select_array"):
                updated = updated.select_array(contact_arr)
            self.project = self.project.update(updated)
            if not self.state.auto_slices:
                self.slice_generation += 1
                self._reset_slice_cursor(clear_images=True)
            else:
                self._reset_slice_cursor()
            self.refresh(selection_only=(not arr_changed), previous=previous)
            if self.state.t1_follow_contact and self._any_t1_slice_visible():
                self._center_t1_slices_sync()
            if self.state.auto_slices and self.case.reference_image is not None:
                try:
                    asyncio.get_running_loop().create_task(self.show_slices())
                except RuntimeError:
                    pass

    def change_placement(self, new_placement):
        if new_placement != self.placement:
            self.change_project(self.project.update(new_placement))

    def change_project(self, project):
        self.clear_array_adjustment()
        self.stop_replay()
        self.history.append(self.project)
        if len(self.history) > MAX_HISTORY:
            del self.history[:len(self.history) - MAX_HISTORY]
        self.redo_stack.clear()
        self.project = project
        if project.photo_calibrations != self.history[-1].photo_calibrations:
            self.restore_calibrations()
        if self.project.active != self.history[-1].active:
            self.clear_registration()
            self.restore_photo_selection()
        self.slice_generation += 1
        self._reset_slice_cursor(clear_images=True)
        self.clear_exports()
        self.invalidate_analysis()
        self.refresh()

    def clear_exports(self):
        self.state.downloads = []
        self.state.export_dir = ""

    def switch_placement(self, placement_id):
        self.stop_replay()
        self.project = self.project.select(placement_id)
        self.restore_photo_selection()
        self.slice_generation += 1
        self._reset_slice_cursor(clear_images=True)
        self.state.placing_array = False
        self.state.array_drag_mode = "camera"
        self._place_array_spec = None
        self._gizmo_drag_base = None
        self.clear_template()
        self.clear_registration()
        self.clear_exports()
        self.invalidate_analysis()
        self.refresh()

    def add_placement(self):
        contacts = tuple(replace(contact, locked=False, reviewed=False) for contact in self.placement.contacts)
        new = replace(self.placement, stage="摆位副本 · 待复核", recorded_at="", contacts=contacts)
        self.cancel_landmark()
        self.change_project(self.project.add(new))
        self.report("已复制为新摆位。更新阶段、照片和触点后保存。")

    def update_placement_details(self, stage, recorded_at, cable_exit):
        self.change_placement(replace(self.placement, stage=stage.strip(), recorded_at=recorded_at.strip(),
                                      cable_exit=cable_exit.strip()))

    def set_photo(self, photo_id):
        if self.case.photo(photo_id):
            self.clear_registration()
            self.active_photo = photo_id
            if photo_id in self.placement.photo_ids:
                self.project = self.project.update(replace(self.placement, active_photo_id=photo_id))
            self.refresh()

    def restore_photo_selection(self):
        self.active_photo = self.placement.active_photo_id or next(iter(self.placement.photo_ids), "")

    def restore_calibrations(self):
        self.calibrations = {
            key: calibration_from_dict(payload, self.case.photo(key).size, photo_id=key)
            for key, payload in self.project.photo_calibrations.items()
        }

    def merge_supplied_calibrations(self, project):
        return replace(project, photo_calibrations={
            **project.photo_calibrations, **self.supplied_calibration_payloads,
        })

    def photo_point(self, contact):
        primary = bool(self.case.photos) and self.active_photo == self.case.photos[0].photo_id
        return contact.photo_point(self.active_photo, primary=primary)

    def attach_photo(self):
        if self.active_photo and self.active_photo not in self.placement.photo_ids:
            self.change_placement(replace(self.placement, photo_ids=(*self.placement.photo_ids, self.active_photo),
                                          active_photo_id=self.active_photo))
            self.report("当前照片已关联至该摆位。")

    def _apply_history_target(self, target, message):
        self.project = target
        self.restore_photo_selection()
        self.restore_calibrations()
        self.slice_generation += 1
        self._reset_slice_cursor(clear_images=True)
        self.cancel_landmark()
        self.clear_pnp()
        self.clear_exports()
        self.invalidate_analysis()
        self.restore_envelopes()
        self.refresh()
        self.report(message)

    def undo(self):
        if self.state.adjusting_array:
            self.cancel_array_adjustment()
            return
        if self.history:
            self.redo_stack.append(self.project)
            self._apply_history_target(self.history.pop(), "已撤销最近一次修改。")

    def redo(self):
        if self.state.adjusting_array:
            return
        if self.redo_stack:
            self.history.append(self.project)
            self._apply_history_target(self.redo_stack.pop(), "已重做修改。")

    def restore_revision(self, name):
        try:
            restored = self.store.restore_revision(name)
        except (ValueError, OSError) as exc:
            self.report(f"无法读取历史版本。{exc}", "error")
            return
        self.stop_replay()
        self.clear_template()
        self.clear_registration()
        self.change_project(restored)
        self.restore_envelopes()
        self.refresh()
        self.report("历史版本已载入工作区。保存后会生成新的当前版本。")

    def flag_contact(self, flag):
        if flag not in ("locked", "occluded", "bad_channel", "reviewed"):
            return
        item = self.placement.contact(self.placement.selected)
        if flag == "reviewed" and item.xyz_mm is None:
            return
        self.change_placement(self.placement.annotate(**{flag: not getattr(item, flag)}))

    def clear_position(self):
        contact = self.placement.contact(self.placement.selected)
        if contact.locked:
            self.report("请先解除触点锁定。", "error")
            return
        records = dict(self.placement.registration or {})
        records.pop(contact.name, None)
        placement = self.placement.annotate(xyz_mm=None, position_source="unavailable", surface_id=None, reviewed=False)
        self.change_placement(replace(placement, registration=records or None))
        self.report("已清除当前触点的三维位置。原照片标注仍可复核。")

    def click_photo(self, x, y):
        photo = self.case.photo(self.active_photo)
        if (photo is None or not self.state.editing or self.template or self.state.field_centre_mode
                or self.state.adjusting_array):
            return
        if photo.photo_id not in self.placement.photo_ids:
            self.report("请先将当前照片关联至该摆位。", "error")
            return
        width, height = photo.size
        uv = min(max(x * width - .5, 0), width - 1), min(max(y * height - .5, 0), height - 1)
        if self.state.landmark_mode:
            if self.state.landmark_mode == "photo":
                self.pending_landmark_uv = uv
                self.state.landmark_mode = "scene"
                self.refresh_landmarks(photo)
                self.refresh()
                self.report("在三维皮层上点选同一个解剖地标。")
            return
        contact = self.placement.contact(self.placement.selected)
        if contact.locked:
            self.report("请先解除触点锁定。", "error")
            return
        edited = replace(contact.with_photo_point(photo.photo_id, uv, primary_photo_id=self.case.photos[0].photo_id),
                         reviewed=False)
        self.change_placement(self.placement.replace_contact(edited))
        self.report(f"{self.placement.selected} 的照片标注已更新。")

    def click_scene(self, event, camera=None):
        if event is None:
            return
        remote_id = event.get("remoteId")
        if self.state.editing and (layer_id := self.surface_names.get(remote_id)):
            if not self.scene.layers[layer_id].GetPickable() or not self.scene.layers[layer_id].GetVisibility():
                return
            _, point = self.scene.pick_layers[layer_id].find_closest_cell(event["worldPosition"], return_closest_point=True)
            if self.state.landmark_mode:
                if self.state.landmark_mode == "scene":
                    self.finish_landmark(layer_id, point)
                return
            if self.state.field_centre_mode:
                field = OperativeField(layer_id, tuple(point), self.field_radius)
                self.state.field_centre_mode = self.state.editing = False
                self.change_placement(replace(self.placement, operative_field=asdict(field)))
                self.report("已限定射线求交范围。")
                return
            if self.state.placing_array:
                self._place_array_at_point(layer_id, point, camera=camera)
                return
            if self.template:
                self.pick_template(layer_id, point)
                return
            if self.state.adjusting_array:
                self.preview_array_move(point=point)
                return
            if self.placement.contact(self.placement.selected).locked:
                self.report("请先解除触点锁定。", "error")
                return
            placement = self.placement.annotate(
                xyz_mm=point.tolist(), position_source="manual", surface_id=layer_id, reviewed=False,
            )
            records = dict(placement.registration or {})
            records.pop(placement.selected, None)
            self.change_placement(replace(placement, registration=records or None))
            self.report(f"{self.placement.selected} 已定位在当前包络面。")
        elif not self.state.editing and (array_id := self.array_silicone_names.get(remote_id)):
            self.select_electrode_array(array_id)
        elif name := self.actor_names.get(remote_id):
            self.select(name)

    def exit_active_mode(self):
        if self.state.adjusting_array:
            self.cancel_array_adjustment()
        elif self.state.placing_array:
            self.state.placing_array = False
            self.state.editing = False
            self._place_array_spec = None
            self.refresh()
            self.report("已退出单击放置模式。单击三维电极可选中并拖动移动/旋转。")
        elif self.state.landmark_mode:
            self.cancel_landmark()
            self.refresh()
            self.report("已取消地标配对。")
        elif self.state.field_centre_mode:
            self.state.field_centre_mode = self.state.editing = False
            self.refresh()
            self.report("已退出术野中心选择。")
        elif self.template:
            self.clear_template()
            self.refresh()
            self.report("已退出阵列定位。")
        elif self.state.overlay:
            self.reset_camera()
            self.refresh()
            self.report("已退出照片叠加模式。")
        elif self.state.editing:
            self.state.editing = False
            self.refresh()
            self.report("已回到触点浏览。")

    def toggle_edit(self):
        if (self.state.adjusting_array or self.state.landmark_mode
                or self.state.field_centre_mode or self.template):
            self.exit_active_mode()
            return
        self.state.editing = not self.state.editing
        self.refresh()
        if not self.state.editing:
            self.report("已回到触点浏览。")
        elif self.placement_surface():
            self.report("点击照片或三维包络面更新当前触点。")
        else:
            self.report(NEED_ENVELOPE, "error")

    def save(self):
        if self.state.adjusting_array:
            self.report("请先应用或取消阵列预览。", "error")
            return
        try:
            self.store.save(self.project)
        except (OSError, ValueError) as exc:
            self.report(f"无法保存摆位。{exc}", "error")
            return
        self.saved = self.project
        self.refresh()
        self.report(f"摆位 {self.project.active} 已保存。")

    def reopen(self):
        try:
            restored = self.store.load()
        except (OSError, ValueError) as exc:
            self.report(f"无法重开摆位。{exc}", "error")
            return
        self.saved = restored
        self.project = self.merge_supplied_calibrations(restored)
        self.restore_photo_selection()
        self.restore_calibrations()
        self.stop_replay()
        self.slice_generation += 1
        self._reset_slice_cursor(clear_images=True)
        self.clear_template()
        self.clear_registration()
        self.history.clear()
        self.redo_stack.clear()
        self.clear_exports()
        self.invalidate_analysis()
        if hasattr(self, "view"):
            self.restore_envelopes()
            self.refresh()
        self.report(f"已从项目目录重开摆位 {self.project.active}。")

    def export(self):
        if self.state.adjusting_array:
            self.report("请先应用或取消阵列预览。", "error")
            return
        try:
            self._recompute_contact_regions()
            contact_regions = (
                {name: info["label"] for name, info in self._contact_regions.items()}
                if self._contact_regions else None
            )
            directory = export_coordinates(self.workspace / "exports", self.placement,
                                           self.case.coordinate_system, {
                                               **self.case.provenance,
                                               "derived_surfaces": self.project.derived_surfaces,
                                           }, contact_regions=contact_regions)
            export_names = ["electrodes.tsv"]
            if (directory / "electrodes.json").is_file():
                export_names.append("electrodes.json")
            export_names.extend(("coordsystem.json", "localization.json"))
            downloads = [
                {"name": name, "url": f"/__ecoloc_exports/{directory.name}/{name}"}
                for name in export_names
            ]
        except OSError as exc:
            self.report(f"无法导出坐标。{exc}", "error")
            return
        self.state.downloads = downloads
        self.state.export_dir = str(directory)
        self.report(f"已导出当前摆位的 {len(self.placement.contacts)} 个触点。")

    def export_photo(self):
        photo = self.case.photo(self.active_photo)
        if photo is None:
            self.report("请先选择当前摆位的术野照片。", "error")
            return
        try:
            directory = export_photo_coordinates(
                self.workspace / "exports", self.placement, photo, primary=photo == self.case.photos[0],
            )
            downloads = [
                {"name": name, "url": f"/__ecoloc_exports/{directory.name}/{name}"}
                for name in ("electrodes.tsv", "coordsystem.json", "photo.png")
            ]
        except (OSError, ValueError) as exc:
            self.report(f"无法导出照片与像素坐标。{exc}", "error")
            return
        self.state.downloads = downloads
        self.state.export_dir = str(directory)
        self.report(f"已导出{photo.label}与当前摆位的像素标注。")

    def export_power(self):
        readings = self.selected_power_rows()
        if not readings:
            self.report("当前摆位没有可导出的功率记录。", "error")
            return
        try:
            path = record_analysis(self.workspace / "analysis", self.case, self.placement,
                                   self.analysis_config, self.analysis_rows, readings)
            self.state.downloads = [{"name": path.name, "url": f"/__ecoloc_analysis/{path.name}"}]
            self.state.export_dir = str(path)
            self.refresh()
            self.report("已导出所选录制窗口及可用的空间分析记录。")
        except (ValueError, OSError) as exc:
            self.report(f"无法导出分析。{exc}", "error")

    def export_summary_tsv(self):
        readings = self.selected_power_rows()
        if not self.analysis_rows and not readings:
            self.report("请先计算掩膜距离或加载功率数据后再导出汇总表。", "error")
            return
        try:
            path = export_analysis_table(self.workspace / "analysis", self.placement, self.analysis_rows, readings)
            self.state.downloads = [{"name": path.name, "url": f"/__ecoloc_analysis/{path.name}"}]
            self.state.export_dir = str(path)
            self.report(f"已导出汇总分析表 {path.name}。")
        except OSError as exc:
            self.report(f"无法导出汇总表。{exc}", "error")

    def invalidate_analysis(self):
        if self.analysis_rows:
            self.state.analysis_state = "输入已变更，重新计算可生成新版结果。既有分析版本已保存在项目目录。"
        self.analysis_rows = []

    def saved_analyses(self):
        return sorted((self.workspace / "analysis").glob(f"{self.project.active}-*.json"),
                      key=lambda file: file.stat().st_mtime_ns, reverse=True)

    def restore_analysis(self, name):
        path = next((item for item in self.saved_analyses() if item.name == name), None)
        if path is None:
            self.report("找不到该分析版本。", "error")
            return
        try:
            config, distances, powers = read_analysis(path, self.case, self.placement)
        except (ValueError, OSError) as exc:
            self.report(f"无法载入分析。{exc}", "error")
            return
        self.stop_replay()
        self.analysis_config = config
        self.analysis_rows = distances
        self.powers = tuple(dict.fromkeys(self.external_powers + powers))
        self.state.analysis_config_id = config.config_id
        self.state.distance_sampling = config.sampling
        self.state.distance_kind = config.distance_kind
        self.state.peri_mm = config.peri_tumor_mm
        self.state.beta_low, self.state.beta_high = config.beta_hz
        self.state.hfa_low, self.state.hfa_high = config.hfa_hz
        self.state.welch_seconds = config.welch_seconds
        self.state.line_hz = config.line_hz
        self.state.signal_scale = config.normalization
        self.power_window = self.power_label(powers[0]) if powers else ""
        self.state.analysis_state = f"已载入分析版本 · {path.name}"
        self.refresh()

    def selected_power_rows(self):
        valid_names = {item.name for item in self.placement.contacts}
        available = [row for row in self.powers if row.placement_id == self.placement.placement_id
                     and set(row.contacts).issubset(valid_names)]
        windows = {}
        for row in available:
            label = self.power_label(row)
            windows.setdefault(label, []).append(row)
        if self.power_window not in windows:
            self.power_window = next(iter(windows), "")
        self.state.power_windows = list(windows)
        self.state.power_window = self.power_window
        self.state.power_band = self.band
        return windows.get(self.power_window, [])

    @staticmethod
    def power_label(row):
        origin = "原始录制" if row.origin == "recording" else "外部功率"
        return f"{row.recording_id} · {row.start_s:g}–{row.end_s:g} s · {row.unit} · {origin}"

    def refresh_analysis(self, contact):
        selected = next((row for row in self.analysis_rows if row["contact"] == contact.name), None)
        metrics = []
        if selected:
            metrics = [{"label": label, "value": f"{value:.2f} mm" if value is not None else selected["missing_distance_reason"][label]}
                       for label, value in selected["signed_distance_mm"].items()]
            if selected["sample"]["shift_mm"] is not None:
                metrics.append({"label": "皮层投影位移", "value": f'{selected["sample"]["shift_mm"]:.2f} mm'})
            if selected["tumor_category"] is not None:
                metrics.append({"label": "相对病灶分类", "value": selected["tumor_category"]})
        readings = self.selected_power_rows()
        bad = {point.name for point in self.placement.contacts if point.bad_channel}
        candidates = {}
        for row in readings:
            value = getattr(row, self.band)
            if contact.name in row.contacts:
                label = ("β" if self.band == "beta" else "HFA") + " · " + row.channel_id
                state = "坏道" if any(name in bad for name in row.contacts) else row.reason or "—"
                metrics.append({"label": label, "value": f"{value:.4g} {row.unit}" if value is not None and state == "—" else state})
            if value is not None and len(row.contacts) == 1 and row.contacts[0] not in bad:
                candidates.setdefault(row.contacts[0], []).append(value)
        self.state.metric_labels = metrics
        powers = {name: values[0] for name, values in candidates.items() if len(values) == 1}
        self.state.power_legend = (
            f"{'β' if self.band == 'beta' else 'HFA'} · {min(powers.values()):.4g} 至 "
            f"{max(powers.values()):.4g} {readings[0].unit}"
        ) if powers else ""
        measured = self.analysis_rows[0]["signed_distance_mm"] if self.analysis_rows else {}
        structures = list(measured or self.distance_fields)
        if self.scatter_structure not in structures:
            self.scatter_structure = structures[0] if structures else ""
        axis = self.scatter_structure
        self.state.scatter_structures = structures
        self.state.scatter_structure = axis
        pairs = [(row["signed_distance_mm"].get(axis), powers.get(row["contact"]), row["contact"])
                 for row in self.analysis_rows]
        pairs = [(x, y, name) for x, y, name in pairs if x is not None and y is not None]
        self.state.scatter = []
        if pairs and powers:
            min_x, max_x = min(row[0] for row in pairs), max(row[0] for row in pairs)
            min_y, max_y = min(row[1] for row in pairs), max(row[1] for row in pairs)
            self.state.scatter = [
                {"name": name, "left": 8 + 84 * ((x - min_x) / (max_x - min_x) if max_x != min_x else .5),
                 "top": 92 - 84 * ((y - min_y) / (max_y - min_y) if max_y != min_y else .5),
                 "label": f"{name} · {x:.2f} mm · {y:.4g}"}
                for x, y, name in pairs
            ]
            self.state.scatter_extent = (
                f"{min_x:.2f} 至 {max_x:.2f} mm · "
                f"{min_y:.4g} 至 {max_y:.4g} {readings[0].unit}"
            )
            self.state.scatter_axis = axis + "距离 × " + ("β" if self.band == "beta" else "HFA")
        return powers

    def change_power_view(self, window, band):
        self.power_window = window
        self.band = band
        self.refresh()

    def change_scatter_structure(self, structure):
        self.scatter_structure = structure
        self.refresh()

    def set_line_preset(self, hz):
        self.state.line_hz = float(hz)

    def stop_replay(self):
        self.playing = False
        self.state.signal_playing = False
        self.signal_generation += 1

    def refresh_signal_span(self):
        if self.recording is None:
            return
        interval = mapped_interval(self.recording, self.channel_mapping, self.project.active)
        self.state.signal_mapped = interval is not None
        self.state.signal_span = (f"当前摆位录制区间 {interval[0]:g}–{interval[1]:g} s"
                                  if interval else "当前摆位未关联录制")
        if self.signal_placement_id != self.project.active:
            self.signal_placement_id = self.project.active
            self.state.signal_status = ""
            if interval is not None:
                self.state.signal_start = interval[0]
                self.state.signal_length = min(5., interval[1] - interval[0])

    def signal_config(self, beta_low, beta_high, hfa_low, hfa_high, welch, line, scale):
        config = replace(
            self.analysis_config, beta_hz=(float(beta_low), float(beta_high)),
            hfa_hz=(float(hfa_low), float(hfa_high)), welch_seconds=float(welch),
            line_hz=float(line), normalization=scale,
        )
        if config != self.analysis_config:
            self.analysis_config = config
            self.state.analysis_config_id = config.config_id
            self.invalidate_analysis()
        return config

    async def run_signal_window(self, start, stop, config):
        if self.state.signal_busy:
            return False
        placement = self.placement
        generation = self.signal_generation
        with self.state:
            self.state.signal_busy = True
            self.state.signal_status = "正在从本地文件读取频谱窗口。"
        try:
            powers = await asyncio.to_thread(
                compute_powers, self.recording, placement, self.channel_mapping, start, stop, config
            )
            if generation != self.signal_generation:
                return False
            distances = (await asyncio.to_thread(
                spatial_metrics, placement, self.distance_fields, self.case.layers, config
            )) if self.distance_fields else []
            if generation != self.signal_generation:
                return False
            with self.state:
                self.powers = self.external_powers + powers
                row = powers[0]
                self.power_window = self.power_label(row)
                self.analysis_rows = distances
                record_analysis(self.workspace / "analysis", self.case, placement, config, distances, powers)
                self.state.signal_status = f"{row.start_s:g}–{row.end_s:g} s · 已计算 {len(powers)} 个导联 · {row.unit}"
                self.refresh()
            return True
        except (ValueError, OSError) as exc:
            if generation == self.signal_generation:
                with self.state:
                    self.state.signal_status = f"无法读取当前片段。{exc}"
                    self.report(self.state.signal_status, "error")
            return False
        finally:
            with self.state:
                self.state.signal_busy = False

    async def signal_action(self, replay, start, length, *settings):
        if self.playing:
            self.stop_replay()
            return
        if self.state.signal_busy:
            return
        try:
            start, length, interval = validate_signal_window(
                start, length, self.recording, self.channel_mapping, self.project.active,
            )
            config = self.signal_config(*settings)
        except (ValueError, TypeError) as exc:
            self.report(f"频谱配置无效。{exc}", "error")
            return
        if not replay:
            await self.run_signal_window(start, min(start + length, interval[1]), config)
            return
        with self.state:
            self.playing = self.state.signal_playing = True
        generation = self.signal_generation
        try:
            while self.playing and generation == self.signal_generation and start + config.welch_seconds <= interval[1] + 1e-8:
                if not await self.run_signal_window(start, min(start + length, interval[1]), config):
                    break
                await asyncio.sleep(min(length, 1.))
                start += min(length, 1.)
                if self.playing and generation == self.signal_generation:
                    with self.state:
                        self.state.signal_start = round(start, 4)
        finally:
            if generation == self.signal_generation:
                with self.state:
                    self.stop_replay()

    def set_analysis_config(self, sampling, threshold, distance_kind):
        auto_switched = False
        if distance_kind == "geodesic" and sampling != "pial":
            sampling = "pial"
            auto_switched = True
        try:
            config = replace(self.analysis_config, sampling=sampling, peri_tumor_mm=float(threshold),
                             distance_kind=distance_kind)
        except (ValueError, TypeError) as exc:
            self.state.distance_sampling = self.analysis_config.sampling
            self.state.distance_kind = self.analysis_config.distance_kind
            self.state.peri_mm = self.analysis_config.peri_tumor_mm
            self.report(f"分析配置无效。{exc}", "error")
            return False
        self.state.distance_sampling = config.sampling
        self.state.distance_kind = config.distance_kind
        self.state.peri_mm = config.peri_tumor_mm
        if config != self.analysis_config:
            self.analysis_config = config
            self.state.analysis_config_id = config.config_id
            self.invalidate_analysis()
            self.refresh()
        if auto_switched:
            self.report("皮层测地距离已自动切换为「皮层投影点」取样。")
        return True

    async def calculate_distances(self, sampling, threshold, distance_kind):
        if self.state.busy_distance:
            return
        if not self.set_analysis_config(sampling, threshold, distance_kind):
            return
        with self.state:
            self.state.busy_distance = True
            self.report("正在计算掩膜的毫米距离场。")
        try:
            if not self.distance_fields:
                self.distance_fields = await asyncio.to_thread(build_fields, self.case.masks, self.case.measurement_surfaces)
            placement, config = self.placement, self.analysis_config
            rows = await asyncio.to_thread(spatial_metrics, placement, self.distance_fields, self.case.layers, config)
            if replace(self.placement, selected="") != replace(placement, selected="") or config != self.analysis_config:
                return
            with self.state:
                self.analysis_rows = rows
                path = record_analysis(
                    self.workspace / "analysis", self.case, self.placement, self.analysis_config,
                    self.analysis_rows, self.selected_power_rows(),
                )
                self.state.analysis_state = f"分析结果已保存 · {path.name}"
                self.refresh()
                self.report("已计算有符号距离。负值表示在掩膜内。")
        except (ValueError, OSError) as exc:
            with self.state:
                self.report(f"无法计算距离。{exc}", "error")
        finally:
            with self.state:
                self.state.busy_distance = False

    def toggle_layer(self, layer_id, visible):
        visible = bool(visible)
        prev_visible = bool(self.scene.layers[layer_id].GetVisibility()) if layer_id in self.scene.layers else None
        self.scene.layers[layer_id].SetVisibility(visible)
        self.state.layers = [{**item, "visible": visible} if item["id"] == layer_id else item
                             for item in self.state.layers]
        self._sync_layers_summary()
        if layer_id in self.envelope_boundaries and prev_visible != visible:
            self._invalidate_dynamic_slice_masks(schedule_refresh=True)
        if self.state.adjusting_array and layer_id == self.template_layer and not visible:
            self.cancel_array_adjustment()
            return
        self.sync_surface_picking()
        self.refresh_registration_candidate(self.placement.contact(self.placement.selected))
        self.view.update()

    def change_layer_opacity(self, layer_id, opacity):
        value = float(opacity)
        if layer_id in self.scene.layers and 0 <= value <= 1:
            self.scene.set_layer_opacity(layer_id, value)
            self.state.layers = [{**item, "opacity": value} if item["id"] == layer_id else item
                                 for item in self.state.layers]
            self.view.update()
            if hasattr(self, "multiview"):
                self.multiview.on_layers_updated()

    def change_layer_color(self, layer_id, color):
        if layer_id not in self.scene.layers or not isinstance(color, str) or not HEX_COLOR.fullmatch(color):
            return
        normalized = color.lower()
        self.scene.set_layer_color(layer_id, normalized)
        self.state.layers = [{**item, "color": normalized} if item["id"] == layer_id else item
                             for item in self.state.layers]
        self.view.update()
        if hasattr(self, "multiview"):
            self.multiview.on_layers_updated()

    def toggle_layer_wireframe(self, layer_id):
        if layer_id not in self.scene.layers or layer_id in self.scene.volume_layers:
            return
        current = next((bool(item.get("wireframe")) for item in self.state.layers if item["id"] == layer_id), False)
        enabled = not current
        self.scene.set_layer_wireframe(layer_id, enabled)
        self.state.layers = [{**item, "wireframe": enabled} if item["id"] == layer_id else item
                             for item in self.state.layers]
        self.view.update()

    def toggle_grid_links(self, visible):
        self.show_grid_links = bool(visible)
        self.state.show_grid_links = self.show_grid_links
        displayed = self.array_preview.select(self.placement.selected) if self.array_preview is not None else self.placement
        self.scene.sync(displayed, self.state.editing, show_grid_links=self.show_grid_links)
        self.view.update()

    @staticmethod
    def _infer_layer_hemisphere(layer):
        hemi = str(getattr(layer, "hemisphere", "") or "").strip().lower()
        if hemi in ("lh", "rh"):
            return hemi
        lid = str(getattr(layer, "layer_id", "") or "").lower()
        label = str(getattr(layer, "label", "") or "")
        if lid.startswith("lh") or "lh." in lid or "左半球" in label:
            return "lh"
        if lid.startswith("rh") or "rh." in lid or "右半球" in label:
            return "rh"
        return ""

    @classmethod
    def _discover_cortical_layers(cls, case):
        result = {}
        for layer in getattr(case, "layers", ()) or ():
            if getattr(layer, "placement_surface", False):
                continue
            annots = getattr(layer, "parcellations", ()) or ()
            hemi = cls._infer_layer_hemisphere(layer)
            lid = str(layer.layer_id or "").lower()
            label = str(layer.label or "")
            is_cortex = bool(
                annots
                or hemi in ("lh", "rh")
                or "pial" in lid
                or "white" in lid
                or "皮层" in label
                or "白质" in label
            )
            if is_cortex:
                result[layer.layer_id] = layer
        return result

    def _available_parcellation_atlases(self):
        atlases = {}
        for by_atlas in self.parcellations.values():
            for atlas_id, parc in by_atlas.items():
                atlases.setdefault(atlas_id, parc.label)
        return [{"id": atlas_id, "label": label} for atlas_id, label in atlases.items()]

    def _active_atlas_surfaces(self, *, prefer_pial=False):
        atlas_id = str(self.state.parcellation_atlas or "")
        if not atlas_id:
            return []
        all_matches = []
        pial_matches = []
        for layer_id, layer in self.cortical_layers.items():
            parc = self.parcellations.get(layer_id, {}).get(atlas_id)
            if parc is None:
                continue
            entry = (layer_id, layer.mesh, parc)
            all_matches.append(entry)
            if "pial" in layer_id.lower() or "皮层" in str(layer.label or ""):
                pial_matches.append(entry)
        if prefer_pial and pial_matches:
            return pial_matches
        return all_matches

    def _recompute_contact_regions(self):
        surfaces = self._active_atlas_surfaces(prefer_pial=True)
        if not surfaces:
            self._contact_regions = {}
            return
        try:
            self._contact_regions = compute_contact_regions(self.placement, surfaces)
        except ValueError:
            self._contact_regions = {}

    def _apply_parcellation_visuals(self, *, recolor_only=False, update_view=True):
        atlases = self._available_parcellation_atlases()
        self.state.parcellation_atlases = atlases
        self.state.parcellation_available = bool(atlases)
        if not atlases:
            self.state.parcellation_atlas = ""
            self.state.parcellation_enabled = False
            self.state.parcellation_legend = []
            self.state.parcellation_highlight = ""
            self._contact_regions = {}
            return
        atlas_ids = [item["id"] for item in atlases]
        if self.state.parcellation_atlas not in atlas_ids:
            self.state.parcellation_atlas = atlas_ids[0]
        atlas_id = self.state.parcellation_atlas
        palette = self.state.parcellation_palette if self.state.parcellation_palette in ("muted", "vivid") else "muted"
        highlight = str(self.state.parcellation_highlight or "").strip() or None
        enabled = bool(self.state.parcellation_enabled)

        active_parcs = []
        for layer_id, layer in self.cortical_layers.items():
            parc = self.parcellations.get(layer_id, {}).get(atlas_id)
            if parc is None:
                self.scene.set_layer_parcellation_visible(layer_id, False)
                continue
            active_parcs.append(parc)
            cached = self._parcellation_cache.get(layer_id)
            if cached is None:
                display_mesh, cell_vidx = prepare_parcellated_surface(
                    layer.mesh, parc, max_faces=68000, palette=palette, highlight_region=highlight,
                )
                self._parcellation_cache[layer_id] = (display_mesh, cell_vidx)
                self.scene.set_layer_parcellation_mesh(layer_id, display_mesh, visible=enabled)
            else:
                display_mesh, cell_vidx = cached
                rgb = recolor_parcellated_surface(
                    display_mesh, cell_vidx, parc, palette=palette, highlight_region=highlight,
                )
                if layer_id in self.scene.parcellated_layers:
                    if not self.scene.update_layer_parcellation_rgb(layer_id, rgb, visible=enabled):
                        self.scene.set_layer_parcellation_mesh(layer_id, display_mesh, visible=enabled)
                else:
                    self.scene.set_layer_parcellation_mesh(layer_id, display_mesh, visible=enabled)

        self._applied_parcellation_atlas = atlas_id
        self._applied_parcellation_palette = palette
        self.state.parcellation_legend = get_parcellation_legend(active_parcs, palette=palette) if active_parcs else []
        self._recompute_contact_regions()
        if update_view and hasattr(self, "view"):
            self.view.update()
        if hasattr(self, "multiview"):
            self.multiview.on_parcellation_updated()

    def toggle_parcellation(self, enabled):
        if not self.state.parcellation_available:
            return
        flag = bool(enabled)
        self.state.parcellation_enabled = flag
        atlas_id = str(self.state.parcellation_atlas or "")
        for layer_id in self.cortical_layers:
            has_active = atlas_id in self.parcellations.get(layer_id, {})
            self.scene.set_layer_parcellation_visible(layer_id, flag and has_active)
        if hasattr(self, "view"):
            self.view.update()
        if hasattr(self, "multiview"):
            self.multiview.on_parcellation_updated(enabled=flag)
        self.report("已开启皮层脑区分区着色。" if flag else "已关闭皮层脑区着色，恢复纯色显示。")

    def select_parcellation_atlas(self, atlas_id):
        atlas_id = str(atlas_id or "").strip()
        if not atlas_id:
            return
        # Note: Vue v-model updates state.parcellation_atlas BEFORE @change fires, so compare against _applied_parcellation_atlas.
        if atlas_id == self._applied_parcellation_atlas and self.state.parcellation_atlas == atlas_id:
            return
        self.state.parcellation_atlas = atlas_id
        self.state.parcellation_highlight = ""
        self._apply_parcellation_visuals(recolor_only=True, update_view=True)
        self.refresh(selection_only=True, previous=self.placement.selected)
        atlas_label = next(
            (item["label"] for item in (self.state.parcellation_atlases or ()) if item["id"] == atlas_id),
            atlas_id,
        )
        self.report(f"已切换皮层脑区图谱：{atlas_label}（{len(self.state.parcellation_legend)} 个脑区）。")

    def select_parcellation_palette(self, palette):
        mode = str(palette or "muted").strip()
        if mode not in ("muted", "vivid"):
            return
        if mode == self._applied_parcellation_palette and self.state.parcellation_palette == mode:
            return
        self.state.parcellation_palette = mode
        self._apply_parcellation_visuals(recolor_only=True, update_view=True)
        self.report("已切换为柔和解剖配色。" if mode == "muted" else "已切换为 FreeSurfer 原始脑区配色。")

    def toggle_parcellation_highlight(self, region_name):
        target = str(region_name or "").strip()
        if not target or target == self.state.parcellation_highlight:
            self.state.parcellation_highlight = ""
        else:
            self.state.parcellation_highlight = target
            if not self.state.parcellation_enabled and self.state.parcellation_available:
                self.state.parcellation_enabled = True
        self._apply_parcellation_visuals(recolor_only=True, update_view=True)
        if self.state.parcellation_highlight:
            self.report(f"已高亮皮层脑区：{self.state.parcellation_highlight}（再次点击恢复全部脑区）。")
        else:
            self.report("已恢复全部皮层脑区着色。")

    def import_surface_annot(self, layer_id, path_text):
        layer_id = str(layer_id or "").strip()
        raw_path = str(path_text or "").strip().strip('"').strip("'")
        if not layer_id or layer_id not in self.cortical_layers:
            self.report("请先选择要挂载 .annot 的目标皮层表面。", "error")
            return
        if not raw_path:
            self.report("请输入本地 FreeSurfer .annot 文件路径。", "error")
            return
        annot_path = Path(raw_path)
        if not annot_path.is_file():
            self.report(f"找不到注释文件：{annot_path}", "error")
            return
        layer = self.cortical_layers[layer_id]
        hemi = self._infer_layer_hemisphere(layer)
        try:
            parc = load_surface_annot_file(layer.mesh, annot_path, hemisphere=hemi)
        except (ValueError, OSError) as exc:
            self.report(f"载入 .annot 失败：{exc}", "error")
            return
        self.parcellations.setdefault(layer_id, {})[parc.atlas_id] = parc
        self.state.parcellation_atlas = parc.atlas_id
        self.state.parcellation_enabled = True
        self.state.parcellation_highlight = ""
        self._apply_parcellation_visuals(recolor_only=False, update_view=True)
        self.refresh()
        self.report(f"已为「{layer.label}」载入脑区注释 {parc.label}（{len(self.state.parcellation_legend)} 个脑区）。")

    def _any_t1_slice_visible(self):
        return bool(self.state.t1_slice_0 or self.state.t1_slice_1 or self.state.t1_slice_2)

    def _ensure_t1_volume(self):
        if self.t1_volume is None and self.case.reference_image is not None:
            self.t1_volume = build_t1_volume_3d(self.case)
        return self.t1_volume

    def _init_t1_volume_state(self):
        volume = self.t1_volume
        if volume is None or not volume.valid:
            return False
        if not self.state.t1_slices_ready:
            indices = volume.default_indices
            contact = self.placement.contact(self.placement.selected)
            if contact.xyz_mm is not None:
                mapped = volume.point_to_indices(contact.xyz_mm)
                if mapped is not None:
                    indices = mapped
            for axis in range(3):
                self.state[f"t1_max_{axis}"] = max(0, volume.shape[axis] - 1)
                self.state[f"t1_idx_{axis}"] = indices[axis]
                self.state[f"t1_mm_{axis}"] = f"{volume.index_to_mm(axis, indices[axis]):.1f} mm"
            self.state.t1_slices_ready = True
        return True

    def _sync_t1_slice(self, axis):
        visible = bool(self.state[f"t1_slice_{axis}"])
        if not visible or self.t1_volume is None or not self.t1_volume.valid:
            self.scene.set_t1_slice(axis, None, None, None, visible=False)
            return
        idx = int(self.state[f"t1_idx_{axis}"])
        idx = min(max(idx, 0), self.t1_volume.shape[axis] - 1)
        self.state[f"t1_idx_{axis}"] = idx
        self.state[f"t1_mm_{axis}"] = f"{self.t1_volume.index_to_mm(axis, idx):.1f} mm"
        corners, tcoords, rgb = self.t1_volume.slice_quad(axis, idx)
        self.scene.set_t1_slice(axis, corners, tcoords, rgb, opacity=self.state.t1_slice_opacity, visible=True)

    def _center_t1_slices_sync(self):
        if self.t1_volume is None or not self.t1_volume.valid:
            return False
        contact = self.placement.contact(self.placement.selected)
        if contact.xyz_mm is None:
            return False
        indices = self.t1_volume.point_to_indices(contact.xyz_mm)
        if indices is None:
            return False
        for axis in range(3):
            self.state[f"t1_idx_{axis}"] = indices[axis]
            self.state[f"t1_mm_{axis}"] = f"{self.t1_volume.index_to_mm(axis, indices[axis]):.1f} mm"
            if self.state[f"t1_slice_{axis}"]:
                self._sync_t1_slice(axis)
        self.view.update()
        return True

    async def toggle_all_t1_slices(self):
        if not self.has_t1_3d or self.state.t1_3d_busy:
            return
        turn_on = not self._any_t1_slice_visible()
        if not turn_on:
            with self.state:
                for axis in range(3):
                    self.state[f"t1_slice_{axis}"] = False
                    self.scene.set_t1_slice(axis, None, None, None, visible=False)
                self.view.update()
                self.report("已隐藏三维 T1 切面。")
            return
        with self.state:
            self.state.t1_3d_busy = True
            self.report("正在准备三维 T1 正交切面。")
        try:
            volume = await asyncio.to_thread(self._ensure_t1_volume)
            if volume is None or not volume.valid:
                raise ValueError("参考 T1 影像缺少可用体素强度。")
            with self.state:
                self._init_t1_volume_state()
                for axis in range(3):
                    self.state[f"t1_slice_{axis}"] = True
                    self._sync_t1_slice(axis)
                self.view.update()
                self.report("已在三维视口叠加 T1 矢状/冠状/轴向正交切面。")
        except (ValueError, OSError) as exc:
            with self.state:
                self.report(f"无法显示三维 T1 切面。{exc}", "error")
        finally:
            with self.state:
                self.state.t1_3d_busy = False

    async def toggle_t1_slice(self, axis, visible):
        axis = int(axis)
        visible = bool(visible)
        if not self.has_t1_3d or axis not in (0, 1, 2):
            return
        if visible and self.t1_volume is None:
            if self.state.t1_3d_busy:
                return
            with self.state:
                self.state.t1_3d_busy = True
            try:
                volume = await asyncio.to_thread(self._ensure_t1_volume)
                if volume is None or not volume.valid:
                    raise ValueError("参考 T1 影像缺少可用体素强度。")
                with self.state:
                    self._init_t1_volume_state()
            except (ValueError, OSError) as exc:
                with self.state:
                    self.state[f"t1_slice_{axis}"] = False
                    self.report(f"无法显示三维 T1 切面。{exc}", "error")
                return
            finally:
                with self.state:
                    self.state.t1_3d_busy = False
        with self.state:
            self.state[f"t1_slice_{axis}"] = visible
            self._sync_t1_slice(axis)
            self.view.update()

    def move_t1_slice(self, axis, index):
        axis = int(axis)
        if self.t1_volume is None or not self.t1_volume.valid or axis not in (0, 1, 2):
            return
        try:
            idx = int(index)
        except (ValueError, TypeError):
            return
        self.state[f"t1_idx_{axis}"] = min(max(idx, 0), self.t1_volume.shape[axis] - 1)
        if self.state[f"t1_slice_{axis}"]:
            self._sync_t1_slice(axis)
            self.view.update()
        else:
            self.state[f"t1_mm_{axis}"] = f"{self.t1_volume.index_to_mm(axis, self.state[f't1_idx_{axis}']):.1f} mm"

    def change_t1_slice_opacity(self, opacity):
        try:
            value = float(opacity)
        except (ValueError, TypeError):
            return
        if 0 <= value <= 1:
            self.state.t1_slice_opacity = value
            self.scene.set_t1_slice_opacity(value)
            self.view.update()

    def toggle_t1_follow_contact(self, enabled):
        self.state.t1_follow_contact = bool(enabled)
        if self.state.t1_follow_contact and self._any_t1_slice_visible():
            self._center_t1_slices_sync()

    def center_t1_on_contact(self):
        if not self._center_t1_slices_sync():
            self.report("当前触点没有位于 T1 范围内的三维坐标。", "error")

    def _extract_t1_full_surface(self):
        if self.t1_full_surface is None:
            volume = self._ensure_t1_volume()
            self.t1_full_surface = (
                volume.build_3d_surface() if volume is not None else build_t1_3d_surface(self.case)
            )
        return self.t1_full_surface

    def _extract_t1_brain_surface(self):
        if self.t1_brain_surface is None:
            self.t1_brain_surface = build_t1_brain_surface(self.case)
        return self.t1_brain_surface

    def _t1_layer_style(self):
        existing = next((item for item in self.state.layers if item["id"] == T1_SURFACE_LAYER_ID), None)
        if existing is not None:
            return (
                existing["color"],
                float(existing["opacity"]),
                bool(existing.get("visible", True)),
                bool(existing.get("wireframe", False)),
            )
        return T1_SURFACE_COLOR, T1_SURFACE_OPACITY, True, False

    def _apply_t1_surface_mesh(self, mesh, *, brain_only: bool):
        color, opacity, visible, wireframe = self._t1_layer_style()
        label = "T1 脑表面" if brain_only else "T1 三维模型"
        self.scene.add_static_layer(
            T1_SURFACE_LAYER_ID, mesh, color=color, opacity=opacity,
            visible=visible, wireframe=wireframe,
        )
        entry = {
            "id": T1_SURFACE_LAYER_ID, "label": label, "color": color,
            "opacity": opacity, "visible": visible, "wireframe": wireframe,
        }
        if any(item["id"] == T1_SURFACE_LAYER_ID for item in self.state.layers):
            self.state.layers = self._organize_layers([
                entry if item["id"] == T1_SURFACE_LAYER_ID else item for item in self.state.layers
            ])
        else:
            self.state.layers = self._organize_layers([*self.state.layers, entry])
        self.state.t1_surface_loaded = True
        self.state.t1_brain_only = bool(brain_only)
        self._sync_layers_summary()
        if hasattr(self, "multiview"):
            self.multiview.on_layers_updated(added_layer_ids=(T1_SURFACE_LAYER_ID,))

    async def load_t1_3d_surface(self):
        layer_id = T1_SURFACE_LAYER_ID
        if not self.has_t1_3d or self.state.t1_3d_busy:
            return
        if layer_id in self.scene.layers:
            self.toggle_layer(layer_id, True)
            self.report("T1 三维模型已加载，可在上方图层栏调整开关与不透明度。")
            return
        with self.state:
            self.state.t1_3d_busy = True
            self.report("正在从参考 T1 生成三维模型表面。")
        try:
            mesh = await asyncio.to_thread(self._extract_t1_full_surface)
            with self.state:
                self._init_t1_volume_state()
                self._apply_t1_surface_mesh(mesh, brain_only=False)
                self.view.update()
                self.report("已叠加 T1 三维模型，可在图层列表调节不透明度或开关。")
        except (ValueError, OSError) as exc:
            with self.state:
                self.report(f"无法生成 T1 三维模型。{exc}", "error")
        finally:
            with self.state:
                self.state.t1_3d_busy = False

    async def toggle_t1_brain_surface(self):
        if not self.has_t1_3d or self.state.t1_3d_busy or T1_SURFACE_LAYER_ID not in self.scene.layers:
            return
        target_brain_only = not bool(self.state.t1_brain_only)
        with self.state:
            self.state.t1_3d_busy = True
            self.report(
                "正在从脑掩膜生成 T1 脑表面。"
                if target_brain_only else "正在切换回完整 T1 三维模型。"
            )
        try:
            extractor = self._extract_t1_brain_surface if target_brain_only else self._extract_t1_full_surface
            mesh = await asyncio.to_thread(extractor)
            with self.state:
                self._apply_t1_surface_mesh(mesh, brain_only=target_brain_only)
                self.view.update()
                self.report(
                    "已切换为仅显示 T1 脑表面。"
                    if target_brain_only else "已恢复显示完整 T1 三维模型。"
                )
        except (ValueError, OSError) as exc:
            with self.state:
                self.report(f"无法切换 T1 脑表面。{exc}", "error")
        finally:
            with self.state:
                self.state.t1_3d_busy = False

    @staticmethod
    def _legacy_overlay_options(case):
        options = []
        if case.brain is not None:
            options.append({"id": "brain", "label": "脑掩膜"})
        mask_labels = {item.label for item in case.masks}
        if "病灶掩膜" in mask_labels:
            options.append({"id": "tumor", "label": "病灶掩膜"})
        if "血管掩膜" in mask_labels:
            options.append({"id": "vascular", "label": "血管掩膜"})
        return options

    @staticmethod
    def _format_source_kind(source_kind):
        mapping = {
            "acquired": "来源：实采序列",
            "synthetic": "来源：合成序列（仅辅助核对）",
            "derived": "来源：派生掩膜",
        }
        return mapping.get(str(source_kind or "").lower(), "")

    def _vascular_method_label(self, method_id=None):
        target = method_id if method_id is not None else self.state.vascular_method
        return next(
            (item["label"] for item in (self.state.vascular_methods or ()) if item["id"] == target),
            str(target or ""),
        )

    def _vascular_layer_style(self):
        existing = next((item for item in self.state.layers if item["id"] == VASCULAR_LAYER_ID), None)
        if existing is not None:
            return existing["color"], float(existing["opacity"]), bool(existing.get("wireframe"))
        return VASCULAR_SURFACE_COLOR, VASCULAR_SURFACE_OPACITY, False

    def _vascular_slider_bounds(self, info, mode=None):
        if info is None:
            return 0., 1., .2, .01
        effective_mode = mode if mode is not None else self.state.vascular_render_mode
        if effective_mode != "surface" and info.get("continuous_available"):
            return (
                info["continuous_min"],
                info["continuous_max"],
                info["continuous_default_lower"],
                info["continuous_step"],
            )
        return info["min"], info["max"], info["default"], info["step"]

    def _sync_vascular_slider_bounds(self, mode=None):
        info = self.vascular_info
        if info is None:
            return
        low, high, default, step = self._vascular_slider_bounds(info, mode=mode)
        self.state.vascular_min = low
        self.state.vascular_max = high
        self.state.vascular_threshold = default
        self.state.vascular_step = step

    def _sync_vascular_volume_state(self, info):
        self.vascular_info = info
        self.has_vascular_3d = info is not None
        self.has_vascular_continuous = bool(info and info.get("continuous_available"))
        self.state.has_vascular_3d = self.has_vascular_3d
        self.state.has_vascular_continuous = self.has_vascular_continuous
        if not self.has_vascular_continuous:
            self.state.vascular_render_mode = "surface"
        if info is not None:
            self._sync_vascular_slider_bounds()
            self.state.vascular_data_range = f'{info["data_min"]:g}–{info["data_max"]:g}'
        else:
            self.state.vascular_data_range = ""

    def _sync_vascular_search_state(self, search_info):
        self.vascular_search_info = search_info
        self.has_vascular_search = search_info is not None
        self.state.has_vascular_search = self.has_vascular_search
        outward_max = float(search_info.get("outward_max") or 0.) if search_info is not None else 0.
        self.has_vascular_outward = outward_max > 0.
        self.state.has_vascular_outward = self.has_vascular_outward
        self.state.vascular_outward_mm = 0.
        self.state.vascular_outward_min = 0.
        self.state.vascular_outward_max = outward_max if self.has_vascular_outward else 5.
        self.state.vascular_outward_step = .5
        if search_info is not None:
            self.state.vascular_search_depth = search_info["default"]
            self.state.vascular_search_min = search_info["min"]
            self.state.vascular_search_max = search_info["max"]
            self.state.vascular_search_step = search_info["step"]
            self.state.vascular_search_limited = bool(search_info.get("limited"))
        else:
            self.state.vascular_search_limited = False

    def _vascular_request_key(self):
        return (
            id(self.case),
            getattr(self.case, "active_vascular_method", None),
            self.state.vascular_render_mode,
            self._vascular_generation,
        )

    @staticmethod
    def _is_zero_outward(value) -> bool:
        if value is None:
            return True
        if isinstance(value, bool):
            return False
        try:
            parsed = float(value)
        except (TypeError, ValueError, OverflowError):
            return False
        return math.isfinite(parsed) and parsed == 0.0

    @staticmethod
    def _normalize_vascular_param(value):
        if value is None or isinstance(value, bool):
            return value
        try:
            parsed = float(value)
        except (TypeError, ValueError, OverflowError):
            return value
        return parsed if math.isfinite(parsed) else value

    def _upsert_vascular_layer_entry(self, label, color, opacity, wireframe, *, is_volume):
        entry = {
            "id": VASCULAR_LAYER_ID, "label": label, "color": color,
            "opacity": opacity, "visible": True, "wireframe": bool(wireframe) and not is_volume,
            "is_volume": bool(is_volume),
        }
        if any(item["id"] == VASCULAR_LAYER_ID for item in self.state.layers):
            self.state.layers = self._organize_layers([
                entry if item["id"] == VASCULAR_LAYER_ID else item for item in self.state.layers
            ])
        else:
            self.state.layers = self._organize_layers([*self.state.layers, entry])
        self.state.vascular_loaded = True
        self._sync_layers_summary()

    def _format_vascular_volume_stats(self, volume, *, depth_mm=None, outward_mm=0., render_mode="volume"):
        mode_tag = "连续 MIP" if render_mode == "mip" else "连续体渲染"
        method_label = self._vascular_method_label()
        parts = [f"{mode_tag}（{method_label}）" if method_label else mode_tag]
        if depth_mm is not None:
            parts.append(f"深度 ≤ {depth_mm:g} mm")
        outward_val = float(outward_mm or 0.)
        if outward_val > 0.:
            parts.append(f"外扩 ≤ {outward_val:g} mm")
        parts.append(f"区间 {volume.lower:g}–{volume.upper:g}")
        parts.append(f"{volume.voxels:,} 体素")
        return " · ".join(parts)

    def _apply_vascular_volume(self, volume, *, depth_mm=None, outward_mm=0., render_mode=None):
        mode = render_mode or self.state.vascular_render_mode or "volume"
        blend_mode = "mip" if mode == "mip" else "composite"
        color, opacity, _wireframe = self._vascular_layer_style()
        method_label = self._vascular_method_label()
        base_label = self.vascular_info["label"] if self.vascular_info else "血管模态"
        label = f"{base_label} · {method_label}" if method_label else base_label
        if "vascular" in self.scene.layers:
            self.scene.remove_layer("vascular")
            self.state.layers = [item for item in self.state.layers if item["id"] != "vascular"]
        self.scene.add_volume_layer(
            VASCULAR_LAYER_ID, volume.grid, volume.affine,
            color=color, opacity=opacity, visible=True, blend_mode=blend_mode,
        )
        self._last_vascular_volume = volume
        self._upsert_vascular_layer_entry(label, color, opacity, False, is_volume=True)
        outward_val = float(outward_mm or 0.)
        if depth_mm is not None:
            self.state.vascular_search_depth = depth_mm
        elif self.vascular_search_info is not None:
            self.state.vascular_search_depth = self.vascular_search_info["default"]
        self.state.vascular_outward_mm = outward_val if outward_val > 0. else 0.
        self.state.vascular_threshold = volume.lower
        self.state.vascular_stats = self._format_vascular_volume_stats(
            volume, depth_mm=depth_mm, outward_mm=outward_val, render_mode=mode,
        )
        if hasattr(self, "multiview"):
            self.multiview.on_layers_updated(replaced_ids={"vascular": VASCULAR_LAYER_ID})

    def _apply_vascular_mesh(self, mesh, threshold, voxels, *, depth_mm=None, outward_mm=0.):
        color, opacity, wireframe = self._vascular_layer_style()
        method_label = self._vascular_method_label()
        base_label = self.vascular_info["label"] if self.vascular_info else "血管模态"
        label = f"{base_label} · {method_label}" if method_label else base_label
        # Avoid duplicate overlapping static 'vascular' actor in VTK plotter while keeping case.layers for distances.
        if "vascular" in self.scene.layers:
            self.scene.remove_layer("vascular")
            self.state.layers = [item for item in self.state.layers if item["id"] != "vascular"]
        self.scene.add_static_layer(
            VASCULAR_LAYER_ID, mesh, color=color, opacity=opacity,
            visible=True, wireframe=wireframe, max_faces=None,
        )
        self._last_vascular_volume = None
        self._upsert_vascular_layer_entry(label, color, opacity, wireframe, is_volume=False)
        outward_val = float(outward_mm or 0.)
        voxels_part = f" · {voxels:,} 体素" if voxels is not None else ""
        if depth_mm is not None or outward_val > 0. or threshold is not None:
            parts = []
            if depth_mm is not None:
                self.state.vascular_search_depth = depth_mm
                parts.append(f"深度 ≤ {depth_mm:g} mm")
            elif self.vascular_search_info is not None:
                self.state.vascular_search_depth = self.vascular_search_info["default"]
            self.state.vascular_outward_mm = outward_val if outward_val > 0. else 0.
            if outward_val > 0.:
                parts.append(f"外扩 ≤ {outward_val:g} mm")
            if threshold is not None:
                self.state.vascular_threshold = threshold
                parts.append(f"阈值 {threshold:g}")
            elif self.vascular_info is not None:
                self.state.vascular_threshold = self.vascular_info["default"]
            head = " · ".join(parts)
            self.state.vascular_stats = f"{head}{voxels_part} · {mesh.n_cells:,} 面"
        else:
            if self.vascular_info is not None:
                self.state.vascular_threshold = self.vascular_info["default"]
            if self.vascular_search_info is not None:
                self.state.vascular_search_depth = self.vascular_search_info["default"]
            self.state.vascular_outward_mm = 0.
            prefix = f"已保存结果（{method_label}）" if method_label else "已保存结果"
            self.state.vascular_stats = f"{prefix}{voxels_part} · {mesh.n_cells:,} 面"
        if hasattr(self, "multiview"):
            self.multiview.on_layers_updated(replaced_ids={"vascular": VASCULAR_LAYER_ID})

    def _init_vascular_surface(self):
        self._last_vascular_volume = None
        if self.has_vascular_continuous and self.state.vascular_render_mode != "surface":
            try:
                volume = build_vascular_continuous_volume(self.case)
            except (ValueError, OSError):
                self.state.vascular_render_mode = "surface"
                self._sync_vascular_slider_bounds(mode="surface")
            else:
                self._apply_vascular_volume(volume, render_mode=self.state.vascular_render_mode)
                return
        # Fallback to saved VTP / saved binary mask when no continuous vascular response volume is available.
        try:
            mesh, voxels = get_saved_vascular_surface(self.case)
        except (ValueError, OSError):
            if not self.has_vascular_3d:
                return
            try:
                mesh, applied, voxels = build_vascular_3d_surface(self.case, self.vascular_info["default"])
            except (ValueError, OSError):
                return
            self._apply_vascular_mesh(mesh, applied, voxels)
        else:
            self._apply_vascular_mesh(mesh, None, voxels)

    async def change_vascular_render_mode(self, mode):
        mode = str(mode or "").strip().lower()
        if mode not in ("volume", "mip", "surface") or self.state.vascular_3d_busy:
            return
        if mode != "surface" and not self.has_vascular_continuous:
            with self.state:
                self.state.vascular_render_mode = "surface"
                self.report("当前血管模态无连续响应体积，仅支持二值等值面显示。", "error")
            return
        prev_mode = self.state.vascular_render_mode
        if mode == prev_mode and self.state.vascular_loaded:
            return
        # Switching between continuous composite and continuous MIP updates transfer/blend state in-place.
        if mode in ("volume", "mip") and prev_mode in ("volume", "mip") and VASCULAR_LAYER_ID in self.scene.volume_layers:
            blend_mode = "mip" if mode == "mip" else "composite"
            self.scene.set_volume_blend_mode(VASCULAR_LAYER_ID, blend_mode)
            with self.state:
                self.state.vascular_render_mode = mode
                if getattr(self, "_last_vascular_volume", None) is not None:
                    self.state.vascular_stats = self._format_vascular_volume_stats(
                        self._last_vascular_volume,
                        depth_mm=self._applied_vascular_depth,
                        outward_mm=self._applied_vascular_outward,
                        render_mode=mode,
                    )
                self.view.update()
                if hasattr(self, "multiview"):
                    self.multiview.on_layers_updated()
                label = "连续 MIP 投影" if mode == "mip" else "连续体渲染"
                self.report(f"已切换三维血管显示方式为 {label}。")
            return

        self._vascular_generation += 1
        self._pending_vascular_request = None
        req_case = self.case
        depth_mm = self._applied_vascular_depth
        outward_mm = self._applied_vascular_outward
        with self.state:
            self.state.vascular_3d_busy = True
            self.state.vascular_render_mode = mode
        req_key = self._vascular_request_key()
        try:
            if mode != "surface":
                volume = await asyncio.to_thread(
                    build_vascular_continuous_volume,
                    req_case,
                    None,
                    depth_mm=depth_mm,
                    outward_mm=outward_mm,
                )
                if self._vascular_request_key() != req_key:
                    return
                with self.state:
                    self._applied_vascular_threshold = None
                    self._sync_vascular_slider_bounds(mode=mode)
                    self._apply_vascular_volume(
                        volume, depth_mm=depth_mm, outward_mm=outward_mm, render_mode=mode,
                    )
                    self.view.update()
                    label = "连续 MIP 投影" if mode == "mip" else "连续体渲染"
                    self.report(f"已切换三维血管显示方式为 {label}（{volume.voxels:,} 体素）。")
            else:
                if depth_mm is not None or not self._is_zero_outward(outward_mm):
                    effective_depth = (
                        depth_mm
                        if depth_mm is not None
                        else (self.vascular_search_info["default"] if self.vascular_search_info else 1.)
                    )
                    mesh, applied_threshold, voxels = await asyncio.to_thread(
                        build_vascular_search_surface,
                        req_case,
                        effective_depth,
                        None,
                        outward_mm=outward_mm,
                    )
                else:
                    try:
                        mesh, voxels = await asyncio.to_thread(get_saved_vascular_surface, req_case)
                        applied_threshold = None
                    except (ValueError, OSError):
                        mesh, applied_threshold, voxels = await asyncio.to_thread(
                            build_vascular_3d_surface, req_case,
                            self.vascular_info["default"] if self.vascular_info else None,
                        )
                if self._vascular_request_key() != req_key:
                    return
                with self.state:
                    self._applied_vascular_threshold = None
                    self._sync_vascular_slider_bounds(mode="surface")
                    self._apply_vascular_mesh(
                        mesh, applied_threshold, voxels,
                        depth_mm=depth_mm, outward_mm=outward_mm,
                    )
                    self.view.update()
                    self.report(f"已切换三维血管显示方式为二值等值面（{mesh.n_cells:,} 面）。")
        except (ValueError, OSError) as exc:
            if self._vascular_request_key() == req_key:
                with self.state:
                    self.state.vascular_render_mode = prev_mode
                    self._sync_vascular_slider_bounds(mode=prev_mode)
                    self.report(f"无法切换三维血管显示方式。{exc}", "error")
        finally:
            with self.state:
                self.state.vascular_3d_busy = False

    async def change_vascular_method(self, method):
        method = str(method or "").strip()
        if not method or self.state.vascular_3d_busy:
            return
        self._vascular_generation += 1
        self._pending_vascular_request = None
        requested_mode = self.state.vascular_render_mode
        with self.state:
            self.state.vascular_3d_busy = True
        try:
            def _switch():
                updated = select_vascular_method(self.case, method)
                info = get_vascular_volume_info(updated)
                search_info = get_vascular_search_info(updated)
                if requested_mode != "surface" and info and info.get("continuous_available"):
                    try:
                        volume = build_vascular_continuous_volume(updated)
                        return updated, ("volume", volume), info, search_info
                    except (ValueError, OSError):
                        pass
                mesh, voxels = get_saved_vascular_surface(updated, method)
                return updated, ("mesh", (mesh, voxels)), info, search_info

            updated_case, payload, info, search_info = await asyncio.to_thread(_switch)
            with self.state:
                self._vascular_generation += 1
                self._pending_vascular_request = None
                self._applied_vascular_threshold = None
                self._applied_vascular_depth = None
                self._applied_vascular_outward = 0.
                self.case = updated_case
                self.state.vascular_method = updated_case.active_vascular_method or method
                kind, data = payload
                if kind == "mesh" and requested_mode != "surface":
                    self.state.vascular_render_mode = "surface"
                self._sync_vascular_volume_state(info)
                self._sync_vascular_search_state(search_info)
                if kind == "volume":
                    self._apply_vascular_volume(
                        data, depth_mm=None, outward_mm=0., render_mode=self.state.vascular_render_mode,
                    )
                else:
                    mesh, voxels = data
                    self._apply_vascular_mesh(mesh, None, voxels, depth_mm=None, outward_mm=0.)
                self.has_distances = bool(self.case.masks or self.case.measurement_surfaces)
                self.distance_fields = {}
                self.invalidate_analysis()
                self._invalidate_slice_renderer()
                self.refresh()
                method_label = self._vascular_method_label(self.state.vascular_method)
                if kind == "volume":
                    mode_tag = "连续 MIP" if self.state.vascular_render_mode == "mip" else "连续体渲染"
                    self.report(f"已切换血管算法为 {method_label}（{mode_tag}，{data.voxels:,} 体素）。")
                else:
                    self.report(f"已切换血管算法为 {method_label}（从已保存的掩膜/VTP 载入）。")
            if self.state.auto_slices or self.state.slice_images:
                await self._render_slices(preserve_cursor=True)
        except (ValueError, OSError) as exc:
            with self.state:
                self.state.vascular_method = getattr(self.case, "active_vascular_method", None) or ""
                self.report(f"无法切换血管算法。{exc}", "error")
        finally:
            with self.state:
                self.state.vascular_3d_busy = False

    def set_vascular_threshold_input(self, value):
        try:
            parsed = float(value)
        except (ValueError, TypeError):
            return
        if not math.isfinite(parsed):
            return
        self.state.vascular_threshold = parsed

    def set_vascular_search_depth_input(self, value):
        try:
            parsed = float(value)
        except (ValueError, TypeError):
            return
        if not math.isfinite(parsed):
            return
        self.state.vascular_search_depth = parsed

    def set_vascular_outward_input(self, value):
        try:
            parsed = float(value)
        except (ValueError, TypeError):
            return
        if not math.isfinite(parsed):
            return
        self.state.vascular_outward_mm = parsed

    async def _run_vascular_preview_update(
        self,
        *,
        has_depth=False,
        depth_raw=None,
        has_threshold=False,
        threshold_raw=None,
        has_outward=False,
        outward_raw=None,
    ):
        if self.state.vascular_3d_busy:
            if self._vascular_worker_active:
                key = self._vascular_request_key()
                pending = self._pending_vascular_request
                if pending is None or pending["key"] != key:
                    pending = {
                        "key": key,
                        "has_depth": False,
                        "depth_raw": None,
                        "has_threshold": False,
                        "threshold_raw": None,
                        "has_outward": False,
                        "outward_raw": None,
                    }
                if has_depth:
                    pending["has_depth"] = True
                    pending["depth_raw"] = depth_raw
                if has_threshold:
                    pending["has_threshold"] = True
                    pending["threshold_raw"] = threshold_raw
                if has_outward:
                    pending["has_outward"] = True
                    pending["outward_raw"] = outward_raw
                self._pending_vascular_request = pending
            return

        cur_has_depth = has_depth
        cur_depth_raw = depth_raw
        cur_has_threshold = has_threshold
        cur_threshold_raw = threshold_raw
        cur_has_outward = has_outward
        cur_outward_raw = outward_raw
        last_attempted = None

        self._vascular_worker_active = True
        with self.state:
            self.state.vascular_3d_busy = True
        try:
            while True:
                req_key = self._vascular_request_key()
                req_case = self.case
                explicit_depth = cur_depth_raw if cur_has_depth else self._applied_vascular_depth
                target_threshold = cur_threshold_raw if cur_has_threshold else self._applied_vascular_threshold
                target_outward = cur_outward_raw if cur_has_outward else self._applied_vascular_outward
                zero_outward = self._is_zero_outward(target_outward)

                last_attempted = (
                    req_key,
                    self._normalize_vascular_param(explicit_depth),
                    self._normalize_vascular_param(target_threshold),
                    self._normalize_vascular_param(target_outward),
                )
                try:
                    render_mode = self.state.vascular_render_mode
                    if render_mode != "surface" and self.has_vascular_continuous:
                        outward_arg = 0. if zero_outward else target_outward
                        volume = await asyncio.to_thread(
                            build_vascular_continuous_volume,
                            req_case,
                            target_threshold,
                            depth_mm=explicit_depth,
                            outward_mm=outward_arg,
                        )
                        result_kind = "volume"
                        result_payload = volume
                    elif explicit_depth is not None or not zero_outward:
                        effective_depth = (
                            explicit_depth
                            if explicit_depth is not None
                            else (self.vascular_search_info["default"] if self.vascular_search_info else 1.)
                        )
                        outward_arg = 0. if zero_outward else target_outward
                        mesh, applied_threshold, voxels = await asyncio.to_thread(
                            build_vascular_search_surface,
                            req_case,
                            effective_depth,
                            target_threshold,
                            outward_mm=outward_arg,
                        )
                        result_kind = "mesh"
                        result_payload = (mesh, applied_threshold, voxels)
                    else:
                        mesh, applied_threshold, voxels = await asyncio.to_thread(
                            build_vascular_3d_surface, req_case, target_threshold,
                        )
                        result_kind = "mesh"
                        result_payload = (mesh, applied_threshold, voxels)
                except (ValueError, OSError) as exc:
                    if self._vascular_request_key() != req_key:
                        break
                    with self.state:
                        changed_count = sum(bool(flag) for flag in (cur_has_depth, cur_has_threshold, cur_has_outward))
                        if changed_count > 1:
                            prefix = "无法更新血管预览。"
                        elif cur_has_outward:
                            prefix = "无法更新血管脑外扩展。"
                        elif cur_has_depth:
                            prefix = "无法更新血管搜索深度。"
                        else:
                            prefix = "无法更新血管阈值。"
                        self.report(f"{prefix}{exc}", "error")
                else:
                    if self._vascular_request_key() != req_key:
                        break
                    with self.state:
                        applied_depth = float(explicit_depth) if explicit_depth is not None else None
                        applied_outward = 0. if zero_outward else float(target_outward)
                        if applied_depth is not None:
                            self._applied_vascular_depth = applied_depth
                        self._applied_vascular_outward = applied_outward
                        if result_kind == "volume":
                            volume = result_payload
                            if target_threshold is not None:
                                self._applied_vascular_threshold = float(volume.lower)
                            self._apply_vascular_volume(
                                volume,
                                depth_mm=applied_depth,
                                outward_mm=applied_outward,
                                render_mode=self.state.vascular_render_mode,
                            )
                            self.view.update()
                            summary_parts = []
                            if applied_depth is not None:
                                summary_parts.append(f"搜索深度 {applied_depth:g} mm")
                            if applied_outward > 0.:
                                summary_parts.append(f"脑外扩展 {applied_outward:g} mm")
                            summary_parts.append(f"显示下限 {volume.lower:g}")
                            joined = "、".join(summary_parts)
                            mode_tag = "连续 MIP" if self.state.vascular_render_mode == "mip" else "连续体渲染"
                            self.report(
                                f"血管三维{mode_tag}已更新：{joined}"
                                f"（{volume.voxels:,} 体素；2D 叠加与距离分析使用已保存结果）。"
                            )
                        else:
                            mesh, applied_threshold, voxels = result_payload
                            if target_threshold is not None and applied_threshold is not None:
                                self._applied_vascular_threshold = float(applied_threshold)
                            self._apply_vascular_mesh(
                                mesh, applied_threshold, voxels,
                                depth_mm=applied_depth, outward_mm=applied_outward,
                            )
                            self.view.update()
                            if applied_depth is not None or applied_outward > 0.:
                                summary_parts = []
                                if applied_depth is not None:
                                    summary_parts.append(f"搜索深度 {applied_depth:g} mm")
                                if applied_outward > 0.:
                                    summary_parts.append(f"脑外扩展 {applied_outward:g} mm")
                                if applied_threshold is not None:
                                    summary_parts.append(f"阈值 {applied_threshold:g}")
                                joined = "、".join(summary_parts)
                                self.report(
                                    f"血管三维预览已更新：{joined}"
                                    f"（{voxels:,} 体素，{mesh.n_cells:,} 面；2D 叠加与距离分析使用已保存结果）。"
                                )
                            elif applied_threshold is not None:
                                if target_threshold is None:
                                    self.report(
                                        f"已恢复默认血管阈值 {applied_threshold:g}（{voxels:,} 体素，{mesh.n_cells:,} 面）。"
                                    )
                                else:
                                    self.report(
                                        f"血管模态已更新：阈值 {applied_threshold:g}（{voxels:,} 体素，{mesh.n_cells:,} 面）。"
                                    )
                            else:
                                self.report("已恢复已保存的血管掩膜/表面。")

                pending = self._pending_vascular_request
                self._pending_vascular_request = None
                if pending is None or pending["key"] != self._vascular_request_key():
                    break
                cur_has_depth = pending["has_depth"]
                cur_depth_raw = pending["depth_raw"]
                cur_has_threshold = pending["has_threshold"]
                cur_threshold_raw = pending["threshold_raw"]
                cur_has_outward = pending["has_outward"]
                cur_outward_raw = pending["outward_raw"]
                next_depth = cur_depth_raw if cur_has_depth else self._applied_vascular_depth
                next_threshold = cur_threshold_raw if cur_has_threshold else self._applied_vascular_threshold
                next_outward = cur_outward_raw if cur_has_outward else self._applied_vascular_outward
                next_signature = (
                    self._vascular_request_key(),
                    self._normalize_vascular_param(next_depth),
                    self._normalize_vascular_param(next_threshold),
                    self._normalize_vascular_param(next_outward),
                )
                if next_signature == last_attempted:
                    break
        finally:
            self._vascular_worker_active = False
            self._pending_vascular_request = None
            with self.state:
                self.state.vascular_3d_busy = False

    async def apply_vascular_threshold(self, threshold=None):
        if not self.has_vascular_3d:
            return
        raw = self.state.vascular_threshold if threshold is None else threshold
        await self._run_vascular_preview_update(has_threshold=True, threshold_raw=raw)

    async def apply_vascular_search_depth(self, depth_mm=None):
        if not self.has_vascular_search:
            return
        raw = self.state.vascular_search_depth if depth_mm is None else depth_mm
        await self._run_vascular_preview_update(has_depth=True, depth_raw=raw)

    async def apply_vascular_outward(self, outward_mm=None):
        if not self.has_vascular_outward:
            return
        raw = self.state.vascular_outward_mm if outward_mm is None else outward_mm
        await self._run_vascular_preview_update(has_outward=True, outward_raw=raw)

    async def reset_vascular_threshold(self):
        if self.state.vascular_3d_busy:
            return
        self._vascular_generation += 1
        self._pending_vascular_request = None
        req_key = self._vascular_request_key()
        req_case = self.case
        with self.state:
            self.state.vascular_3d_busy = True
        try:
            if self.state.vascular_render_mode != "surface" and self.has_vascular_continuous:
                volume = await asyncio.to_thread(build_vascular_continuous_volume, req_case)
                if self._vascular_request_key() != req_key:
                    return
                with self.state:
                    self._applied_vascular_threshold = None
                    self._applied_vascular_depth = None
                    self._applied_vascular_outward = 0.
                    self._sync_vascular_slider_bounds(mode=self.state.vascular_render_mode)
                    if self.vascular_search_info is not None:
                        self.state.vascular_search_depth = self.vascular_search_info["default"]
                    self.state.vascular_outward_mm = 0.
                    self._apply_vascular_volume(
                        volume, depth_mm=None, outward_mm=0., render_mode=self.state.vascular_render_mode,
                    )
                    self.view.update()
                    mode_tag = "连续 MIP" if self.state.vascular_render_mode == "mip" else "连续体渲染"
                    self.report(f"已恢复默认三维血管{mode_tag}（{volume.voxels:,} 体素）。")
                return
            try:
                mesh, voxels = await asyncio.to_thread(get_saved_vascular_surface, req_case)
                applied = None
                restored_saved = True
            except (ValueError, OSError) as saved_exc:
                if not self.has_vascular_3d:
                    if self.has_vascular_search or self.state.vascular_loaded:
                        with self.state:
                            self.report(f"无法恢复已保存血管结果。{saved_exc}", "error")
                    return
                mesh, applied, voxels = await asyncio.to_thread(
                    build_vascular_3d_surface, req_case, self.vascular_info["default"],
                )
                restored_saved = False
            if self._vascular_request_key() != req_key:
                return
            with self.state:
                self._applied_vascular_threshold = None
                self._applied_vascular_depth = None
                self._applied_vascular_outward = 0.
                if self.vascular_info is not None:
                    self.state.vascular_threshold = self.vascular_info["default"]
                if self.vascular_search_info is not None:
                    self.state.vascular_search_depth = self.vascular_search_info["default"]
                self.state.vascular_outward_mm = 0.
                self._apply_vascular_mesh(mesh, applied, voxels, depth_mm=None, outward_mm=0.)
                self.view.update()
                if restored_saved:
                    self.report("已恢复已保存的血管掩膜/表面。")
                else:
                    self.report(
                        f"已恢复默认血管阈值 {applied:g}（{voxels:,} 体素，{mesh.n_cells:,} 面）。"
                    )
        except (ValueError, OSError) as exc:
            if self._vascular_request_key() == req_key:
                with self.state:
                    self.report(f"无法恢复默认血管结果。{exc}", "error")
        finally:
            with self.state:
                self.state.vascular_3d_busy = False

    @staticmethod
    def _same_dynamic_masks(masks_a, masks_b) -> bool:
        if len(masks_a) != len(masks_b):
            return False
        return all(
            l1 == l2 and m1 is m2 and c1 == c2
            for (l1, m1, c1), (l2, m2, c2) in zip(masks_a, masks_b)
        )

    def _clear_slice_display(self):
        self._displayed_slice_state = None
        self.state.slice_images = []
        for url_key in SLICE_URL_STATE_KEYS:
            self.state[url_key] = ""

    def _reusable_previous_point(self, renderer, space, dynamic_masks):
        state = self._displayed_slice_state
        if state is None:
            return None
        if (
            state["renderer"] is not renderer
            or state["space"] != space
            or len(self.state.slice_images) != 3
            or not all(bool(self.state[key]) for key in SLICE_URL_STATE_KEYS)
            or not self._same_dynamic_masks(state["dynamic_masks"], dynamic_masks)
        ):
            return None
        return state["point"]

    def _invalidate_dynamic_slice_masks(self, *, schedule_refresh=False):
        self.slice_generation += 1
        self._slice_epoch += 1
        self._pending_slice_browse = None
        self._displayed_slice_state = None
        if (
            schedule_refresh
            and self.case.reference_image is not None
            and (self.state.slice_images or self.state.auto_slices)
            and (self.state.slice_space or NATIVE_SPACE) == NATIVE_SPACE
        ):
            try:
                asyncio.get_running_loop().create_task(self._render_slices(preserve_cursor=True))
            except RuntimeError:
                pass

    def _reset_slice_cursor(self, *, clear_images=False):
        self._slice_epoch += 1
        self._slice_cursor_point = None
        self._slice_cursor_space = self.state.slice_space or NATIVE_SPACE
        self._pending_slice_browse = None
        self.state.slice_cursor_label = ""
        self.state.slice_browsing = False
        if clear_images:
            self._slice_anchor_point = None
            self._clear_slice_display()
            self.state.slice_point_label = ""
            self.state.slice_labels = ""
            self.state.slice_window_applied = ""

    def _invalidate_slice_renderer(self):
        self.slice_generation += 1
        self._slice_epoch += 1
        self._pending_slice_browse = None
        self._displayed_slice_state = None
        self.slice_renderer = None
        self._slice_renderer_key = None
        if hasattr(self, "multiview"):
            self.multiview._renderer_cache.clear()
            self.multiview._pane_2d_last.clear()

    def apply_edited_tumor(self, updated_case, tumor_mesh, *, invalidate_mni=False):
        """Sync manually edited tumor mask & 3D mesh into main workbench, distances, and multiview 3D panes."""
        self.case = updated_case
        self.has_tumor_mask = any(item.label == "病灶掩膜" for item in updated_case.masks)
        self.has_distances = bool(updated_case.masks or updated_case.measurement_surfaces)
        self.state.has_analysis_tab = bool(
            self.has_distances or self.power_table or self.recording or self.saved_analyses()
        )
        self.has_tumor_placement = has_tumor_placement_surface(updated_case)
        self.state.has_tumor_placement = self.has_tumor_placement
        self._invalidate_slice_renderer()

        layers = list(self.state.layers or ())
        existing = next((item for item in layers if item.get("id") == "tumor"), None)
        color = existing.get("color", "#e6ae79") if existing is not None else "#e6ae79"
        opacity = float(existing.get("opacity", 0.42)) if existing is not None else 0.42
        visible = bool(existing.get("visible", True)) if existing is not None else True
        wireframe = bool(existing.get("wireframe", False)) if existing is not None else False
        added_ids = ()

        if tumor_mesh is not None and tumor_mesh.n_cells > 0:
            self.scene.add_static_layer(
                "tumor",
                tumor_mesh,
                color=color,
                opacity=opacity,
                visible=visible,
                wireframe=wireframe,
                max_faces=68000,
            )
            if existing is None:
                layers.append({
                    "id": "tumor",
                    "label": "病灶掩膜",
                    "visible": True,
                    "opacity": opacity,
                    "color": color,
                    "wireframe": False,
                    "is_volume": False,
                    "placement_surface": False,
                })
                self.state.layers = self._organize_layers(layers)
                self._sync_layers_summary()
                added_ids = ("tumor",)
        else:
            self.scene.remove_layer("tumor")
            if existing is not None:
                self.state.layers = self._organize_layers([item for item in layers if item.get("id") != "tumor"])
                self._sync_layers_summary()

        if self.view is not None:
            self.view.update()
        if hasattr(self, "multiview"):
            self.multiview.on_layers_updated(added_layer_ids=added_ids, invalidate_2d=bool(invalidate_mni))

    @staticmethod
    def _parse_slice_window(low_raw, high_raw):
        low_text = "" if low_raw is None else str(low_raw).strip()
        high_text = "" if high_raw is None else str(high_raw).strip()
        if not low_text and not high_text:
            return None
        if not low_text or not high_text:
            raise ValueError("影像窗口需要同时填写下限 (low) 与上限 (high)。")
        try:
            low, high = float(low_text), float(high_text)
        except (ValueError, TypeError) as exc:
            raise ValueError("影像窗口需要两个递增的有限数值") from exc
        return (low, high)

    @staticmethod
    def _effective_slice_overlays_for(case, space, selected_overlays):
        selected = list(selected_overlays or ())
        assets = getattr(case, "assets", None)
        if assets is not None and hasattr(assets, "spaces") and space in assets.spaces:
            sp = assets.spaces[space]
            method = getattr(case, "active_vascular_method", None)
            has_vasc_mask = (
                bool(method and method in sp.vascular and sp.vascular[method].mask is not None)
                or any(item.mask is not None for item in sp.vascular.values())
            )
            valid = []
            for key in selected:
                if key in sp.overlays or (key == "vascular" and has_vasc_mask):
                    valid.append(key)
            return tuple(valid)
        return tuple(selected)

    def _effective_slice_overlays(self, space):
        return self._effective_slice_overlays_for(self.case, space, self.state.slice_overlays)

    @staticmethod
    def _effective_slice_modality_for(case, space, selected_modality):
        modality = selected_modality or "reference"
        if modality == "reference":
            return modality
        assets = getattr(case, "assets", None)
        if assets is not None and hasattr(assets, "spaces") and space in assets.spaces:
            sp = assets.spaces[space]
            if modality not in sp.modalities:
                return "reference"
        return modality

    def _effective_slice_modality(self, space):
        return self._effective_slice_modality_for(self.case, space, self.state.slice_modality)

    @classmethod
    def _build_slice_renderer_for(cls, case, space, modality, overlays, window):
        if (getattr(case, "assets", None) is None and space == NATIVE_SPACE
                and modality == "reference" and window is None
                and set(overlays) == {item["id"] for item in cls._legacy_overlay_options(case)}):
            return build_slice_renderer(case)
        return build_asset_slice_renderer(
            case, modality=modality, overlay_ids=overlays, window=window, space=space,
        )

    def _ensure_slice_renderer(self, window=None):
        case = self.case
        space = self.state.slice_space or NATIVE_SPACE
        modality = self._effective_slice_modality_for(case, space, self.state.slice_modality)
        overlays = self._effective_slice_overlays_for(case, space, self.state.slice_overlays)
        method = getattr(case, "active_vascular_method", None)
        key = (id(case), space, modality, overlays, window, method)
        if self.slice_renderer is None or self._slice_renderer_key != key:
            self.slice_renderer = self._build_slice_renderer_for(case, space, modality, overlays, window)
            self._slice_renderer_key = key
        return self.slice_renderer

    def _update_slice_window_meta(self, renderer):
        applied = getattr(renderer, "window", None)
        data_range = getattr(renderer, "window_range", None)
        parts = []
        if applied is not None:
            parts.append(f"窗值 {applied[0]:.4g}–{applied[1]:.4g}")
        if data_range is not None:
            parts.append(f"数据范围 {data_range[0]:.4g}–{data_range[1]:.4g}")
        self.state.slice_window_applied = " · ".join(parts)

    async def change_slice_modality(self, modality):
        modality = str(modality or "reference").strip() or "reference"
        self.state.slice_modality = modality
        entry = next((item for item in (self.state.slice_modalities or ()) if item["id"] == modality), None)
        self.state.slice_modality_source = self._format_source_kind(
            entry.get("source_kind") if entry else "unknown"
        )
        self.state.slice_window_low = ""
        self.state.slice_window_high = ""
        self._invalidate_slice_renderer()
        if self.case.reference_image is not None:
            await self._render_slices(preserve_cursor=True)

    async def change_slice_space(self, space):
        space = str(space or NATIVE_SPACE).strip() or NATIVE_SPACE
        self.state.slice_space = space
        self._slice_anchor_point = None
        self._reset_slice_cursor()
        self._invalidate_slice_renderer()
        if self.case.reference_image is not None:
            await self._render_slices(preserve_cursor=False)

    async def toggle_slice_overlay(self, overlay_id, enabled):
        current = list(self.state.slice_overlays or ())
        if enabled:
            if overlay_id not in current:
                order = [item["id"] for item in (self.state.slice_overlay_options or ())]
                current.append(overlay_id)
                current.sort(key=lambda item: order.index(item) if item in order else len(order))
        else:
            current = [item for item in current if item != overlay_id]
        self.state.slice_overlays = current
        self._invalidate_slice_renderer()
        if self.case.reference_image is not None and (self.state.slice_images or self.state.auto_slices):
            await self._render_slices(preserve_cursor=True)

    async def apply_slice_window(self, low=None, high=None):
        if low is not None:
            self.state.slice_window_low = low
        if high is not None:
            self.state.slice_window_high = high
        self._invalidate_slice_renderer()
        if self.case.reference_image is not None:
            await self._render_slices(preserve_cursor=True)

    async def reset_slice_window(self):
        self.state.slice_window_low = ""
        self.state.slice_window_high = ""
        self._invalidate_slice_renderer()
        if self.case.reference_image is not None:
            await self._render_slices(preserve_cursor=True)

    def _is_slice_request_current(
        self, generation, case, point, space, raw_modality, raw_overlays, low_raw, high_raw, dynamic_masks,
    ) -> bool:
        return (
            generation == self.slice_generation
            and self.case is case
            and self.placement.contact(self.placement.selected) == point
            and (self.state.slice_space or NATIVE_SPACE) == space
            and (self.state.slice_modality or "reference") == raw_modality
            and tuple(self.state.slice_overlays or ()) == raw_overlays
            and self.state.slice_window_low == low_raw
            and self.state.slice_window_high == high_raw
            and self._same_dynamic_masks(dynamic_masks, self._dynamic_slice_masks(space))
        )

    @staticmethod
    def _encode_slice_view(renderer_obj, target_pt, dyn_masks, prev_pt):
        rendered = renderer_obj.render_view(target_pt, dyn_masks, previous_point=prev_pt)
        if not rendered:
            return []
        if prev_pt is None and any(png is None for _, png, _, _ in rendered):
            raise ValueError("完整切片渲染缺少平面图像数据。")
        return [
            (
                lbl,
                data_url(png, "image/png") if png is not None else None,
                float(u),
                float(v),
            )
            for lbl, png, u, v in rendered
        ]

    def _commit_slice_view(self, renderer, space, target_point, dynamic_masks, encoded_slices, *, epoch, client_seq):
        items = []
        for idx, (label, encoded_url, u, v) in enumerate(encoded_slices):
            plane_key, url_key = SLICE_PLANE_KEYS.get(label, (f"plane_{idx}", SLICE_URL_STATE_KEYS[idx % 3]))
            if encoded_url is not None:
                self.state[url_key] = encoded_url
            items.append({
                "key": plane_key,
                "url_key": url_key,
                "label": label,
                "space": space,
                "u": float(u),
                "v": float(v),
                "epoch": int(epoch),
                "client_seq": int(client_seq),
            })
        self.state.slice_images = items
        self._displayed_slice_state = {
            "renderer": renderer,
            "space": space,
            "point": tuple(float(val) for val in target_point),
            "dynamic_masks": tuple(dynamic_masks),
        }

    @staticmethod
    def _format_slice_point_label(contact_name, render_point, space, *, is_preview_center: bool) -> str:
        coords = f"{render_point[0]:.2f} / {render_point[1]:.2f} / {render_point[2]:.2f} mm"
        if space == NATIVE_SPACE:
            if is_preview_center:
                return (
                    f"影像中心质控预览（{contact_name} 未定位）：{coords}"
                    "（仅预览参考影像中心，未设置或保存触点坐标）"
                )
            return f"当前触点 {contact_name} · 原始定位坐标：{coords}"
        if is_preview_center:
            return (
                f"影像中心 MNI 1 mm 只读预览坐标（{contact_name} 未定位）：{coords}"
                "（由原始空间影像中心变换，未设置或保存触点坐标）"
            )
        return (
            f"当前触点 {contact_name} · MNI 1 mm 只读预览坐标：{coords}"
            "（三维定位保持原始空间，不跨空间移动电极）"
        )

    @staticmethod
    def _format_slice_cursor_label(cursor_point, space) -> str:
        coords = f"{cursor_point[0]:.2f} / {cursor_point[1]:.2f} / {cursor_point[2]:.2f} mm"
        if space == NATIVE_SPACE:
            return f"浏览游标 · 原始空间：{coords}（联动切面预览，未改动触点坐标）"
        return f"浏览游标 · MNI 1 mm：{coords}（只读联动切面，未改动触点坐标）"

    def _dynamic_slice_masks(self, space):
        if space != NATIVE_SPACE:
            return []
        return [
            ("包络面轮廓", mask, (233, 159, 250))
            for layer_id, mask in self.envelope_boundaries.items()
            if layer_id in self.scene.layers and self.scene.layers[layer_id].GetVisibility()
        ]

    async def _resolve_contact_slice_point(self, case, point, space):
        is_preview_center = point.xyz_mm is None
        if is_preview_center:
            native_point = await asyncio.to_thread(get_case_preview_point, case)
            native_point = tuple(float(value) for value in native_point)
        else:
            native_point = tuple(float(value) for value in point.xyz_mm)
        if space == NATIVE_SPACE:
            return native_point, is_preview_center
        transformed = await asyncio.to_thread(transform_view_points, case, [native_point], space)
        if not transformed:
            raise ValueError(
                "无法将影像中心坐标转换至所选预览空间。"
                if is_preview_center else "无法将触点坐标转换至所选预览空间。"
            )
        return tuple(float(value) for value in transformed[0]), is_preview_center

    async def show_slices(self):
        self._reset_slice_cursor()
        await self._render_slices(preserve_cursor=False)

    async def reset_slice_cursor(self):
        await self.show_slices()

    async def _render_slices(self, *, preserve_cursor=False):
        self.slice_generation += 1
        self._slice_epoch += 1
        self._pending_slice_browse = None
        generation = self.slice_generation
        epoch = self._slice_epoch
        case = self.case
        point = self.placement.contact(self.placement.selected)
        space = self.state.slice_space or NATIVE_SPACE
        raw_modality = self.state.slice_modality or "reference"
        raw_overlays = tuple(self.state.slice_overlays or ())
        low_raw = self.state.slice_window_low
        high_raw = self.state.slice_window_high
        modality = self._effective_slice_modality_for(case, space, raw_modality)
        overlays = self._effective_slice_overlays_for(case, space, raw_overlays)
        method = getattr(case, "active_vascular_method", None)
        preserved = (
            self._slice_cursor_point
            if preserve_cursor and self._slice_cursor_point is not None and self._slice_cursor_space == space
            else None
        )
        dynamic_masks = tuple(self._dynamic_slice_masks(space))
        try:
            window = self._parse_slice_window(low_raw, high_raw)
            renderer_key = (id(case), space, modality, overlays, window, method)
            cached_renderer = self.slice_renderer if self._slice_renderer_key == renderer_key else None
            contact_point, is_preview_center = await self._resolve_contact_slice_point(case, point, space)
            if not self._is_slice_request_current(
                generation, case, point, space, raw_modality, raw_overlays, low_raw, high_raw, dynamic_masks,
            ):
                return
            renderer = cached_renderer
            if renderer is None:
                renderer = await asyncio.to_thread(
                    self._build_slice_renderer_for, case, space, modality, overlays, window,
                )
                if not self._is_slice_request_current(
                    generation, case, point, space, raw_modality, raw_overlays, low_raw, high_raw, dynamic_masks,
                ):
                    return
            target_point = preserved if preserved is not None else contact_point
            prev_point = self._reusable_previous_point(renderer, space, dynamic_masks)
            slices = await asyncio.to_thread(
                self._encode_slice_view, renderer, target_point, dynamic_masks, prev_point,
            )
            if slices and any(
                encoded_url is None and not self.state[SLICE_PLANE_KEYS[lbl][1]]
                for lbl, encoded_url, _, _ in slices
                if lbl in SLICE_PLANE_KEYS
            ):
                slices = await asyncio.to_thread(
                    self._encode_slice_view, renderer, target_point, dynamic_masks, None,
                )
        except (ValueError, OSError) as exc:
            if self._is_slice_request_current(
                generation, case, point, space, raw_modality, raw_overlays, low_raw, high_raw, dynamic_masks,
            ):
                with self.state:
                    self.report(f"无法渲染切片。{exc}", "error")
            return
        if not self._is_slice_request_current(
            generation, case, point, space, raw_modality, raw_overlays, low_raw, high_raw, dynamic_masks,
        ):
            return
        self.slice_renderer = renderer
        self._slice_renderer_key = renderer_key
        self._slice_anchor_point = target_point if slices else None
        self._slice_anchor_space = space
        labels = [label for label, *_ in renderer.static_masks] + [label for label, *_ in dynamic_masks]
        with self.state:
            self.state.slice_labels = " · ".join(labels)
            if slices:
                self._commit_slice_view(
                    renderer, space, target_point, dynamic_masks, slices,
                    epoch=epoch, client_seq=self._acked_slice_client_seq,
                )
            else:
                self._clear_slice_display()
            self._update_slice_window_meta(renderer)
            self.state.slice_point_label = self._format_slice_point_label(
                point.name, contact_point, space, is_preview_center=is_preview_center,
            )
            if preserved is not None and slices:
                self._slice_cursor_point = preserved
                self._slice_cursor_space = space
                self.state.slice_browsing = True
                self.state.slice_cursor_label = self._format_slice_cursor_label(preserved, space)
            else:
                self._slice_cursor_point = None
                self.state.slice_browsing = False
                self.state.slice_cursor_label = ""
            if not slices:
                self.report(
                    "预览中心超出参考影像或参考影像缺少可用强度。"
                    if is_preview_center else "触点超出参考影像或参考影像缺少可用强度。",
                    "error",
                )

    @staticmethod
    def _parse_client_seq(client_seq):
        if client_seq is None or isinstance(client_seq, bool):
            return None
        try:
            parsed = int(client_seq)
        except (TypeError, ValueError, OverflowError):
            return None
        return parsed if parsed > 0 else None

    async def browse_slice(self, label, u, v, space=None, client_seq=None):
        seq = self._parse_client_seq(client_seq)
        await self._run_slice_browse_action(("uv", label, u, v, seq), space=space)

    async def step_slice_cursor(self, label, step_u=0, step_v=0, space=None):
        await self._run_slice_browse_action(("step", label, step_u, step_v, None), space=space)

    async def _run_slice_browse_action(self, action, *, space=None):
        if self.case.reference_image is None:
            return
        active_space = self.state.slice_space or NATIVE_SPACE
        if space is not None and str(space).strip() != active_space:
            return
        if self._slice_browse_worker_active and self._slice_browse_gen == self.slice_generation:
            self._pending_slice_browse = (self._slice_browse_gen, action)
            return

        self.slice_generation += 1
        worker_gen = self.slice_generation
        self._slice_browse_gen = worker_gen
        self._slice_browse_worker_active = True
        self._pending_slice_browse = None
        cur_action = action

        try:
            while True:
                case = self.case
                point = self.placement.contact(self.placement.selected)
                cur_space = self.state.slice_space or NATIVE_SPACE
                raw_modality = self.state.slice_modality or "reference"
                raw_overlays = tuple(self.state.slice_overlays or ())
                low_raw = self.state.slice_window_low
                high_raw = self.state.slice_window_high
                modality = self._effective_slice_modality_for(case, cur_space, raw_modality)
                overlays = self._effective_slice_overlays_for(case, cur_space, raw_overlays)
                method = getattr(case, "active_vascular_method", None)
                dynamic_masks = tuple(self._dynamic_slice_masks(cur_space))

                try:
                    window = self._parse_slice_window(low_raw, high_raw)
                    renderer_key = (id(case), cur_space, modality, overlays, window, method)
                    renderer = self.slice_renderer if self._slice_renderer_key == renderer_key else None
                    anchor = (
                        self._slice_anchor_point
                        if self._slice_anchor_point is not None and self._slice_anchor_space == cur_space
                        else None
                    )
                    contact_info = None
                    if anchor is None or not self.state.slice_point_label:
                        contact_point, is_preview_center = await self._resolve_contact_slice_point(
                            case, point, cur_space,
                        )
                        contact_info = (contact_point, is_preview_center)
                        if anchor is None:
                            anchor = contact_point
                        if not self._is_slice_request_current(
                            worker_gen, case, point, cur_space, raw_modality, raw_overlays,
                            low_raw, high_raw, dynamic_masks,
                        ):
                            break
                    if renderer is None:
                        renderer = await asyncio.to_thread(
                            self._build_slice_renderer_for, case, cur_space, modality, overlays, window,
                        )
                        if not self._is_slice_request_current(
                            worker_gen, case, point, cur_space, raw_modality, raw_overlays,
                            low_raw, high_raw, dynamic_masks,
                        ):
                            break

                    prev_point = self._reusable_previous_point(renderer, cur_space, dynamic_masks)

                    def _compute_browse(renderer_obj, act, anchor_pt, dyn_masks, prev_pt):
                        kind = act[0]
                        if kind == "uv":
                            _, plane_label, u_val, v_val, _ = act
                            next_pt = renderer_obj.point_from_slice(plane_label, anchor_pt, u_val, v_val)
                            next_pt = tuple(float(val) for val in next_pt)
                        else:
                            _, plane_label, su, sv, _ = act
                            next_pt = renderer_obj.step_on_slice(plane_label, anchor_pt, su, sv)
                            next_pt = tuple(float(val) for val in next_pt)
                        encoded = self._encode_slice_view(renderer_obj, next_pt, dyn_masks, prev_pt)
                        if not encoded:
                            raise ValueError("当前切片坐标超出影像范围或参考影像缺少可用强度。")
                        return next_pt, encoded

                    next_point, slices = await asyncio.to_thread(
                        _compute_browse, renderer, cur_action, anchor, dynamic_masks, prev_point,
                    )
                    if any(
                        encoded_url is None and not self.state[SLICE_PLANE_KEYS[lbl][1]]
                        for lbl, encoded_url, _, _ in slices
                        if lbl in SLICE_PLANE_KEYS
                    ):
                        slices = await asyncio.to_thread(
                            self._encode_slice_view, renderer, next_point, dynamic_masks, None,
                        )
                        if not slices:
                            raise ValueError("当前切片坐标超出影像范围或参考影像缺少可用强度。")
                except (ValueError, OSError) as exc:
                    if not self._is_slice_request_current(
                        worker_gen, case, point, cur_space, raw_modality, raw_overlays,
                        low_raw, high_raw, dynamic_masks,
                    ):
                        break
                    with self.state:
                        self._slice_epoch += 1
                        if self.state.slice_images:
                            self.state.slice_images = [
                                {**item, "epoch": self._slice_epoch, "client_seq": self._acked_slice_client_seq}
                                for item in self.state.slice_images
                            ]
                        self.report(f"无法更新切片游标。{exc}", "error")
                else:
                    if not self._is_slice_request_current(
                        worker_gen, case, point, cur_space, raw_modality, raw_overlays,
                        low_raw, high_raw, dynamic_masks,
                    ):
                        break
                    self.slice_renderer = renderer
                    self._slice_renderer_key = renderer_key
                    self._slice_anchor_point = next_point
                    self._slice_anchor_space = cur_space
                    self._slice_cursor_point = next_point
                    self._slice_cursor_space = cur_space
                    cur_seq = cur_action[4]
                    if cur_seq is not None and cur_seq > self._acked_slice_client_seq:
                        self._acked_slice_client_seq = cur_seq
                    if cur_action[0] != "uv":
                        self._slice_epoch += 1
                    labels = [lbl for lbl, *_ in renderer.static_masks] + [lbl for lbl, *_ in dynamic_masks]
                    with self.state:
                        self.state.slice_labels = " · ".join(labels)
                        self._commit_slice_view(
                            renderer, cur_space, next_point, dynamic_masks, slices,
                            epoch=self._slice_epoch, client_seq=self._acked_slice_client_seq,
                        )
                        self._update_slice_window_meta(renderer)
                        if contact_info is not None and not self.state.slice_point_label:
                            self.state.slice_point_label = self._format_slice_point_label(
                                point.name, contact_info[0], cur_space, is_preview_center=contact_info[1],
                            )
                        self.state.slice_browsing = True
                        self.state.slice_cursor_label = self._format_slice_cursor_label(next_point, cur_space)

                pending = self._pending_slice_browse
                self._pending_slice_browse = None
                if pending is None or pending[0] != worker_gen or self.slice_generation != worker_gen:
                    break
                self.slice_generation += 1
                worker_gen = self.slice_generation
                self._slice_browse_gen = worker_gen
                cur_action = pending[1]
        finally:
            if self._slice_browse_gen == worker_gen:
                self._slice_browse_worker_active = False
                self._pending_slice_browse = None

    def toggle_auto_slices(self, enabled):
        self.state.auto_slices = bool(enabled)
        if self.state.auto_slices and self.case.reference_image is not None:
            try:
                asyncio.get_running_loop().create_task(self.show_slices())
            except RuntimeError:
                pass

    def clear_pnp(self):
        self.pnp = None
        self.state.registration_marks = []
        self.state.registration_summary = ""
        self.state.pnp_can_apply = False
        self.state.pnp_candidate = ""

    def clear_registration(self):
        self.cancel_landmark()
        self.clear_pnp()
        self.overlay_pose = None
        self.overlay_landmarks = []
        self.state.overlay = False
        if self.state.field_centre_mode:
            self.state.field_centre_mode = self.state.editing = False
        if hasattr(self, "view"):
            self.reset_camera()

    def change_overlay(self, enable, yaw, pitch, roll, zoom, pan_x, pan_y):
        photo = self.case.photo(self.active_photo)
        if not enable:
            self.state.overlay = False
            self.overlay_pose = None
            self.reset_camera()
            self.refresh()
            return
        if (photo is None or self.template or self.state.adjusting_array or self.state.landmark_mode
                or photo.photo_id not in self.placement.photo_ids):
            self.report("当前需要一张已关联的照片与可用的三维表面。", "error")
            return
        try:
            pose, eye, centre, up, fov = compute_overlay_camera(
                photo.size, self.scene.base_camera, yaw, pitch, roll, zoom, pan_x, pan_y,
            )
        except ValueError as exc:
            self.report(str(exc), "error")
            return
        self.overlay_pose = pose
        self.state.overlay = True
        self.state.camera_preset = ""
        self.state.camera_axis_hint = f"照片叠加 · {self.case.frame_id}"
        self._sync_mode_indicators()
        camera = self.scene.plotter.camera
        camera.SetPosition(*eye)
        camera.SetFocalPoint(*centre)
        camera.SetViewUp(*up)
        camera.SetParallelProjection(False)
        camera.SetViewAngle(fov)
        self.scene.plotter.renderer.ResetCameraClippingRange()
        self.view.push_camera(center_of_rotation=centre.tolist())

    def mark_overlay_landmark(self):
        contact = self.placement.contact(self.placement.selected)
        uv = self.photo_point(contact)
        if uv is None or contact.xyz_mm is None:
            self.report("请先为该参考点分别记录照片和三维坐标。", "error")
            return
        self.overlay_landmarks = [item for item in self.overlay_landmarks if item["name"] != contact.name]
        self.overlay_landmarks.append({"name": contact.name, "uv": uv, "xyz_mm": contact.xyz_mm})
        self.report(f"已记录 {len(self.overlay_landmarks)} 个用于人工对齐的参考点。")

    @staticmethod
    def envelope_label(parameters):
        closing, smoothing, *source = parameters
        prefix = "脑+肿瘤包络面" if source == [BRAIN_TUMOR_ENVELOPE] else "包络面"
        return f"{prefix} · {closing:g}/{smoothing:g} mm"

    def _placement_target_locked(self) -> bool:
        return bool(
            self.template is not None
            or self.template_layer is not None
            or self.state.adjusting_array
            or self.state.field_centre_mode
            or self.state.landmark_mode
        )

    def _ensure_layer_visible(self, layer_id):
        if layer_id in self.scene.layers and not self.scene.layers[layer_id].GetVisibility():
            self.scene.layers[layer_id].SetVisibility(True)
            self.state.layers = [
                {**item, "visible": True} if item["id"] == layer_id else item
                for item in self.state.layers
            ]
            self._sync_layers_summary()
            if layer_id in self.envelope_boundaries:
                self._invalidate_dynamic_slice_masks(schedule_refresh=True)

    def _refresh_envelope_options(self):
        self.state.envelope_options = [
            {"id": envelope_id(*parameters), "label": self.envelope_label(parameters)}
            for parameters in self.project.envelopes
        ]
        self.state.active_envelope = self.project.active_envelope or ""
        imported_id = next(iter(self.scene.imported_placement_surfaces), None)
        imported_label = next(
            (item["label"] for item in self.state.layers if item["id"] == imported_id), ""
        ) if imported_id else ""
        self.state.automatic_envelope_label = (
            f"自动 / 原始（{imported_label}）" if imported_label else "自动 / 原始（默认脑包络面）"
        )

    def select_active_envelope(self, surface_id=None):
        if self._placement_target_locked():
            self.state.active_envelope = self.project.active_envelope or ""
            self.report("请先完成或退出当前定位操作，再切换贴合目标。", "error")
            return
        target = str(surface_id or "").strip()
        if not target or target in ("auto", "default", "automatic") or target in self.scene.imported_placement_surfaces:
            if target in self.scene.imported_placement_surfaces:
                self._ensure_layer_visible(target)
            elif self.scene.imported_placement_surfaces:
                if not any(
                    key in self.scene.layers and self.scene.layers[key].GetVisibility()
                    for key in self.scene.imported_placement_surfaces
                ):
                    self._ensure_layer_visible(self.scene.imported_placement_surfaces[0])
            else:
                brain_only = [
                    envelope_id(*parameters)
                    for parameters in reversed(self.project.envelopes)
                    if len(parameters) == 2 and envelope_id(*parameters) in self.scene.layers
                ]
                if brain_only and not any(self.scene.layers[key].GetVisibility() for key in brain_only):
                    self._ensure_layer_visible(brain_only[0])
            self.project = replace(self.project, active_envelope=None)
            self.refresh()
            label = self.state.placement_surface_label or "默认贴合面"
            self.report(f"已恢复自动贴合目标（当前：{label}）。")
            return
        if target not in self.project.derived_surfaces or target not in self.scene.layers:
            self.state.active_envelope = self.project.active_envelope or ""
            self.report("所选贴合包络面不可用。", "error")
            return
        self._ensure_layer_visible(target)
        self.project = replace(self.project, active_envelope=target)
        self.refresh()
        label = self.state.placement_surface_label or target
        self.report(f"已切换贴合目标为 {label}。")

    def placement_surface(self):
        auto_candidates = (
            *self.scene.imported_placement_surfaces,
            *(envelope_id(*parameters) for parameters in reversed(self.project.envelopes) if len(parameters) == 2),
        )
        if self.template_layer is not None:
            candidates = (self.template_layer,)
        else:
            candidates = auto_candidates
            if self.placement.operative_field is not None:
                current = self.placement.operative_field["surface_id"]
                allowed_auto = self.scene.imported_placement_surfaces or auto_candidates
                if current in allowed_auto:
                    candidates = (current, *candidates)
            if self.project.active_envelope in self.project.derived_surfaces:
                candidates = (self.project.active_envelope, *candidates)
        return next((key for key in candidates if key in self.scene.pick_layers
                     and self.scene.layers[key].GetVisibility()), None)

    def sync_surface_picking(self):
        self._refresh_envelope_options()
        target = self.placement_surface()
        self.state.placement_surface_id = target or ""
        self.state.placement_surface_label = next(
            (item["label"] for item in self.state.layers if item["id"] == target), ""
        )
        self._sync_layers_summary()
        allowed = {target} if self.state.editing else set()
        if self.state.landmark_mode:
            excluded = set(self.scene.imported_placement_surfaces) | set(self.envelope_boundaries)
            anatomy = {key for key in self.scene.pick_layers if key not in excluded
                       and self.scene.layers[key].GetVisibility()}
            if anatomy:
                allowed = anatomy
        for key in self.scene.pick_layers:
            self.scene.layers[key].SetPickable(key in allowed)

    def start_field_selection(self, radius):
        if self.placement_surface() is None:
            self.report(NEED_ENVELOPE, "error")
            return
        try:
            self.field_radius = OperativeField("pending", (0, 0, 0), float(radius)).radius_mm
        except (ValueError, TypeError) as exc:
            self.report(str(exc), "error")
            return
        self.cancel_landmark()
        self.clear_template()
        if self.state.overlay:
            self.reset_camera()
        self.state.field_centre_mode = self.state.editing = True
        self.refresh()
        self.report("在包络面上点击术野中心。")

    def reset_field(self):
        if self.state.field_centre_mode:
            self.state.field_centre_mode = self.state.editing = False
        self.change_placement(replace(self.placement, operative_field=None))

    def registration_field(self, surface_id):
        values = self.placement.operative_field
        return replace(OperativeField(**values), surface_id=surface_id) if values else None

    def registration_hit(self, camera, uv, method):
        surface_id = self.placement_surface()
        if surface_id is None:
            return None
        field = self.registration_field(surface_id)
        if method == "pnp" and field is None and not self.case.synthetic:
            return None
        return project_to_surface(camera, uv, {surface_id: self.scene.pick_layers[surface_id]}, field=field)

    def refresh_landmarks(self, photo):
        self.state.landmark_rows = []
        self.state.landmark_markers = []
        rows = (self.placement.photo_landmarks or {}).get(photo.photo_id, []) if photo else []
        if hasattr(self, "scene"):
            self.scene.show_landmarks(rows)
        if photo is None:
            return
        width, height = photo.size
        self.state.landmark_rows = [
            {"index": index, "holdout": row["holdout"],
             "pixel": ", ".join(f"{value:.1f}" for value in row["uv"]),
             "xyz": ", ".join(f"{value:.1f}" for value in row["xyz_mm"])}
            for index, row in enumerate(rows)
        ]
        marks = [(row["uv"], f"L{index + 1}", row["holdout"]) for index, row in enumerate(rows)]
        if self.pending_landmark_uv is not None:
            marks.append((self.pending_landmark_uv, "＋", False))
        self.state.landmark_markers = [
            {"label": label, "holdout": holdout, "left": (uv[0] + .5) / width * 100,
             "top": (uv[1] + .5) / height * 100}
            for uv, label, holdout in marks
        ]

    def start_landmark(self, holdout):
        if self.case.photos:
            self.state.left_tab = "photo"
        if self.active_photo not in self.placement.photo_ids:
            self.report("请先将当前照片关联至该摆位。", "error")
            return
        self.clear_template()
        self.state.field_centre_mode = False
        if self.state.overlay:
            self.reset_camera()
        self.pending_landmark_uv = None
        self.state.landmark_holdout = bool(holdout)
        self.state.landmark_mode = "photo"
        self.state.editing = True
        self.refresh()
        self.report("先在照片上点击可对应的解剖地标。")

    def cancel_landmark(self):
        if self.state.landmark_mode:
            self.pending_landmark_uv = None
            self.state.landmark_mode = ""
            self.state.editing = False

    def finish_landmark(self, layer_id, point):
        mark = Landmark(self.pending_landmark_uv, tuple(point.tolist()), self.state.landmark_holdout, layer_id)
        rows = (self.placement.photo_landmarks or {}).get(self.active_photo, [])
        self.cancel_landmark()
        if any(abs(row["uv"][0] - mark.uv[0]) < .5 and abs(row["uv"][1] - mark.uv[1]) < .5 for row in rows):
            self.refresh()
            self.report("照片上已经标注了这个像素附近的地标。", "error")
            return
        record = {**asdict(mark), "uv": list(mark.uv), "xyz_mm": list(mark.xyz_mm)}
        self.update_landmarks([*rows, record])
        self.report(f"已记录地标 L{len(rows) + 1} 的照片与三维位置。")

    def update_landmarks(self, rows):
        pairs = {**(self.placement.photo_landmarks or {}), self.active_photo: rows}
        self.clear_pnp()
        self.change_placement(replace(self.placement, photo_landmarks=pairs))

    def set_landmark_holdout(self, index, holdout):
        rows = list((self.placement.photo_landmarks or {}).get(self.active_photo, []))
        if 0 <= index < len(rows):
            rows[index] = {**rows[index], "holdout": bool(holdout)}
            self.update_landmarks(rows)

    def delete_landmark(self, index):
        rows = list((self.placement.photo_landmarks or {}).get(self.active_photo, []))
        if 0 <= index < len(rows):
            rows.pop(index)
            self.update_landmarks(rows)

    def set_registered_point(self, camera, uv, method, landmarks):
        contact = self.placement.contact(self.placement.selected)
        if contact.locked:
            self.report("请先解除触点锁定。", "error")
            return
        if self.placement_surface() is None:
            self.report(NEED_ENVELOPE, "error")
            return
        result = self.registration_hit(camera, uv, method)
        if result is None:
            self.report("射线未命中所选可见术野。可以保留原图点并单独标注三维。", "error")
            return
        surface_id, point = result
        field = self.registration_field(surface_id)
        field_data = asdict(field) if field else None
        record = {"method": method, "camera": camera.payload(), "landmarks": landmarks, "uv": uv,
                  "photo_id": self.active_photo, "surface_id": surface_id,
                  "operative_field": field_data}
        previous = self.placement.registration or {}
        new_registration = {**previous, contact.name: record}
        edited = contact.with_photo_point(self.active_photo, uv, primary_photo_id=self.case.photos[0].photo_id)
        edited = replace(edited, xyz_mm=point, position_source=method, surface_id=surface_id, reviewed=False)
        self.change_placement(replace(self.placement.replace_contact(edited), registration=new_registration,
                                      operative_field=field_data))
        self.report(f"{contact.name} 的照片与三维估计已记录，请复核位置。")

    def click_overlay(self, x, y):
        if self.overlay_pose is None or not self.state.editing:
            return
        w, h = self.overlay_pose.size
        uv = min(max(x * w - .5, 0), w - 1), min(max(y * h - .5, 0), h - 1)
        self.set_registered_point(self.overlay_pose, uv, "overlay", list(self.overlay_landmarks))

    def run_registration(self):
        calibration = self.calibrations.get(self.active_photo)
        if calibration is None or self.active_photo not in self.placement.photo_ids:
            self.report("校准文件须与当前照片对应。", "error")
            return
        photo = self.case.photo(self.active_photo)
        self.clear_pnp()
        saved = self.placement.photo_landmarks or {}
        try:
            pose, diagnostics, summary = solve_photo_registration(
                photo.size, calibration, saved.get(self.active_photo),
                self.scene.pick_layers, initial_pose=self.overlay_pose,
            )
        except ValueError as exc:
            self.report(f"无法估计照片位姿。{exc}", "error")
            return
        self.pnp = pose, diagnostics
        width, height = photo.size
        self.state.registration_marks = [
            {"left": (row["projected_uv"][0] + .5) / width * 100,
             "top": (row["projected_uv"][1] + .5) / height * 100,
             "label": f'{row["use"]} · {row["error_px"]:.2f} px'}
            for row in diagnostics if 0 <= row["projected_uv"][0] < width and 0 <= row["projected_uv"][1] < height
        ]
        self.state.registration_summary = summary
        if self.case.photos:
            self.state.left_tab = "photo"
        self.refresh()
        self.report("已显示地标重投影。独立三维误差需要同阶段的参考坐标。")

    def apply_registration(self):
        contact = self.placement.contact(self.placement.selected)
        uv = self.photo_point(contact)
        if self.pnp is None or uv is None:
            self.report("请先完成配准预览并记录该触点的照片标注。", "error")
            return
        camera, diagnostics = self.pnp
        self.set_registered_point(camera, uv, "pnp", diagnostics)

    def refresh_registration_candidate(self, contact):
        self.state.pnp_can_apply = False
        self.state.pnp_candidate = ""
        if self.pnp is None:
            return
        if self.placement_surface() is None:
            self.state.pnp_candidate = NEED_ENVELOPE
            return
        uv = self.photo_point(contact)
        if uv is None:
            self.state.pnp_candidate = f"{contact.name} 缺少照片点。"
            return
        if self.placement.operative_field is None and not self.case.synthetic:
            self.state.pnp_candidate = "请先选定三维术野中心与半径。"
            return
        result = self.registration_hit(self.pnp[0], uv, "pnp")
        if result is None:
            self.state.pnp_candidate = f"{contact.name} 的射线未命中所选可见术野。"
            return
        surface, xyz = result
        position = " / ".join(f"{value:.2f}" for value in xyz)
        self.state.pnp_candidate = f"{contact.name} 候选点 · {position} mm · {surface}"
        self.state.pnp_can_apply = not contact.locked

    async def build_envelope(self, closing, smoothing, include_tumor=False):
        if self.state.busy_envelope:
            return
        if self._placement_target_locked():
            self.report("请先完成或退出当前定位操作，再试算包络面。", "error")
            return
        try:
            closing_mm, smooth_mm = validate_envelope_parameters(closing, smoothing)
        except ValueError as exc:
            self.report(f"包络面参数无效。{exc}", "error")
            return
        combine_tumor = bool(include_tumor)
        parameters = (closing_mm, smooth_mm, BRAIN_TUMOR_ENVELOPE) if combine_tumor else (closing_mm, smooth_mm)
        layer_id = envelope_id(*parameters)
        if layer_id in self.scene.layers:
            if combine_tumor:
                self.select_active_envelope(layer_id)
                return
            self.report("该参数的包络面已生成，可在图层列表中查看。")
            return
        with self.state:
            self.state.busy_envelope = True
            self.report(
                "正在从脑掩膜与肿瘤掩膜生成联合包络面。"
                if combine_tumor else "正在从已去颅骨的脑体积生成包络面。"
            )
        try:
            mesh, mask = await asyncio.to_thread(self.derive_envelope, parameters)
            with self.state:
                self.add_envelope_layer(parameters, mesh, mask)
                self._invalidate_dynamic_slice_masks(schedule_refresh=False)
                next_active = (
                    layer_id if combine_tumor and not self._placement_target_locked() else self.project.active_envelope
                )
                self.project = replace(
                    self.project,
                    envelopes=(*self.project.envelopes, parameters),
                    active_envelope=next_active,
                )
                self.refresh()
                kind = "脑+肿瘤包络面" if combine_tumor else "包络面"
                self.report(f"已生成{kind}，闭运算 {parameters[0]:g} mm，平滑 {parameters[1]:g} mm。请在术野局部复核。")
            if (
                self.case.reference_image is not None
                and (self.state.slice_images or self.state.auto_slices)
                and (self.state.slice_space or NATIVE_SPACE) == NATIVE_SPACE
            ):
                await self._render_slices(preserve_cursor=True)
        except (ValueError, OSError) as exc:
            with self.state:
                self.report(f"无法生成包络面。{exc}", "error")
        finally:
            with self.state:
                self.state.busy_envelope = False

    def derive_envelope(self, parameters):
        return derive_envelope_surface(self.case, parameters)

    def add_envelope_layer(self, parameters, mesh, mask):
        layer_id = envelope_id(*parameters)
        self.envelope_boundaries[layer_id] = mask
        self.scene.pick_layers[layer_id] = mesh
        display = mesh.decimate(1 - 68000 / mesh.n_cells) if mesh.n_cells > 68000 else mesh.copy(deep=True)
        self.scene.layers[layer_id] = self.scene.plotter.add_mesh(
            display, name=layer_id, color=PLACEMENT_SURFACE_COLOR, opacity=PLACEMENT_SURFACE_OPACITY,
            smooth_shading=True, ambient=.22, diffuse=.82, specular=.12, specular_power=24,
            reset_camera=False, render=False,
        )
        self.scene.layer_meshes[layer_id] = display
        self.state.layers = self._organize_layers([*self.state.layers, {
            "id": layer_id, "label": self.envelope_label(parameters),
            "color": PLACEMENT_SURFACE_COLOR, "opacity": PLACEMENT_SURFACE_OPACITY,
            "visible": True, "wireframe": False,
        }])
        self._sync_layers_summary()
        if hasattr(self, "multiview"):
            self.multiview.on_layers_updated(added_layer_ids=(layer_id,), invalidate_2d=True)

    def restore_envelopes(self):
        can_derive = bool(self.has_t1_brain or self.case.brain is not None)
        if not can_derive and not self.project.envelopes and not self.envelope_boundaries:
            return
        if self.case.brain is not None and not self.project.envelopes and not self.scene.imported_placement_surfaces:
            try:
                layer_id = envelope_id(*DEFAULT_ENVELOPE)
                if layer_id not in self.scene.layers:
                    self.add_envelope_layer(DEFAULT_ENVELOPE, *self.derive_envelope(DEFAULT_ENVELOPE))
            except (ValueError, OSError) as exc:
                self.report(f"无法生成默认包络面。{exc}", "error")
            else:
                self.project = replace(self.project, envelopes=(DEFAULT_ENVELOPE,))
        retained = set(self.project.derived_surfaces)
        obsolete = self.envelope_boundaries.keys() - retained
        changed_envelopes = bool(obsolete)
        for layer_id in obsolete:
            self.envelope_boundaries.pop(layer_id)
            self.scene.pick_layers.pop(layer_id)
            self.scene.layer_meshes.pop(layer_id, None)
            self.scene.plotter.remove_actor(self.scene.layers.pop(layer_id), reset_camera=False, render=False)
        if obsolete:
            self.state.layers = self._organize_layers([item for item in self.state.layers if item["id"] not in obsolete])
            if hasattr(self, "multiview"):
                self.multiview.on_layers_updated(invalidate_2d=True)
        if not can_derive:
            if changed_envelopes:
                self._invalidate_dynamic_slice_masks(schedule_refresh=False)
            return
        for parameters in self.project.envelopes:
            layer_id = envelope_id(*parameters)
            if layer_id not in self.scene.layers:
                self.add_envelope_layer(parameters, *self.derive_envelope(parameters))
                changed_envelopes = True
        if changed_envelopes:
            self._invalidate_dynamic_slice_masks(schedule_refresh=False)

    def apply_array_preset(self, preset_id):
        if str(preset_id or "").strip() == "custom":
            self.state.selected_array_preset = "custom"
            self.report("已切换为自定义电极规格，可自由编辑前缀、行列数、间距、触点直径与硅胶厚度。")
            return
        preset = next((item for item in ELECTRODE_PRESETS if item["id"] == preset_id), None)
        if preset is None:
            return
        self.state.selected_array_preset = preset["id"]
        self.state.template_rows = preset["rows"]
        self.state.template_columns = preset["cols"]
        self.state.template_pitch = preset["pitch_mm"]
        self.state.template_diameter = preset["contact_diameter_mm"]
        self.state.template_thickness = float(preset.get("silicone_thickness_mm", 0.65))
        self.state.template_prefix = next_array_prefix(self.placement, kind=preset["kind"])
        if self.state.placing_array and self._place_array_spec is not None:
            self._place_array_spec = {
                **self._place_array_spec,
                "rows": int(preset["rows"]),
                "cols": int(preset["cols"]),
                "pitch_mm": float(preset["pitch_mm"]),
                "prefix": self.state.template_prefix,
                "contact_diameter_mm": float(preset["contact_diameter_mm"]),
                "silicone_thickness_mm": float(preset.get("silicone_thickness_mm", 0.65)),
            }

    def toggle_place_array_mode(self, rows, cols, pitch, prefix="G", diameter=2.3, thickness=0.65):
        if self.state.placing_array:
            self.state.placing_array = False
            self.state.editing = False
            self._place_array_spec = None
            self.refresh()
            self.report("已退出单击放置模式。")
            return
        target = self.placement_surface()
        if target is None:
            self.report(NEED_ENVELOPE, "error")
            return
        try:
            r, c = int(rows), int(cols)
            p = float(pitch)
            d = float(diameter)
            t = float(thickness)
            ArrayTemplate(r, c, p, prefix)
            if not (0.5 <= d <= 10.0) or not (0.1 <= t <= 3.0):
                raise ValueError("触点直径须在 0.5–10 mm，硅胶厚度须在 0.1–3 mm")
        except (ValueError, TypeError) as exc:
            self.report(f"电极参数无效。{exc}", "error")
            return
        self.cancel_landmark()
        self.clear_template()
        self.state.field_centre_mode = False
        self.clear_registration()
        self._place_array_spec = {
            "rows": r,
            "cols": c,
            "pitch_mm": p,
            "prefix": str(prefix).strip(),
            "contact_diameter_mm": d,
            "silicone_thickness_mm": t,
        }
        self.state.placing_array = True
        self.state.editing = True
        self.refresh()
        self.report(f"请在三维默认贴合面单击放置 1 片 {r}×{c} ({p:g} mm) 半透明 ECoG 电极，落位后自动退出放置模式。")

    @staticmethod
    def _camera_view_axes(camera):
        if not isinstance(camera, dict):
            return None, None
        try:
            pos = np.asarray(camera.get("position"), dtype=float)
            focal = np.asarray(camera.get("focalPoint"), dtype=float)
            up_raw = np.asarray(camera.get("viewUp"), dtype=float)
            if pos.shape != (3,) or focal.shape != (3,) or up_raw.shape != (3,):
                return None, None
            fwd = focal - pos
            fn = float(np.linalg.norm(fwd))
            if fn < 1e-6:
                return None, None
            fwd /= fn
            right = np.cross(fwd, up_raw)
            rn = float(np.linalg.norm(right))
            if rn < 1e-6:
                return None, None
            right /= rn
            up = np.cross(right, fwd)
            return tuple(up.tolist()), tuple(right.tolist())
        except (TypeError, ValueError):
            return None, None

    def _place_array_at_point(self, layer_id, point, camera=None):
        spec = self._place_array_spec or {
            "rows": int(self.state.template_rows),
            "cols": int(self.state.template_columns),
            "pitch_mm": float(self.state.template_pitch),
            "prefix": str(self.state.template_prefix or "G").strip(),
            "contact_diameter_mm": float(self.state.template_diameter or 2.3),
            "silicone_thickness_mm": float(self.state.template_thickness or 0.65),
        }
        view_up, view_right = self._camera_view_axes(camera)
        kind = "strip" if spec["rows"] == 1 else "grid"
        palette = ("#dbeafe", "#d1fae5", "#fef3c7", "#f3e8ff", "#ffe4e6")
        color = palette[len(getattr(self.placement, "arrays", ())) % len(palette)]
        try:
            updated, array_id, stats = place_electrode_array(
                self.placement,
                self.scene.pick_layers[layer_id],
                layer_id,
                center_mm=tuple(float(v) for v in point),
                rows=spec["rows"],
                cols=spec["cols"],
                pitch_mm=spec["pitch_mm"],
                prefix=spec["prefix"],
                contact_diameter_mm=spec["contact_diameter_mm"],
                silicone_thickness_mm=spec["silicone_thickness_mm"],
                silicone_color=color,
                view_up=view_up,
                view_right=view_right,
                field=self.registration_field(layer_id),
            )
        except ValueError as exc:
            self.report(f"无法在该位置放置电极。{exc}", "error")
            return
        # Exit single-click placement immediately after dropping 1 electrode so its 3D gizmo is active right away.
        self.state.placing_array = False
        self.state.editing = False
        self._place_array_spec = None
        self.change_placement(updated)
        self._sync_active_pivot(camera)
        next_prefix = next_array_prefix(updated, kind=kind)
        self.state.template_prefix = next_prefix
        self.report(
            f"已放置电极 {updated.array(array_id).name}（{stats['located_count']}/{stats['contact_count']} 触点，"
            f"最大间距偏差 {stats['max_spacing_dev_mm']:.2f} mm）并自动退出放置模式，可直接拖中心绿球移动或拖黄色环形箭头旋转。"
        )

    def select_electrode_array(self, array_id):
        arrays = getattr(self.placement, "arrays", ()) or ()
        target = next((arr for arr in arrays if arr.array_id == array_id), None)
        if target is None:
            return
        updated = self.placement.select_array(array_id)
        if target.contact_names and updated.selected not in target.contact_names:
            updated = updated.select(target.contact_names[0])
        self.project = self.project.update(updated)
        self.refresh()
        self._sync_active_pivot()

    def handle_array_action(self, array_id, action):
        arrays = getattr(self.placement, "arrays", ()) or ()
        target = next((arr for arr in arrays if arr.array_id == array_id), None)
        if target is None:
            return
        if action == "toggle_visible":
            updated = update_electrode_array_props(self.placement, array_id, visible=not target.visible)
            self.change_placement(updated)
            self.report(f"已{'显示' if not target.visible else '隐藏'}电极 {target.name}。")
        elif action == "toggle_locked":
            updated = update_electrode_array_props(self.placement, array_id, locked=not target.locked)
            self.change_placement(updated)
            self.report(f"已{'锁定' if not target.locked else '解锁'}电极 {target.name}。")
        elif action == "duplicate":
            surf_id = target.surface_id if target.surface_id in self.scene.pick_layers else self.placement_surface()
            if surf_id is None:
                self.report(NEED_ENVELOPE, "error")
                return
            try:
                updated, new_id, _stats = duplicate_electrode_array(
                    self.placement, array_id, self.scene.pick_layers[surf_id], surf_id,
                    field=self.registration_field(surf_id),
                )
            except ValueError as exc:
                self.report(f"无法复制电极。{exc}", "error")
                return
            self.change_placement(updated)
            self.report(f"已复制新电极 {updated.array(new_id).name}，可直接拖动调整位置。")
        elif action == "delete":
            if target.locked:
                self.report(f"电极 {target.name} 已锁定，请先解锁后再删除。", "error")
                return
            updated = remove_electrode_array(self.placement, array_id)
            self.change_placement(updated)
            self.report(f"已删除电极 {target.name}（可随时点击「撤销」恢复）。")

    def update_active_array_style(self, prop_name, value):
        array_id = getattr(self.placement, "active_array_id", None)
        if not array_id:
            return
        try:
            if prop_name == "silicone_opacity":
                parsed = float(value)
            elif prop_name == "silicone_color":
                parsed = str(value).lower()
            elif prop_name == "cable_edge":
                parsed = str(value)
            else:
                return
            updated = update_electrode_array_props(self.placement, array_id, **{prop_name: parsed})
        except (ValueError, TypeError) as exc:
            self.report(f"电极外观参数无效。{exc}", "error")
            return
        self.change_placement(updated)

    def nudge_active_array(self, along_mm=0.0, across_mm=0.0, delta_deg=0.0):
        array_id = getattr(self.placement, "active_array_id", None)
        if not array_id:
            return
        target = self.placement.array(array_id)
        if target.locked:
            self.report(f"电极 {target.name} 已锁定，请先解锁。", "error")
            return
        surf_id = target.surface_id if target.surface_id in self.scene.pick_layers else self.placement_surface()
        if surf_id is None:
            self.report(NEED_ENVELOPE, "error")
            return
        try:
            updated, stats = transform_electrode_array(
                self.placement, array_id, self.scene.pick_layers[surf_id], surf_id,
                along_mm=float(along_mm), across_mm=float(across_mm), delta_deg=float(delta_deg),
                fast_preview=False, field=self.registration_field(surf_id),
            )
        except ValueError as exc:
            self.report(f"无法调整电极位置。{exc}", "error")
            return
        self.change_placement(updated)
        self.report(
            f"已调整电极 {target.name}（{stats['located_count']}/{stats['contact_count']} 触点，"
            f"间距偏差 {stats['max_spacing_dev_mm']:.2f} mm）。"
        )

    @staticmethod
    def _ray_hit_surface(surface, ray_origin, ray_dir):
        origin = np.asarray(ray_origin, dtype=float)
        direction = np.asarray(ray_dir, dtype=float)
        norm = float(np.linalg.norm(direction))
        if origin.shape != (3,) or direction.shape != (3,) or norm < 1e-8:
            return None
        direction = direction / norm
        start = origin - 500.0 * direction
        end = origin + 1500.0 * direction
        points, _cells = surface.ray_trace(start, end)
        if len(points):
            # Choose the intersection closest to the camera origin along the view ray.
            t_vals = (points - origin) @ direction
            best_idx = int(np.argmin(t_vals))
            return tuple(float(v) for v in points[best_idx])
        return None

    def set_array_drag_mode(self, mode):
        mode = str(mode or "camera").strip().lower()
        if mode not in ("camera", "edit"):
            mode = "camera"
        self.state.array_drag_mode = mode
        labels = {
            "camera": "自由视角（拖动旋转视角；拖中心绿球移电极，拖外圈环形箭头转电极）",
            "edit": "调整电极模式（拖中心绿球沿包络面移动电极，拖周边环形箭头旋转电极；Esc 返回自由视角）",
        }
        self.report(labels[mode])

    def _refresh_electrode_preview(self, displayed):
        arrays = getattr(displayed, "arrays", ()) or ()
        active_id = getattr(displayed, "active_array_id", None) or (arrays[0].array_id if arrays else "")
        visuals_by_id = {}
        active_gizmo = None
        for arr in arrays:
            if arr.array_id != active_id:
                continue
            surf_id = arr.surface_id if arr.surface_id in self.scene.pick_layers else self.placement_surface()
            surf = self.scene.pick_layers.get(surf_id) if surf_id else None
            want_gizmo = bool(arr.visible and not arr.locked)
            vis = build_array_visuals(
                displayed, arr.array_id, surface=surf, include_gizmo=want_gizmo, preview=True,
            )
            visuals_by_id[arr.array_id] = vis
            if want_gizmo and vis.gizmo:
                active_gizmo = vis.gizmo
        active_arrays = tuple(arr for arr in arrays if arr.array_id in visuals_by_id)
        if active_arrays:
            self.scene.sync_electrode_arrays(
                active_arrays, visuals_by_id, active_array_id=active_id, editing=self.state.editing,
                prune_missing=False,
            )
        self.scene.sync_array_gizmo(active_gizmo, visible=bool(active_gizmo))
        if active_gizmo:
            self.state.array_gizmo = {
                "array_id": active_id,
                "center_mm": list(active_gizmo["center_mm"]),
                "normal_mm": list(active_gizmo["normal_mm"]),
                "row_dir_mm": list(active_gizmo["row_dir_mm"]),
                "col_dir_mm": list(active_gizmo["col_dir_mm"]),
                "move_handle_mm": list(active_gizmo["move_handle_mm"]),
                "rotate_handle_mm": list(active_gizmo["rotate_handle_mm"]),
                "ring_radius_mm": float(active_gizmo["ring_radius_mm"]),
                "ring_points_mm": list(active_gizmo.get("ring_points_mm") or ()),
            }
        # Only update the contacts belonging to the moving array during live drag!
        active_arr = next((arr for arr in arrays if arr.array_id == active_id), None)
        names_to_update = list(active_arr.contact_names) if active_arr is not None else None
        self.scene.sync(
            displayed, self.state.editing, {}, names_to_update, show_grid_links=self.show_grid_links,
        )
        self.view.update()
        if hasattr(self, "multiview"):
            self.multiview.on_placement_updated(preview_throttle=True)

    def gizmo_move_array(self, array_id, ray_origin, ray_dir, fast_preview=True, commit=True):
        arrays = getattr(self.placement, "arrays", ()) or ()
        if not any(arr.array_id == array_id for arr in arrays):
            return
        if not fast_preview and not commit:
            if self._gizmo_drag_base is not None:
                self.project = self.project.update(self._gizmo_drag_base)
                self._gizmo_drag_base = None
                self.refresh()
            return
        if self._gizmo_drag_base is None:
            self._gizmo_drag_base = self.placement
        base = self._gizmo_drag_base
        target = base.array(array_id)
        if target.locked:
            self._gizmo_drag_base = None
            return
        surf_id = target.surface_id if target.surface_id in self.scene.pick_layers else self.placement_surface()
        if surf_id is None:
            self._gizmo_drag_base = None
            return
        surface = self.scene.pick_layers[surf_id]
        hit = self._ray_hit_surface(surface, ray_origin, ray_dir)
        if hit is None:
            if not fast_preview:
                self._gizmo_drag_base = None
            return
        try:
            updated, stats = transform_electrode_array(
                base, array_id, surface, surf_id,
                center_mm=hit, fast_preview=bool(fast_preview),
                field=self.registration_field(surf_id),
            )
        except ValueError:
            if not fast_preview:
                self.project = self.project.update(base)
                self._gizmo_drag_base = None
                self.refresh()
            return
        if fast_preview:
            self.project = self.project.update(updated)
            self._refresh_electrode_preview(updated)
        else:
            self.project = self.project.update(base)
            self._gizmo_drag_base = None
            self.change_placement(updated)
            self.report(
                f"已拖拽移动电极 {target.name}（{stats['located_count']}/{stats['contact_count']} 触点，"
                f"间距偏差 {stats['max_spacing_dev_mm']:.2f} mm）。"
            )

    def gizmo_rotate_array(self, array_id, delta_deg, fast_preview=True, commit=True):
        arrays = getattr(self.placement, "arrays", ()) or ()
        if not any(arr.array_id == array_id for arr in arrays):
            return
        if not fast_preview and not commit:
            if self._gizmo_drag_base is not None:
                self.project = self.project.update(self._gizmo_drag_base)
                self._gizmo_drag_base = None
                self.refresh()
            return
        if self._gizmo_drag_base is None:
            self._gizmo_drag_base = self.placement
        base = self._gizmo_drag_base
        target = base.array(array_id)
        if target.locked:
            self._gizmo_drag_base = None
            return
        surf_id = target.surface_id if target.surface_id in self.scene.pick_layers else self.placement_surface()
        if surf_id is None:
            self._gizmo_drag_base = None
            return
        try:
            updated, stats = transform_electrode_array(
                base, array_id, self.scene.pick_layers[surf_id], surf_id,
                delta_deg=float(delta_deg), fast_preview=bool(fast_preview),
                field=self.registration_field(surf_id),
            )
        except ValueError:
            if not fast_preview:
                self.project = self.project.update(base)
                self._gizmo_drag_base = None
                self.refresh()
            return
        if fast_preview:
            self.project = self.project.update(updated)
            self._refresh_electrode_preview(updated)
        else:
            self.project = self.project.update(base)
            self._gizmo_drag_base = None
            self.change_placement(updated)
            self.report(
                f"已旋转电极 {target.name} {float(delta_deg):+.1f}°（{stats['located_count']}/{stats['contact_count']} 触点，"
                f"间距偏差 {stats['max_spacing_dev_mm']:.2f} mm）。"
            )

    def gizmo_key_nudge(self, array_id, along_mm=0.0, across_mm=0.0, delta_deg=0.0, action="move"):
        if action == "camera":
            self.set_array_drag_mode("camera")
            return
        arrays = getattr(self.placement, "arrays", ()) or ()
        if not any(arr.array_id == array_id for arr in arrays):
            return
        if action == "delete":
            self.handle_array_action(array_id, "delete")
            return
        if getattr(self.placement, "active_array_id", None) != array_id:
            self.select_electrode_array(array_id)
        self.nudge_active_array(along_mm=along_mm, across_mm=across_mm, delta_deg=delta_deg)

    def start_template(self, rows, cols, pitch, prefix="G"):
        target = self.placement_surface()
        if target is None:
            self.report(NEED_ENVELOPE, "error")
            return
        try:
            template = ArrayTemplate(rows, cols, pitch, prefix)
        except (ValueError, TypeError) as exc:
            self.report(f"阵列参数无效。{exc}", "error")
            return
        self.cancel_landmark()
        self.clear_template()
        self.state.field_centre_mode = False
        self.template = template
        self.template_layer = target
        self.clear_registration()
        self.state.editing = True
        self.state.template_message = "点选新阵列的首触点"
        self.refresh()
        self.report("请在当前包络面确定首触点和编号方向。")

    def clear_template(self):
        self.clear_array_adjustment()
        self.template = None
        self.template_anchors = []
        self.template_layer = None
        self.state.editing = False
        self.state.template_message = ""

    def array_anchors(self):
        current = self.placement
        if current.array_shape is None or current.pitch_mm is None:
            return None
        rows, columns = current.array_shape
        if columns < 2:
            return None
        if current.array_anchors_mm:
            return current.array_anchors_mm
        corner_indices = (0, columns - 1) if rows == 1 else (0, columns - 1, (rows - 1) * columns)
        corners = tuple(current.contacts[index].xyz_mm for index in corner_indices)
        return corners if all(point is not None for point in corners) else None

    def start_array_adjustment(self):
        anchors = self.array_anchors()
        if anchors is None:
            return
        if any(contact.locked for contact in self.placement.contacts):
            self.report("请先解锁阵列中的触点，再整体调整。", "error")
            return
        self.clear_template()
        target = self.placement_surface()
        if target is None:
            self.report(NEED_ENVELOPE, "error")
            return
        self.clear_registration()
        self.stop_replay()
        self.template_layer = target
        self.state.adjusting_array = self.state.editing = True
        self.state.array_adjustment = "点击包络面移动首触点，也可用步进按钮微调。"
        self.refresh()

    def clear_array_adjustment(self):
        if self.state.adjusting_array:
            self.array_preview = None
            self.template_layer = None
            self.state.adjusting_array = self.state.editing = False
            self.state.array_can_apply = False
            self.state.array_adjustment = ""

    def cancel_array_adjustment(self):
        self.clear_array_adjustment()
        self.refresh()
        self.report("已取消阵列调整。")

    def nudge_array(self, along, across_rows, degrees):
        self.preview_array_move(along=along, across_rows=across_rows, degrees=degrees)

    def preview_array_move(self, **motion):
        if not self.state.adjusting_array:
            return
        surface_id = self.placement_surface()
        if surface_id is None:
            self.report(NEED_ENVELOPE, "error")
            return
        current = self.placement
        surface = self.scene.pick_layers[surface_id]
        first = self.array_preview.array_anchors_mm if self.array_preview is not None else self.array_anchors()
        try:
            self.array_preview, shift, spacing, located = compute_array_preview(
                current, surface, surface_id, self.registration_field(surface_id), first, **motion,
            )
        except ValueError as exc:
            self.report(f"无法调整阵列。{exc}", "error")
            return
        total = len(current.contacts)
        self.state.array_can_apply = located == total
        self.state.array_adjustment = (
            f"预览 {located}/{total} 个触点 · 最大投影位移 {shift:.2f} mm · "
            f"相邻间距最大偏差 {spacing:.2f} mm"
        )
        self.refresh()

    def apply_array_adjustment(self):
        if self.array_preview is None or not self.state.array_can_apply or self.placement_surface() is None:
            return
        preview = self.array_preview
        adjusted = replace(self.placement, contacts=preview.contacts, array_anchors_mm=preview.array_anchors_mm,
                           operative_field=preview.operative_field, registration=None)
        self.clear_array_adjustment()
        if adjusted == self.placement:
            self.refresh()
        else:
            self.change_placement(adjusted)
        self.report("已应用整体摆位。请复核触点位置后保存。")

    def pick_template(self, layer_id, point):
        field = self.registration_field(layer_id)
        if field is not None and not field.contains(point):
            self.report("请在已限定的术野内选取阵列参考点。", "error")
            return
        if self.template_layer not in (None, layer_id):
            self.report("请继续在第一次点选的表面标定方向。", "error")
            return
        self.template_layer = layer_id
        self.template_anchors.append(point)
        if len(self.template_anchors) < self.template.anchors_needed:
            self.state.template_message = ("点选首行末端的方向" if len(self.template_anchors) == 1
                                           else "点选首列末端的方向")
            self._sync_mode_indicators()
            return
        surface = self.scene.pick_layers[layer_id]
        try:
            first, across, down = self.template.directions(self.template_anchors)
            center_guess = (
                first
                + 0.5 * (self.template.columns - 1) * self.template.pitch_mm * across
                + 0.5 * (self.template.rows - 1) * self.template.pitch_mm * down
            )
            _, snapped_center = surface.find_closest_cell(center_guess, return_closest_point=True)
            seed = Placement(
                (Contact(f"{self.template.prefix}01", None, None, "unavailable", "unavailable"),),
                stage="阵列模板 · 待复核",
                photo_ids=self.placement.photo_ids,
                operative_field=asdict(field) if field is not None else None,
            )
            placement, _array_id, stats = place_electrode_array(
                seed,
                surface,
                layer_id,
                center_mm=tuple(float(v) for v in snapped_center),
                rows=self.template.rows,
                cols=self.template.columns,
                pitch_mm=self.template.pitch_mm,
                prefix=self.template.prefix,
                contact_diameter_mm=float(self.state.template_diameter or 2.3),
                silicone_thickness_mm=float(self.state.template_thickness or 0.65),
                view_right=tuple(float(v) for v in across),
                view_up=(tuple(float(v) for v in (-down)) if self.template.rows > 1 else None),
                field=field,
            )
            placement = replace(
                placement,
                stage="阵列模板 · 待复核",
                array_shape=(self.template.rows, self.template.columns),
                pitch_mm=self.template.pitch_mm,
                array_anchors_mm=tuple(tuple(map(float, anchor)) for anchor in self.template_anchors),
                operative_field=asdict(field) if field is not None else None,
            )
            shift = stats["max_shift_mm"]
            spacing = stats["max_spacing_dev_mm"]
        except ValueError as exc:
            self.template_anchors.pop()
            self.report(f"方向待确认。{exc}", "error")
            return
        self.clear_template()
        self.change_project(self.project.add(placement))
        located = sum(contact.xyz_mm is not None for contact in placement.contacts)
        self.report(
            f"已生成 {located}/{len(placement.contacts)} 个贴合建议（半透明电极模型）。"
            f"最大位移 {shift:.2f} mm，相邻间距最大偏差 {spacing:.2f} mm。"
        )

    def set_left_tab(self, tab):
        if tab == "photo" and self.case.photos:
            self.state.left_tab = "photo"
        elif tab == "contacts":
            self.state.left_tab = "contacts"
        elif tab == "arrays":
            self.state.left_tab = "arrays"

    def set_scene_param_tab(self, tab):
        allowed = {"layers", "parcellation", "envelope", "t1", "vascular"}
        if tab in allowed:
            self.state.scene_param_tab = tab

    def set_active_tab(self, tab):
        self.state.active_tab = tab

    async def focus_slice_panel(self):
        if self.case.reference_image is None:
            return
        self.state.active_tab = "slices"
        await self.show_slices()

    def _active_electrode_center(self):
        arrays = getattr(self.placement, "arrays", ()) or ()
        if arrays:
            active_id = getattr(self.placement, "active_array_id", None) or arrays[0].array_id
            arr = next((item for item in arrays if item.array_id == active_id), arrays[0])
            if arr.center_mm is not None:
                return tuple(float(v) for v in arr.center_mm)
            pts = [
                self.placement.contact(name).xyz_mm
                for name in arr.contact_names
                if self.placement.contact(name).xyz_mm is not None
            ]
            if pts:
                return tuple(float(v) for v in np.mean(pts, axis=0))
        localized = [contact.xyz_mm for contact in self.placement.contacts if contact.xyz_mm is not None]
        if localized:
            return tuple(float(v) for v in np.mean(localized, axis=0))
        return None

    def _sync_active_pivot(self, client_camera=None):
        if self.state.overlay or not self.state.pivot_on_electrode:
            return
        pivot = self._active_electrode_center()
        if pivot is None:
            return
        applied = self.scene.set_camera_pivot(pivot, client_camera)
        if applied is not None and hasattr(self, "view"):
            self.view.push_camera(center_of_rotation=applied)

    def toggle_electrode_pivot(self, enabled, client_camera=None):
        if self.state.overlay:
            self.state.pivot_on_electrode = False
            self.report("照片叠加对齐期间相机与照片绑定；退出叠加后可切换旋转中心。")
            return
        flag = bool(enabled)
        if flag:
            pivot = self._active_electrode_center()
            if pivot is None:
                self.state.pivot_on_electrode = False
                self.report("当前尚无已定位电极，继续以大脑中心为旋转中心。")
                return
            self.state.pivot_on_electrode = True
            applied = self.scene.set_camera_pivot(pivot, client_camera)
            if applied is not None and hasattr(self, "view"):
                self.view.push_camera(center_of_rotation=applied)
            self.report("已切换为以当前电极中心为三维旋转中心。")
        else:
            self.state.pivot_on_electrode = False
            pivot = tuple(float(v) for v in self.scene.brain_center)
            applied = self.scene.set_camera_pivot(pivot, client_camera)
            if applied is not None and hasattr(self, "view"):
                self.view.push_camera(center_of_rotation=applied)
            self.report("已恢复以大脑中心为三维旋转中心。")

    def set_camera_preset(self, preset_id, client_camera=None):
        if self.state.overlay:
            self.report("照片叠加对齐期间相机与照片绑定；退出叠加后可切换 RAS 解剖视角。")
            return
        pivot_override = self._active_electrode_center() if self.state.pivot_on_electrode else None
        applied = self.scene.apply_camera_preset(preset_id, client_camera, pivot_override=pivot_override)
        if applied is None:
            return
        preset, centre = applied
        self.state.camera_preset = preset["id"]
        self.state.camera_axis_hint = f'{preset["name"]} {preset["code"]} · {preset["axes"]}'
        self.view.push_camera(center_of_rotation=centre)

    def reset_camera(self):
        eye, centre, up, scale = self.scene.base_camera
        if self.state.pivot_on_electrode and (pivot := self._active_electrode_center()) is not None:
            offset = eye - centre
            centre = np.asarray(pivot, dtype=float)
            eye = centre + offset
        camera = self.scene.plotter.camera
        camera.SetPosition(*eye)
        camera.SetFocalPoint(*centre)
        camera.SetViewUp(*up)
        camera.SetParallelProjection(True)
        camera.SetParallelScale(scale)
        self.scene.plotter.renderer.ResetCameraClippingRange()
        self.state.overlay = False
        self.overlay_pose = None
        self.state.camera_preset = ""
        self.state.camera_axis_hint = (
            "初始视角 · A ↑  R →" if self.case.synthetic else f"初始聚焦 · {self.case.frame_id}"
        )
        self._sync_mode_indicators()
        self.view.push_camera(center_of_rotation=centre.tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, help="local folder for project data and exports")
    case_input = parser.add_mutually_exclusive_group()
    case_input.add_argument("--braintrace", type=Path, help="BrainTRACE case folder or a parent with one case")
    case_input.add_argument("--case-manifest", type=Path, help="manifest JSON for a case with prepared images")
    case_input.add_argument("--fsaverage", type=Path, help="local FreeSurfer fsaverage directory for a template demo")
    parser.add_argument("--electrode-frame", choices=("surface-ras", "scanner-ras", "scanner-lps"),
                        help="coordinate space of the input electrodes file")
    parser.add_argument("--photo", type=Path, action="append", default=[], help="oriented operative photo (repeatable)")
    parser.add_argument("--brain-mask", type=Path, help="registered binary brain mask for a BrainTRACE case")
    parser.add_argument("--vascular", type=Path, help="registered vascular scalar volume or mask (e.g. slicer_vasc.mgz)")
    parser.add_argument("--power-table", type=Path, help="versioned TSV or CSV of externally computed band power")
    parser.add_argument("--calibration", type=Path, help="intrinsics JSON with optional initial landmarks for the first photo")
    parser.add_argument("--photo-calibration", nargs=2, metavar=("PHOTO_NUMBER", "JSON"), action="append", default=[],
                        help="bind a calibration to a numbered photo; repeatable")
    parser.add_argument("--recording", type=Path, help="EDF, BrainVision .vhdr, or NWB recording")
    parser.add_argument("--channels", type=Path, help="TSV or CSV mapping recording channels to placement contacts")
    parser.add_argument("--nwb-series", help="NWB acquisition series name")
    parser.add_argument("--import-electrodes", type=Path, action="append", default=[],
                        help="external coordinate TSV or CSV, as a separate placement")
    parser.add_argument("--import-frame", choices=("surface-ras", "scanner-ras", "scanner-lps"))
    parser.add_argument("--import-localization", type=Path, action="append", default=[],
                        help="directory containing a complete ECoLoc localization export for this case")
    parser.add_argument("--import-home", help=argparse.SUPPRESS)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--no-browser", action="store_true", help="do not open a browser on startup")
    args = parser.parse_args()
    try:
        photo_calibrations = [(int(index), Path(path)) for index, path in args.photo_calibration]
    except ValueError:
        parser.error("--photo-calibration requires a 1-based photo number")
    if args.braintrace and not args.electrode_frame:
        parser.error("--braintrace requires --electrode-frame")
    if bool(args.recording) != bool(args.channels):
        parser.error("--recording and --channels must be provided together")
    if args.import_electrodes and not args.import_frame:
        parser.error("--import-electrodes requires --import-frame")
    if args.import_electrodes and not (args.braintrace or args.case_manifest):
        parser.error("--import-electrodes requires a specified anatomical reference case")
    if args.brain_mask and not args.braintrace:
        parser.error("--brain-mask requires --braintrace")
    if args.braintrace:
        case = load_braintrace(args.braintrace, args.electrode_frame, args.photo, args.brain_mask)
    elif args.case_manifest:
        case = load_manifest(args.case_manifest, args.photo)
    elif args.fsaverage:
        case = fsaverage_case(args.fsaverage)
    else:
        case = synthetic_case()
    if args.vascular:
        if case.reference_image is None:
            parser.error("--vascular requires a case with a 3D reference image")
        case = replace(case, vascular_volume=load_vascular_volume(args.vascular, case.reference_image))
    workspace = args.workspace or Path(".ecoloc") / ("demo" if case.synthetic else case.case_id)
    recording = Recording(args.recording, args.nwb_series) if args.recording else None
    try:
        app = Workbench(case, workspace.resolve(), power_table=args.power_table, calibration_file=args.calibration,
                        recording=recording, channel_file=args.channels, coordinates=args.import_electrodes,
                        coordinate_frame=args.import_frame, localizations=args.import_localization,
                        photo_calibrations=photo_calibrations, import_home=args.import_home)
        app.server.start(host="127.0.0.1", port=args.port, open_browser=not args.no_browser, timeout=0)
    finally:
        if recording:
            recording.close()


if __name__ == "__main__":
    main()
