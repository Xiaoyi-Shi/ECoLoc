"""Extract the ventricular display layer from FreeSurfer label volumes."""

import nibabel as nib
from nibabel.processing import resample_from_to
import numpy as np

from .imaging import MaskVolume, affine_ok


VENTRICLE_LAYER_ID = "ventricles"
VENTRICLE_LABEL = "脑室"
VENTRICLE_MASK_LABEL = "脑室掩膜"
VENTRICLE_COLOR = "#60a5fa"
VENTRICLE_OPACITY = 0.65
NATIVE_VENTRICLES_MASK = "native_space/ventricles_mask.nii.gz"
NATIVE_VENTRICLES_SURFACE = "native_space/surfaces/ventricles.vtp"
ENVELOPE_ASEG_LABELS = "envelope/aseg.nii.gz"
VENTRICLE_ASEG_IDS = (4, 5, 14, 15, 43, 44, 31, 63)


def extract_ventricles_from_aseg(aseg_image, reference, *, tumor_mask=None):
    """Return aligned integer ASEG labels and optional ventricular mask and mesh."""
    labels = np.asarray(aseg_image.dataobj)
    if labels.ndim != 3 or not labels.size or np.iscomplexobj(labels) or not np.isfinite(labels).all():
        raise ValueError("FreeSurfer ASEG 须为三维体积且标签必须为有限数值。")
    if labels.dtype.kind == "f" and np.any(labels != np.rint(labels)):
        raise ValueError("FreeSurfer ASEG 标签须为整数。")
    minimum, maximum = labels.min(), labels.max()
    if minimum < np.iinfo(np.int32).min or maximum > np.iinfo(np.int32).max:
        raise ValueError("FreeSurfer ASEG 标签超出整数范围。")
    dtype = np.int32 if minimum < -32768 or maximum > 32767 else np.int16
    image = nib.Nifti1Image(labels.astype(dtype, copy=False), affine_ok(aseg_image.affine))
    aligned = resample_from_to(image, (reference.shape, affine_ok(reference.affine)), order=0)
    aligned.header.set_xyzt_units("mm")

    mask = np.isin(np.asarray(aligned.dataobj), VENTRICLE_ASEG_IDS)
    if tumor_mask is not None:
        excluded = np.asarray(tumor_mask, dtype=bool)
        if excluded.shape != reference.shape:
            raise ValueError("病灶掩膜形状与参考影像不一致。")
        mask &= ~excluded
    if not mask.any():
        return aligned, None, None

    volume = MaskVolume(VENTRICLE_MASK_LABEL, mask, reference.affine)
    mesh = volume.surface()
    try:
        smoothed = mesh.smooth_taubin(n_iter=15, pass_band=0.1)
        if smoothed.n_faces and np.isfinite(smoothed.points).all():
            mesh = smoothed
    except Exception:
        # The original marching-cubes mesh is also suitable for display.
        pass
    mesh = mesh.triangulate(pass_verts=False, pass_lines=False)
    if not mesh.n_faces or not np.isfinite(mesh.points).all():
        raise ValueError("脑室表面缺少有效的三角形。")
    return aligned, volume, mesh


def write_ventricle_assets(root, mask, mesh):
    """Write a native-space mask and surface to a case or its staging directory."""
    image = nib.Nifti1Image(mask.mask.astype(np.uint8), mask.affine)
    image.header.set_xyzt_units("mm")
    surface = root / NATIVE_VENTRICLES_SURFACE
    surface.parent.mkdir(parents=True, exist_ok=True)
    nib.save(image, root / NATIVE_VENTRICLES_MASK)
    mesh.save(surface)
    return {
        "ventricles": NATIVE_VENTRICLES_MASK,
        "ventricles_surface": {"path": NATIVE_VENTRICLES_SURFACE, "frame": "scanner-ras"},
    }
