"""Dependency-light DICOM inventory and deterministic series staging."""

import inspect
from math import isfinite
import os
from pathlib import Path


PATIENT_OUTPUT_DIRECTORIES = {
    "ecoloc", "derivatives", "qc", "work", "transforms", "envelope", "vascular", "placement", "mni_1mm",
}


def thickness_hint(spacing):
    maximum = None
    if spacing is not None and len(spacing) == 3 and all(value is not None and isfinite(value) and value > 0
                                                         for value in spacing):
        maximum = float(max(spacing))
    classification = "unknown" if maximum is None else ("thick" if maximum > 2.0 else "thin")
    return {"max_spacing_mm": maximum, "scan_thickness_class": classification}


def _ordinary_files(path, *, patient_only=False, input_only=True):
    if path.is_file():
        yield path
        return
    is_junction = getattr(Path, "is_junction", lambda path: False)
    for directory, subdirectories, names in os.walk(path):
        directory = Path(directory)
        subdirectories[:] = [name for name in subdirectories if not (directory / name).is_symlink()
                             and not is_junction(directory / name)]
        if patient_only:
            subdirectories[:] = [name for name in subdirectories if not name.startswith(".")
                                 and name.lower() not in PATIENT_OUTPUT_DIRECTORIES
                                 and (not input_only or directory != path or name.lower() == "input")]
        for name in names:
            item = directory / name
            if (not patient_only or not name.startswith(".")) and not item.is_symlink() and item.is_file():
                yield item


def dicom_program(mode, source, series_id=None, output=None):
    """This function also runs in the existing container with only pinned positional arguments."""
    from contextlib import ExitStack
    from pathlib import Path
    import hashlib
    from zipfile import ZipFile

    import numpy as np
    import pydicom
    from pydicom.uid import MRImageStorage

    convert = mode == "stage"

    def vector(value, size):
        try:
            array = np.asarray(value, dtype=float)
            return array if array.shape == (size,) and np.isfinite(array).all() else None
        except (TypeError, ValueError):
            return None

    def number(value):
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    root = Path(source)
    series = {}
    warnings = []
    tags = ["SeriesInstanceUID", "StudyDate", "SeriesDate", "AcquisitionDate", "SeriesDescription", "ProtocolName",
            "Rows", "Columns", "NumberOfFrames", "PixelSpacing", "SpacingBetweenSlices", "SliceThickness",
            "ImageOrientationPatient", "ImagePositionPatient", "ImageType", "SOPClassUID", "Modality",
            "FrameOfReferenceUID", "EchoNumbers", "EchoTime", "TemporalPositionIdentifier", "PhotometricInterpretation"]
    with ExitStack() as stack:
        if root.is_file() and root.suffix.lower() == ".zip":
            archive = stack.enter_context(ZipFile(root))
            files = (entry for entry in archive.infolist() if not entry.is_dir())

            def source_stream(entry):
                if entry.file_size > 256 * 1024 * 1024:
                    raise ValueError("DICOM 压缩包内的单份实例已超过 256 MiB。")
                return archive.open(entry)
        else:
            files = _ordinary_files(root, patient_only=mode == "patient_inventory")

            def source_stream(entry):
                return entry.open("rb")

        for index, entry in enumerate(files):
            if index >= 30_000:
                if convert:
                    raise ValueError("DICOM 来源超过 30000 个文件。请选择更小的目录或 ZIP。")
                warnings.append("DICOM 盘点已达 30000 文件上限。请选择更小的目录或 ZIP。")
                break
            try:
                name = entry.filename if hasattr(entry, "filename") else entry.name
                if Path(name).suffix.lower() not in ("", ".dcm", ".dicom", ".ima"):
                    with source_stream(entry) as stream:
                        if stream.read(132)[128:] != b"DICM":
                            continue
                with source_stream(entry) as stream:
                    data = pydicom.dcmread(stream, stop_before_pixels=True, specific_tags=tags, force=True)
                uid = str(data.get("SeriesInstanceUID", ""))
                extents = [int(data.get("Rows", 0)), int(data.get("Columns", 0)), int(data.get("NumberOfFrames", 1))]
                if not pydicom.uid.UID(uid).is_valid or min(extents) <= 0:
                    continue
                if not convert or series_id == f"dicom:{uid}":
                    series.setdefault(uid, []).append((entry, data))
            except (OSError, ValueError, TypeError, EOFError):
                continue

        results = []
        for uid, instances in sorted(series.items()):
            first = instances[0][1]
            problems = []
            positions = []
            frames = sum(int(item.get("NumberOfFrames", 1)) for _, item in instances)
            shape = [int(first.Columns), int(first.Rows), frames]
            orientation = vector(first.get("ImageOrientationPatient"), 6)
            pixel_spacing = vector(first.get("PixelSpacing"), 2)
            slice_spacing = number(first.get("SpacingBetweenSlices", first.get("SliceThickness")))
            image_types = [str(item.get("ImageType", "")).upper() for _, item in instances]
            kind = "acquired" if all("ORIGINAL" in value for value in image_types) else "unknown"
            if any("DERIVED" in value for value in image_types):
                kind = "derived"
            if first.get("Modality") != "MR" or any(item.get("SOPClassUID") != MRImageStorage for _, item in instances):
                problems.append("转换仅支持经典单帧 MR DICOM。")
            if (any(int(item.get("NumberOfFrames", 1)) != 1 for _, item in instances)
                    or any("MOSAIC" in value for value in image_types)):
                problems.append("此序列包含增强、多帧或拼块数据。")
            if any(len({str(item.get(tag, "")) for _, item in instances}) > 1 for tag in (
                "EchoNumbers", "EchoTime", "TemporalPositionIdentifier", "FrameOfReferenceUID", "Rows", "Columns",
            )):
                problems.append("此序列包含多回波、多时间点、宽高变化或多个参考坐标系。")
            if shape[2] < 3 or orientation is None or pixel_spacing is None or np.any(pixel_spacing <= 0):
                problems.append("此序列缺少至少三张切片或有效的体素几何。")
            else:
                row, column = orientation[:3], orientation[3:]
                normal = np.cross(row, column)
                consistent = np.allclose([np.linalg.norm(row), np.linalg.norm(column), row @ column],
                                         [1, 1, 0], rtol=0, atol=1e-4)
                for entry, item in instances:
                    position = vector(item.get("ImagePositionPatient"), 3)
                    current_orientation = vector(item.get("ImageOrientationPatient"), 6)
                    current_spacing = vector(item.get("PixelSpacing"), 2)
                    if (position is None or current_orientation is None or current_spacing is None
                            or not np.allclose(current_orientation, orientation, rtol=0, atol=1e-4)
                            or not np.allclose(current_spacing, pixel_spacing, rtol=0, atol=1e-4)):
                        consistent = False
                        break
                    positions.append((normal @ position, position, entry))
                if consistent:
                    positions.sort(key=lambda position: position[0])
                    deltas = np.diff([position[1] for position in positions], axis=0)
                    slice_spacing = float(np.median(deltas @ normal))
                    consistent = slice_spacing > 0 and np.allclose(deltas, normal * slice_spacing, rtol=0, atol=0.02)
                if not consistent:
                    problems.append("切片方向、位置或间距不一致，可能含重复、缺失或倾斜切片。")

            if convert:
                if problems:
                    raise ValueError(" ".join(problems))
                digest = hashlib.sha256()
                bytes_written = 0
                for index, (_, _, entry) in enumerate(positions):
                    target = Path(output) / f"{index:06d}.dcm"
                    instance = hashlib.sha256()
                    with source_stream(entry) as stream, target.open("xb") as destination:
                        while chunk := stream.read(4 * 1024**2):
                            bytes_written += len(chunk)
                            if bytes_written > 8 * 1024**3:
                                raise ValueError("选定 DICOM 序列超过 8 GiB 暂存上限。")
                            destination.write(chunk)
                            instance.update(chunk)
                    digest.update(instance.digest())
                (Path(output) / "series.sha256").write_text(digest.hexdigest(), encoding="ascii")
                return None

            description = str(first.get("SeriesDescription") or first.get("ProtocolName") or "DICOM MR")
            spacing = [float(pixel_spacing[1]), float(pixel_spacing[0]), slice_spacing] if pixel_spacing is not None else None
            results.append({"id": f"dicom:{uid}", "series_uid": uid, "description": description[:256], "label": description[:256],
                            "scan_date": str(first.get("AcquisitionDate") or first.get("SeriesDate") or first.get("StudyDate") or ""),
                            "format": "dicom", "shape": shape, "spacing": spacing, **thickness_hint(spacing),
                            "slice_thickness": number(first.get("SliceThickness")), "source_kind": kind,
                            "warnings": problems, "convertible": not problems})
        if convert:
            raise ValueError("在 DICOM 来源中找不到已选择的序列。")
    return {"items": results, "warnings": warnings}


_DICOM_PROGRAM = (
    "from math import isfinite\nimport os\nfrom pathlib import Path\nimport json\nimport sys\n"
    f"PATIENT_OUTPUT_DIRECTORIES = {sorted(PATIENT_OUTPUT_DIRECTORIES)!r}\n"
    + inspect.getsource(thickness_hint) + inspect.getsource(_ordinary_files) + inspect.getsource(dicom_program)
)
DICOM_SCRIPT = _DICOM_PROGRAM + "\nresult = dicom_program(*sys.argv[1:])\nif result is not None: print(json.dumps(result))\n"
PATIENT_DICOM_SCRIPT = _DICOM_PROGRAM + '\nprint(json.dumps(dicom_program("patient_inventory", sys.argv[2])))\n'


