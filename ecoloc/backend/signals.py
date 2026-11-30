"""Local recording adapters and a single Welch path for offline analysis and replay."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import csv
import math

import numpy as np
from scipy.signal import welch

from .analysis import PowerRow
from .case import file_hash


class Recording:
    def __init__(self, path, series=None):
        self.path = Path(path)
        self.series = series
        self.raw = None
        self.container = None
        self.nwb = None
        self.starting_time_s = 0.
        self.recording_start_utc = None
        self.source_hash = file_hash(self.path)
        self.identity = "REC-" + self.source_hash[:12]
        if self.path.suffix.lower() == ".nwb":
            self._open_nwb(series)
        else:
            self._open_mne()

    def _open_mne(self):
        from mne.io import read_raw_brainvision, read_raw_edf

        loaders = {".edf": read_raw_edf, ".vhdr": read_raw_brainvision}
        if self.path.suffix.lower() not in loaders:
            raise ValueError("录制须为 EDF、BrainVision .vhdr 或 NWB")
        self.raw = loaders[self.path.suffix.lower()](self.path, preload=False, verbose="ERROR")
        if measured := self.raw.info["meas_date"]:
            self.recording_start_utc = measured.isoformat()
        self.channels = tuple(self.raw.ch_names)
        self.rate = float(self.raw.info["sfreq"])
        self.highcut = float(self.raw.info["lowpass"] or self.rate / 2)
        self.num_samples = self.raw.n_times
        self.bad = set(self.raw.info["bads"])
        if self.path.suffix.lower() == ".vhdr" and self.raw.filenames[0]:
            signal_hash = file_hash(Path(self.raw.filenames[0]))
            self.source_hash = sha256((self.source_hash + signal_hash).encode("ascii")).hexdigest()
            self.identity = "REC-" + self.source_hash[:12]

    def _open_nwb(self, series_name):
        from pynwb import NWBHDF5IO
        from pynwb.ecephys import ElectricalSeries

        self.container = NWBHDF5IO(str(self.path), mode="r", load_namespaces=True)
        try:
            nwb_file = self.container.read()
            self.recording_start_utc = nwb_file.session_start_time.isoformat()
            choices = [value for value in nwb_file.acquisition.values() if isinstance(value, ElectricalSeries)]
            if series_name:
                choices = [candidate for candidate in choices if candidate.name == series_name]
            if len(choices) != 1:
                raise ValueError("NWB 需要选定一个 acquisition ElectricalSeries")
            self.nwb = choices[0]
            if self.nwb.rate is None or self.nwb.timestamps is not None:
                raise ValueError("NWB 需提供均匀采样的 rate/starting_time")
            self.rate = float(self.nwb.rate)
            self.starting_time_s = float(self.nwb.starting_time)
            self.highcut = self.rate / 2
            self.num_samples = self.nwb.data.shape[0]
            table = self.nwb.electrodes.table
            indices = np.asarray(self.nwb.electrodes.data[:], dtype=int)
            column = table["label"] if "label" in table.colnames else table.id
            values = column[:]
            self.channels = tuple(value.decode("utf-8") if isinstance(value, bytes) else str(value)
                                  for value in np.asarray(values)[indices])
            if len(self.channels) != len(set(self.channels)):
                raise ValueError("NWB 导联标签必须唯一")
            self.bad = set()
        except Exception:
            self.close()
            raise

    @property
    def duration(self):
        return self.num_samples / self.rate

    def bounds(self, start_s, end_s):
        if not all(map(math.isfinite, (start_s, end_s))) or not 0 <= start_s < end_s <= self.duration + 1e-9:
            raise ValueError("录制时间窗无效或超出数据")
        return int(round(start_s * self.rate)), min(int(round(end_s * self.rate)), self.num_samples)

    def get_data(self, channels, start, stop):
        if self.raw is not None:
            return self.raw.get_data(picks=list(channels), start=start, stop=stop, reject_by_annotation="NaN")
        indices = [self.channels.index(name) for name in channels]
        data = np.asarray(self.nwb.data[start:stop], dtype=float).reshape(stop - start, -1).T[indices]
        scale = self.nwb.channel_conversion
        if scale is not None:
            data *= np.asarray(scale[:], dtype=float)[indices, None]
        return data * float(self.nwb.conversion) + float(self.nwb.offset)

    def close(self):
        if self.raw is not None:
            self.raw.close()
            self.raw = None
        if self.container is not None:
            self.container.close()
            self.container = None


@dataclass(frozen=True)
class ChannelMapping:
    placement_id: str
    channel_id: str
    contacts: tuple[str, ...]
    recording_interval_s: tuple[float, float] | None = None


def read_channel_mapping(path, placements, recording):
    names = {p.placement_id: {contact.name for contact in p.contacts} for p in placements}
    result = []
    seen = set()
    path = Path(path)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t" if path.suffix.lower() == ".tsv" else ",")
        if not {"placement_id", "channel_id", "contacts"}.issubset(reader.fieldnames or ()):
            raise ValueError("导联映射需要 placement_id、channel_id、contacts")
        time_columns = {"placement_start_s", "placement_end_s"} & set(reader.fieldnames)
        if time_columns and len(time_columns) != 2:
            raise ValueError("导联映射须同时提供摆位开始和结束列")
        for line, row in enumerate(reader, 2):
            placement_id, channel_id, contacts = ((row[key] or "").strip() for key in ("placement_id", "channel_id", "contacts"))
            contact_names = tuple(item.strip() for item in contacts.split("|") if item.strip())
            if (placement_id not in names or channel_id not in recording.channels or not 1 <= len(contact_names) <= 2
                    or len(set(contact_names)) != len(contact_names) or not set(contact_names).issubset(names[placement_id])):
                raise ValueError(f"导联映射第 {line} 行与录制或摆位中的触点不符")
            key = placement_id, channel_id
            if key in seen:
                raise ValueError(f"导联映射第 {line} 行重复")
            seen.add(key)
            interval = None
            if time_columns:
                try:
                    begin, finish = (float(row[key]) for key in ("placement_start_s", "placement_end_s"))
                    first, last = recording.bounds(begin, finish)
                    if first >= last:
                        raise ValueError("摆位区间内没有采样")
                    interval = first / recording.rate, last / recording.rate
                except (ValueError, TypeError) as exc:
                    raise ValueError(f"导联映射第 {line} 行的摆位时间无效") from exc
            result.append(ChannelMapping(placement_id, channel_id, contact_names, interval))
    if not result:
        raise ValueError("导联映射为空")
    intervals = {}
    for entry in result:
        interval = intervals.setdefault(entry.placement_id, entry.recording_interval_s)
        if interval != entry.recording_interval_s:
            raise ValueError("同一次摆位的所有导联必须使用相同的录制区间")
    if len(intervals) > 1:
        if any(interval is None for interval in intervals.values()):
            raise ValueError("同一录制映射至多次摆位时，须分别提供摆位录制区间")
        ordered = sorted(intervals.values())
        if any(previous[1] > current[0] for previous, current in zip(ordered, ordered[1:])):
            raise ValueError("同一录制中的摆位区间不得重叠")
    return tuple(result)


def mapped_interval(recording, mapping, placement_id):
    entry = next((item for item in mapping if item.placement_id == placement_id), None)
    return (entry.recording_interval_s or (0., recording.duration)) if entry else None


def integrate_bands(samples, rate, config):
    nfft = max(8, int(round(config.welch_seconds * rate)))
    finite = np.isfinite(samples)
    changes = np.flatnonzero(np.diff(np.r_[False, finite, False])).reshape(-1, 2)
    density = None
    segments = 0
    for start, end in changes:
        count = 1 + (end - start - nfft) // (nfft - nfft // 2)
        if count <= 0:
            continue
        frequencies, power = welch(
            samples[start:end], fs=rate, nperseg=nfft, noverlap=nfft // 2, window="hann",
            detrend="constant", scaling="density", average="mean",
        )
        density = power * count if density is None else density + power * count
        segments += count
    if not segments:
        return None, None
    density /= segments
    df = rate / nfft
    valid = frequencies > 0.
    if config.line_hz:
        harmonic = np.round(frequencies / config.line_hz)
        valid &= (harmonic == 0) | (np.abs(frequencies - harmonic * config.line_hz) > max(df, 1.))
    scale = np.sum(density[valid]) * df if config.normalization == "relative" else 1.
    if scale <= 0:
        return None, None
    results = []
    for low, high in (config.beta_hz, config.hfa_hz):
        usable = valid & (frequencies >= low) & (frequencies <= high)
        results.append(float(np.sum(density[usable]) * df / scale) if np.any(usable) else None)
    return tuple(results)


def compute_powers(recording, placement, mapping, start_s, end_s, config):
    start, stop = recording.bounds(start_s, end_s)
    interval = mapped_interval(recording, mapping, placement.placement_id)
    if interval is None:
        raise ValueError("当前摆位没有原始导联映射")
    placement_start, placement_stop = recording.bounds(*interval)
    if not interval[0] - 1e-9 <= start_s < end_s <= interval[1] + 1e-9 or not (
        placement_start <= start < stop <= placement_stop
    ):
        raise ValueError("频谱窗口超出当前摆位的录制区间")
    if max(config.beta_hz[1], config.hfa_hz[1]) >= recording.rate / 2 or max(config.beta_hz[1], config.hfa_hz[1]) > recording.highcut:
        raise ValueError("指定频率超出有效采样带宽")
    if stop - start < config.welch_seconds * recording.rate:
        raise ValueError("时间窗短于一个 Welch 分段")
    entries = [row for row in mapping if row.placement_id == placement.placement_id]
    data = recording.get_data([row.channel_id for row in entries], start, stop)
    unit = "ratio" if config.normalization == "relative" else "V²"
    rows = []
    for row, samples in zip(entries, data):
        bad = row.channel_id in recording.bad or any(placement.contact(name).bad_channel for name in row.contacts)
        beta, hfa = (None, None) if bad else integrate_bands(samples, recording.rate, config)
        reason = "坏道" if bad else "有效段不足" if beta is None and hfa is None else ""
        rows.append(PowerRow(
            placement.placement_id, recording.identity, row.channel_id, row.contacts,
            start / recording.rate, stop / recording.rate, beta, hfa, unit, reason,
            "recording", recording.source_hash, float(np.count_nonzero(np.isfinite(samples)) / recording.rate),
            recording.starting_time_s,
            recording.recording_start_utc,
            interval[0],
            interval[1],
        ))
    return tuple(rows)
