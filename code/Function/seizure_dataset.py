"""作用：解析发作摘要、对齐脉冲历史，并构造带预测标签的样本。

输入：调用方提供的 summary_root/{patient}/{patient}-summary.txt 和
    data_root/spike/{patient}/*_spike.npz；默认根目录由训练脚本指定。
输出：记录列表、状态/变化张量及标签等内存返回值；本模块不写文件。
"""

from dataclasses import dataclass, field  # 定义 Recording 数据类。
from pathlib import Path  # 路径操作、文件读取。
import re  # 正则提取发作时间和通道名。
import warnings  # 发出缺失/旧版文件警告。

import numpy as np  # 数组运算、索引构造、标签计算。
from torch.utils.data import Dataset  # 继承 PyTorch Dataset 接口。

from Function.spike_encoding import ENCODING_VERSION  # 校验 spike 编码版本。


# CHB-MIT 的 17 条双极导联（所有患者共有的子集）。
COMMON_CHANNELS = (
    "FP1-F7", "F7-T7", "T7-P7", "P7-O1", "FP1-F3", "F3-C3",
    "C3-P3", "P3-O1", "FP2-F4", "F4-C4", "C4-P4", "P4-O2",
    "FP2-F8", "F8-T8", "T8-P8", "P8-O2", "FZ-CZ",
)


def subject_id(patient):
    """CHB-MIT records chb01 and chb21 from the same person."""
    # chb21 实际是 chb01 的同一位受试者，合并为同一组别。
    return "chb01" if patient == "chb21" else patient


def _clock_seconds(value):
    """把 HH:MM:SS 格式的时间字符串转换为当天的秒数。"""
    # 去除首尾空白并按冒号分割。
    parts = value.strip().split(":")
    # 必须正好三段。
    if len(parts) != 3:
        raise ValueError(f"invalid summary clock: {value}")
    # 转整数。
    hour, minute, second = map(int, parts)
    # 校验时间范围。
    if hour < 0 or not 0 <= minute < 60 or not 0 <= second < 60:
        raise ValueError(f"invalid summary clock: {value}")
    # 计算当天秒数。
    return hour * 3600 + minute * 60 + second


@dataclass
class Recording:
    """一条 EDF 记录的时间范围和其中的发作时间段。"""
    name: str                              # EDF 文件名，如 "chb01_03.edf"。
    start: float                           # 记录起始绝对时间（秒，跨午夜后累加天数）。
    end: float                             # 记录结束绝对时间（秒）。
    seizures: list = field(default_factory=list)  # [[start_sec, end_sec], ...] 发作区间列表。


def parse_summary(path):
    """Parse EDF absolute times and seizure offsets, including midnight rolls."""
    # 所有 EDF 记录列表。
    records = []
    # 当前正在解析的记录对象。
    current = None
    # 当前 EDF 所在的"天数"（跨午夜后 +1）。
    day = 0
    # 上一个 EDF 的起始绝对时间，用于检测跨午夜。
    previous_start = -1.0
    # 逐行读取摘要文件。
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        # 遇到新的 "File Name:" 行，保存旧记录并创建新记录。
        if line.startswith("File Name:"):
            if current is not None:
                records.append(current)
            current = Recording(line.split(":", 1)[1].strip(), 0.0, 0.0)
        # 解析 "File Start Time:" 行，计算起始绝对时间。
        elif current is not None and line.startswith("File Start Time:"):
            clock = _clock_seconds(line.split(":", 1)[1])
            start = day * 86400 + clock
            # 如果当前起点比上一条还早，说明跨了午夜，day+1 再试。
            while start < previous_start:
                day += 1
                start = day * 86400 + clock
            current.start = float(start)
            previous_start = current.start
        # 解析 "File End Time:" 行，计算结束绝对时间。
        elif current is not None and line.startswith("File End Time:"):
            clock = _clock_seconds(line.split(":", 1)[1])
            end = day * 86400 + clock
            # 如果结束时间比开始还早，加一天。
            while end < current.start:
                end += 86400
            current.end = float(end)
        # 解析发作起始时间行。
        elif current is not None and re.match(r"^Seizure(?: \d+)? Start Time:", line):
            offset = float(re.search(r"([\d.]+)\s+seconds", line).group(1))
            # 发作起始绝对时间 = EDF 起始 + 偏移秒数。
            current.seizures.append([current.start + offset, None])
        # 解析发作结束时间行。
        elif current is not None and re.match(r"^Seizure(?: \d+)? End Time:", line):
            offset = float(re.search(r"([\d.]+)\s+seconds", line).group(1))
            # 必须有对应的未闭合发作。
            if not current.seizures or current.seizures[-1][1] is not None:
                raise ValueError(f"unpaired seizure end in {path}")
            current.seizures[-1][1] = current.start + offset
    # 保存最后一条记录。
    if current is not None:
        records.append(current)
    # 全局校验：每条 EDF 的 start < end，所有发作区间完整且 start < end。
    if any(r.end <= r.start or any(e is None or e <= s for s, e in r.seizures)
           for r in records):
        raise ValueError(f"incomplete or invalid summary: {path}")
    return records


class SpikeHistoryDataset(Dataset):
    """Lazy histories from valid NPZ files; labels use only observable time."""

    def __init__(self, patients, data_root, summary_root, history_windows=61,
                 horizon_minutes=30, postictal_minutes=30, max_gap_seconds=90,
                 channels=COMMON_CHANNELS):
        # 参数校验。
        if history_windows < 1 or horizon_minutes <= 0 or max_gap_seconds < 0:
            raise ValueError("invalid history, horizon or gap")
        self.patients = list(patients)                  # 患者 ID 列表。
        self.history_windows = int(history_windows)     # 历史窗口数。
        self.horizon_seconds = horizon_minutes * 60.0   # 预测展望窗口（秒）。
        self.postictal_seconds = postictal_minutes * 60.0  # 发作后冷静期（秒）。
        self.max_gap_seconds = max_gap_seconds          # 允许的最大窗口间隙（秒）。
        self.channels = tuple(channels)                 # 使用的导联列表。
        self.samples = []                               # (segment_id, first, last, label, patient, end_time, next_seizure) 样本列表。
        self.segments = []                              # (spikes_array, starts_array, ends_array) 连续段列表。
        self.seizures = {}                              # {patient: [(start, end), ...]} 发作字典。
        self.loaded_files = []                          # 加载过的 spike 文件路径列表。
        self.n_bins = None                              # TTFS 时间 bin 数，从第一个有效文件读取。
        self.n_inputs = len(self.channels) * 5 * 3      # 总输入通道数 = 导联×频段×(状态+上升+下降)。

        # 逐患者加载 spike 文件。
        for patient in self.patients:
            # 定位发作摘要文件。
            summary = Path(summary_root) / patient / f"{patient}-summary.txt"
            if not summary.is_file():
                warnings.warn(f"missing summary: {summary}")
                continue
            # 解析摘要，提取绝对时间下的发作列表。
            records = parse_summary(summary)
            # 汇总该患者的所有发作时间（排序）。
            self.seizures[patient] = sorted(
                (start, end) for record in records for start, end in record.seizures
            )
            # 收集该患者的所有有效 EEG 窗口。
            windows = []
            for record in records:
                # 对应的 spike NPZ 路径。
                path = Path(data_root) / "spike" / patient / record.name.replace(".edf", "_spike.npz")
                # 跳过缺失或空文件。
                if not path.is_file() or path.stat().st_size == 0:
                    continue
                # 加载 spike 文件。
                with np.load(path, allow_pickle=False) as saved:
                    # 编码版本必须匹配。
                    if ("encoding_version" not in saved
                            or int(saved["encoding_version"]) != ENCODING_VERSION):
                        warnings.warn(f"skipping {path}: obsolete spike encoding")
                        continue
                    # 标准化通道名（去掉 "-数字" 后缀，转为大写）。
                    names = [re.sub(r"-\d+$", "", name.strip().upper())
                             for name in saved["channel_names"].tolist()]
                    # 必须包含所有常用导联。
                    if not all(name in names for name in self.channels):
                        warnings.warn(f"skipping {path}: missing common channels")
                        continue
                    # 记录时间 bin 数（首次加载时初始化）。
                    n_bins = int(saved["n_bins"])
                    if self.n_bins is None:
                        self.n_bins = n_bins
                    elif n_bins != self.n_bins:
                        warnings.warn(f"skipping {path}: incompatible time bins")
                        continue
                    # 三维脉冲数组 (windows, bins, all_channels)。
                    spikes = saved["spikes"]
                    # 形状校验。
                    if spikes.ndim != 3 or spikes.shape[2] != len(names) * 15:
                        raise ValueError(f"invalid spike shape in {path}")
                    # 只保留常用导联的脉冲通道：先计算每组的索引，再拼接三组。
                    selected = np.array([names.index(name) * 5 + band
                                         for name in self.channels for band in range(5)])
                    per_branch = len(names) * 5
                    indices = np.concatenate([selected + per_branch * branch
                                              for branch in range(3)])
                    spikes = spikes[:, :, indices]
                    # 窗口的绝对起止时间（EDF 起始 + 相对偏移）。
                    starts = record.start + saved["window_start_seconds"]
                    ends = record.start + saved["window_end_seconds"]
                    # 读取滤波缓冲时间。
                    before = (saved["context_before_seconds"] if "context_before_seconds" in saved
                              else np.minimum(5.0, starts - record.start))
                    after = (saved["context_after_seconds"] if "context_after_seconds" in saved
                             else np.minimum(5.0, record.end - ends))
                    # 长度一致性校验。
                    if len(spikes) != len(starts) or len(spikes) != len(ends):
                        raise ValueError(f"timestamp mismatch in {path}")
                    self.loaded_files.append(str(path))
                    # 将每个窗口加入列表。
                    for i in range(len(spikes)):
                        windows.append((float(starts[i]), float(ends[i]), spikes[i],
                                        float(before[i]), float(after[i])))

            # 按起始时间排序所有窗口。
            windows.sort(key=lambda row: row[0])
            if not windows:
                continue
            # 把窗口按时间间隙切分为连续段（gap > max_gap 时切段）。
            chunk = []
            for window in windows:
                if chunk and window[0] - chunk[-1][1] > max_gap_seconds:
                    self._add_segment(patient, chunk)
                    chunk = []
                # 跳过与上一个窗口起点重复的异常。
                if chunk and window[0] <= chunk[-1][0]:
                    continue
                chunk.append(window)
            # 处理最后一段。
            if chunk:
                self._add_segment(patient, chunk)

    def _add_segment(self, patient, rows):
        """把一段连续窗口注册为 segment 并从中生成带标签的样本。"""
        # 提取起始、结束、脉冲、缓冲等数组。
        starts = np.array([row[0] for row in rows])
        ends = np.array([row[1] for row in rows])
        spikes = np.stack([row[2] for row in rows])
        before = np.array([row[3] for row in rows])
        after = np.array([row[4] for row in rows])
        # 分配段 ID。
        segment_id = len(self.segments)
        self.segments.append((spikes, starts, ends))
        # 该患者的发作事件列表。
        events = self.seizures[patient]
        # 该段最后一个窗口的实际可观测时间。
        observable_end = ends[-1] + after[-1]
        # 遍历所有可以作为历史末端的窗口（至少 history_windows 个历史）。
        for index in range(self.history_windows - 1, len(rows)):
            # 历史窗口范围：[first, index]（含两端）。
            first = index - self.history_windows + 1
            # 历史段的最早期望起点。
            history_start = starts[first] - before[first]
            # 历史段的最终结束时间。
            end = ends[index] + after[index]
            # 跳过与任何发作有冲突的窗口（Postictal 冷静期内或发作中）。
            if any(history_start < seizure_end + self.postictal_seconds
                   and end >= seizure_start for seizure_start, seizure_end in events):
                continue
            # 找出未来 horizon_seconds 内的发作起始时间。
            future = [seizure_start for seizure_start, _ in events
                      if end < seizure_start <= end + self.horizon_seconds]
            next_seizure = min(future) if future else None
            if next_seizure is not None:
                # 正样本：历史窗口末端之后 30 分钟内有发作。
                # 但必须是可观测到的（发作时间 <= observable_end）。
                if next_seizure > observable_end:
                    continue
                label = 1
            elif end + self.horizon_seconds <= observable_end:
                # 负样本：未来 30 分钟内无发作，且我们确实能观测到那么远。
                label = 0
            else:
                # 不确定：未来超出可观测范围，跳过。
                continue
            # 注册样本：segment 内切片 [first, index+1)，带上标签和元数据。
            self.samples.append((segment_id, first, index + 1, label,
                                 patient, float(end), next_seizure))

    def __len__(self):
        """返回样本总数。"""
        return len(self.samples)

    def __getitem__(self, index):
        """获取一个训练样本。

        返回：
            state: float32 (n_bins, state_channels)，当前窗口的 TTFS 状态脉冲。
            delta: float32 (history_windows-1, delta_channels)，历史窗口间的 Delta 事件（已沿时间折叠）。
            label: float32，0 或 1。
        """
        segment_id, first, last, label, _, _, _ = self.samples[index]
        # 取出连续 history_windows 个窗口的脉冲 (history_windows, n_bins, total_channels)。
        history = self.segments[segment_id][0][first:last]
        # 状态通道数 = 总通道数 / 3。
        split = history.shape[-1] // 3
        # 当前窗口（最后一个）的状态编码。
        state = history[-1, :, :split]
        # Delta 通道：前面所有窗口的变化事件。
        # 形状 (history_windows-1, n_bins, 2*state_channels)。
        delta = history[:-1, :, split:]
        # 沿时间 bin 折叠：任一 bin 有脉冲即认为该窗口该通道"事件发生"。
        delta = delta.any(axis=1)
        return state.astype(np.float32), delta.astype(np.float32), float(label)

    def metadata(self):
        """返回所有样本的元数据列表，用于事件级评估。"""
        return [(patient, end, seizure, label)
                for _, _, _, label, patient, end, seizure in self.samples]