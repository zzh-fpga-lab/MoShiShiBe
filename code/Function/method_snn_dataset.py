"""作用：按原仓库 CHB-MIT CSV 构造发作前与发作间期的 METHOD STFT 窗口。

输入：内存中的患者编号，原始 EDF、seizure_summary/segmentation/special_interictal/sampling CSV，以及已保存的 METHOD 特征。
输出：内存中的分组与 PyTorch Dataset；阳性首次读取时缓存到 data/method_snn_cache/{patient}/。
"""

import csv  # 结构化解析原项目的四个 CSV。
import sys  # 非交互式日志不输出动态进度控制字符。
from dataclasses import dataclass  # 保存可审计的样本来源。
from functools import lru_cache  # 限制解压后时频张量占用。
from pathlib import Path  # 构造数据文件路径。

import mne  # 精确读取原始 EDF 的发作前区间。
import numpy as np  # 组织窗口与时频张量。
from tqdm.auto import tqdm  # 显示首次生成发作与裁剪缓存的窗口进度。
from torch.utils.data import Dataset  # 按需供给训练样本。

from Function.method_stft_features import METHOD_VERSION, _channel_plan, method_spectrogram  # 复用固定 STFT。
from Function.method_frame_delta import encode_frame_delta  # 窗口内相邻 STFT 帧的变化事件。
from Function.npz_io import save_npz  # 原子写入阳性缓存。

SAMPLE_RATE = 256  # 原源码固定按 256 Hz 处理 CHB-MIT。
WINDOW_SAMPLES = 28 * SAMPLE_RATE  # 一窗 28 秒。
SEGMENT_SAMPLES = 30 * 60 * SAMPLE_RATE  # 发作前 35 至 5 分钟。


@dataclass(frozen=True)  # 一个发作的 EDF 来源与缓存设置。
class EventSpec:  # 阳性缓存由此元数据重新生成。
    patient: str  # 患者名称。
    filename: str  # 发作 EDF 名称。
    onset: int  # EDF 内发作起点秒数。
    raw_root: Path  # 原始数据根目录。
    cache_path: Path  # 精确阳性窗口缓存。
    channels: tuple  # 模型统一使用的导联顺序。


@dataclass(frozen=True)  # 特殊阴性 EDF 需要从裁剪起点重新分窗。
class NegativeSpec:  # 保存特殊阴性裁剪的来源。
    patient: str  # 患者名称。
    filename: str  # 阴性 EDF 名称。
    start: int  # EDF 内裁剪起点秒数。
    stop: int  # EDF 内裁剪终点秒数，-1 表示文件末尾。
    raw_root: Path  # 原始 EDF 根目录。
    cache_path: Path  # 重对齐 STFT 缓存。
    channels: tuple  # 统一导联顺序。


@dataclass(frozen=True)  # 不在内存中保存全部患者的时频图。
class WindowRef:  # 指向某个 NPZ 的一行。
    path: Path  # METHOD 特征或阳性缓存文件。
    index: int  # 文件内行号。
    start: float  # EDF 内或阳性片段内的起始秒数。
    end: float  # 对应的结束秒数。
    event: EventSpec | NegativeSpec | None = None  # 特殊阴性也可从 EDF 延迟生成。


@dataclass  # 保留原始发作或 EDF 分组边界。
class SampleGroup:  # 后续按组做训练和测试划分。
    name: str  # 可追溯名称。
    label: int  # 1 为发作前，0 为发作间期。
    windows: list  # WindowRef 列表。
    onset: int | None = None  # 发作 EDF 内的起点。
    regular_count: int = 0  # 阳性非重叠窗数量；测试只读这些窗口。


def _rows(path):  # 读取无表头 CSV。
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:  # 兼容 UTF-8 BOM。
        return list(csv.reader(handle))  # 标注 CSV 较小。


def _dict_rows(path):  # 读取有表头 CSV。
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:  # 自动关闭文件。
        return list(csv.DictReader(handle))  # 列名来自原仓库。


def _previous_filename(filename):  # 原项目的前一编号文件规则。
    if filename == "chb02_16+.edf":  # 原源码专门处理该加号文件。
        return "chb02_16.edf"  # 前驱不应被解析为 chb02_15。
    prefix, _, number = Path(filename).stem.rpartition("_")  # 提取数字后缀。
    return f"{prefix}_{int(number) - 1:02d}.edf" if number.isdigit() and int(number) > 0 else None  # 无法推断时跳过。


def event_window_starts(overlap):  # 原源码的两种阳性窗口。
    step = int(SAMPLE_RATE * overlap * 28)  # 原源码先把扩增步长取整。
    if step < 1:  # 零步长会无限循环。
        raise ValueError("ictal_ovl must produce at least one sample")  # 明确坏参数。
    regular = list(range(0, SEGMENT_SAMPLES - WINDOW_SAMPLES + 1, WINDOW_SAMPLES))  # 64 个完整窗。
    augmented = []  # 重叠窗在训练时视为阳性，测试时剔除。
    index = 1  # 原实现从第二个起点开始。
    while WINDOW_SAMPLES + (index + 1) * step <= SEGMENT_SAMPLES:  # 保留原代码提前一个步长的停止条件。
        augmented.append(index * step)  # 标签 2 对应的起点。
        index += 1  # 下一个重叠窗。
    return regular, augmented  # 顺序与原项目一致。


def _channels(raw, patient, names, start, stop):  # 读取已选的双极导联。
    available, sources, _, _ = _channel_plan(raw, patient)  # 与整文件特征使用相同导联构造规则。
    lookup = dict(zip(available, sources))  # 允许 EDF 只具备共有导联。
    if any(name not in lookup for name in names):  # 防止缺失导联静默错位。
        raise ValueError(f"missing channels in {patient}: {set(names) - set(lookup)}")  # 报告缺口。
    data = raw.get_data(start=start, stop=stop)  # MNE 输出单位为伏特。
    return np.stack([data[lookup[name]] if isinstance(lookup[name], int) else  # 直接使用双极通道。
                     data[lookup[name][0]] - data[lookup[name][1]] for name in names]) * 1e6  # 转为微伏。


def _segment(spec):  # 精确读取 [onset-35min,onset-5min)。
    path = spec.raw_root / spec.patient / spec.filename  # 发作所在 EDF。
    left = (spec.onset - 2100) * SAMPLE_RATE  # 发作前 35 分钟的样本索引。
    right = (spec.onset - 300) * SAMPLE_RATE  # 发作前 5 分钟的样本索引。
    with mne.io.read_raw_edf(path, preload=False, verbose="ERROR") as raw:  # 仅读需要的片段。
        if raw.info["sfreq"] != SAMPLE_RATE or right > raw.n_times:  # 无法构造完整片段。
            raise ValueError(f"incomplete positive segment: {path}")  # 不补零。
        if left >= 0:  # 整段位于当前 EDF。
            signal = _channels(raw, spec.patient, spec.channels, left, right)  # 精确截取。
        else:  # 从前一编号 EDF 取缺失的开头。
            previous = _previous_filename(spec.filename)  # 兼容 chb02_16+。
            previous_path = spec.raw_root / spec.patient / previous if previous else None  # 前驱路径。
            if previous_path is None or not previous_path.is_file():  # 前驱不可用。
                raise ValueError(f"missing previous EDF: {spec.filename}")  # 跳过不完整事件。
            with mne.io.read_raw_edf(previous_path, preload=False, verbose="ERROR") as prior:  # 只读上一 EDF 末尾。
                if prior.info["sfreq"] != SAMPLE_RATE or prior.n_times < -left:  # 前驱不足。
                    raise ValueError(f"previous EDF too short: {previous_path}")  # 不构造假样本。
                first = _channels(prior, spec.patient, spec.channels, prior.n_times + left, prior.n_times)  # 拼接前半段。
            second = _channels(raw, spec.patient, spec.channels, 0, right) if right > 0 else first[:, :0]  # 起病过早时当前 EDF 不提供样本。
            signal = np.concatenate((first, second), axis=1) if right > 0 else first[:, :SEGMENT_SAMPLES]  # 完全落在上一 EDF 时直接取其尾段。
    if signal.shape != (len(spec.channels), SEGMENT_SAMPLES):  # 原源码只保留足 30 分钟的事件。
        raise ValueError(f"wrong positive segment shape: {signal.shape}")  # 显式失败。
    return signal  # 内存中的微伏信号。


def _ensure_cache(spec, overlap):  # 阳性组首次被 DataLoader 访问时计算。
    regular, augmented = event_window_starts(overlap)  # 固定正类窗口顺序。
    if spec.cache_path.is_file():  # 缓存可重用时免读 EDF。
        with np.load(spec.cache_path, allow_pickle=False) as saved:  # 验证关键参数。
            if (int(saved["feature_version"]) == METHOD_VERSION and  # 相同 STFT 实现。
                    float(saved["ictal_ovl"]) == overlap and  # 相同重叠步长。
                    saved["method_channel_names"].tolist() == list(spec.channels) and  # 相同导联。
                    len(saved["window_start_samples"]) == len(regular) + len(augmented) and  # 检查窗数。
                    "method_spectrogram" in saved):  # 旧缓存仍可直接生成帧差分。
                return  # 缓存已经有效。
    print(f"[cache] {spec.patient}/{spec.filename} onset={spec.onset}: reading 30-minute EDF segment", flush=True)  # 首次构建可能耗时。
    signal = _segment(spec)  # 只读一次精确 30 分钟片段。
    starts = (*regular, *augmented)  # 先非重叠再扩增。
    spectra = []  # 保存当前发作的全部 STFT 窗口。
    for index, start in enumerate(tqdm(starts, desc=f"Cache {spec.patient}/{spec.filename}",  # 首次生成时展示实时进度条。
                                       unit="window", position=3, leave=False,  # 与训练批次进度条分层。
                                       disable=not sys.stderr.isatty()), 1):  # 非终端仅用下面的定期文字日志。
        spectra.append(method_spectrogram(signal[:, start:start + WINDOW_SAMPLES])[0])  # 与整文件特征相同算法。
        if index % 100 == 0 or index == len(starts):  # 定期报告昂贵的首次生成过程。
            print(f"[cache] {spec.patient}/{spec.filename} onset={spec.onset}: {index}/{len(starts)} windows", flush=True)  # 告知进度。
    print(f"[cache] {spec.cache_path}: compressing {len(starts)} windows", flush=True)  # 压缩写盘期间也可能等待。
    save_npz(spec.cache_path, {"method_spectrogram": np.stack(spectra),  # 保存全部阳性窗口。
                               "method_channel_names": np.asarray(spec.channels),  # 固定导联顺序。
                               "feature_version": np.asarray(METHOD_VERSION),  # 用于缓存失效判断。
                               "ictal_ovl": np.asarray(overlap),  # 来自 sampling_CHBMIT.csv。
                               "window_start_samples": np.asarray(starts),  # 可验证精确对齐。
                               "labels": np.asarray([1] * len(regular) + [2] * len(augmented))})  # 原训练标签语义。
    print(f"[cache] ready: {spec.cache_path}", flush=True)  # 缓存提交完成。


def _ensure_negative_cache(spec):  # 对特殊阴性 EDF 按裁剪起点重新对齐分窗。
    if spec.cache_path.is_file():  # 已有相同版本的特殊裁剪缓存。
        with np.load(spec.cache_path, allow_pickle=False) as saved:  # 仅读轻量元数据。
            if (int(saved["feature_version"]) == METHOD_VERSION and  # 同一 STFT 算法。
                    int(saved["crop_start"]) == spec.start and int(saved["crop_stop"]) == spec.stop and  # 相同裁剪。
                    saved["method_channel_names"].tolist() == list(spec.channels) and  # 相同导联。
                    "method_spectrogram" in saved):  # 旧缓存仍可直接生成帧差分。
                return  # 不重新读取 EDF。
    print(f"[cache] {spec.patient}/{spec.filename}: rebuilding cropped interictal windows", flush=True)  # 裁剪重对齐的开始。
    path = spec.raw_root / spec.patient / spec.filename  # 原始 EDF。
    with mne.io.read_raw_edf(path, preload=False, verbose="ERROR") as raw:  # 仅读需要窗口。
        if raw.info["sfreq"] != SAMPLE_RATE:  # 原项目固定 256 Hz。
            raise ValueError(f"invalid sample rate: {path}")  # 不使用错误采样率。
        stop = raw.n_times if spec.stop < 0 else min(raw.n_times, spec.stop * SAMPLE_RATE)  # 秒转样本点。
        first = spec.start * SAMPLE_RATE  # 每个特殊段从裁剪起点开始分窗。
        starts = range(first, stop - WINDOW_SAMPLES + 1, WINDOW_SAMPLES)  # 与原源码一致的非重叠窗口。
        spectra = [method_spectrogram(_channels(raw, spec.patient, spec.channels, start, start + WINDOW_SAMPLES))[0]  # 单窗 STFT。
                   for start in tqdm(starts, desc=f"Cache {spec.patient}/{spec.filename}",  # 特殊阴性按裁剪起点生成。
                                     unit="window", position=3, leave=False,  # 仅保留完整窗。
                                     disable=not sys.stderr.isatty())]  # 非终端不写进度控制字符。
    save_npz(spec.cache_path, {"method_spectrogram": np.stack(spectra),  # (窗口,C,55,114)。
                               "method_channel_names": np.asarray(spec.channels),  # 固定通道顺序。
                               "feature_version": np.asarray(METHOD_VERSION),  # 校验算法版本。
                               "crop_start": np.asarray(spec.start),  # 缓存裁剪配置。
                               "crop_stop": np.asarray(spec.stop)})  # -1 保留为原标注语义。
    print(f"[cache] ready: {spec.cache_path} ({len(spectra)} windows)", flush=True)  # 特殊阴性缓存提交完成。


def discover_groups(patient, feature_root, raw_root, source_root, cache_root):  # 根据真实原仓库 CSV 构造分组。
    """Return positive groups, negative groups, common channels and ictal overlap."""
    source = Path(source_root)  # 原始 CNN 项目的根目录。
    raw_root = Path(raw_root)  # 本地 CHB-MIT EDF 根目录。
    feature_root = Path(feature_root)  # 已生成的 METHOD 特征根目录。
    seizures = [row for row in _dict_rows(source / "copy-to-CHBMIT-folder/seizure_summary.csv")  # 原项目发作列表。
                if row["File_name"].startswith(patient + "_")]  # 只取指定患者。
    negatives = [row[0] for row in _rows(source / "copy-to-CHBMIT-folder/segmentation.csv")  # 原项目阴性列表。
                 if len(row) > 1 and row[1] == "0" and row[0].startswith(patient + "_")]  # 第二列必须为 0。
    crop = {row[0]: (int(row[1]), int(row[2])) for row in  # 特殊阴性片段的 EDF 内秒数。
            _rows(source / "copy-to-CHBMIT-folder/special_interictal.csv")}  # -1 为文件末尾。
    sampling = [row for row in _dict_rows(source / "sampling_CHBMIT.csv")  # 患者专属重叠比例。
                if int(row["Subject"]) == int(patient[3:])]  # CSV 患者用整数。
    if len(sampling) != 1:  # 禁止默默使用错误步长。
        raise ValueError(f"missing sampling row: {patient}")  # 明确错误来源。
    overlap = float(sampling[0]["ictal_ovl"])  # 原代码实际使用的唯一采样列。
    layouts = []  # 统一训练导联顺序。
    for name in sorted({row["File_name"] for row in seizures} | set(negatives)):  # 搜索参与训练的 EDF。
        path = feature_root / patient / f"{Path(name).stem}_features.npz"  # 对应 METHOD 特征。
        if not path.is_file() or not (raw_root / patient / name).is_file():  # 缺失文件不参与。
            continue  # 留待最后报告组数。
        if (raw_root / patient / name).stat().st_size == 0:  # 忽略零字节 EDF。
            continue  # 无有效脑电。
        with np.load(path, allow_pickle=False) as saved:  # 只取版本与通道字段。
            if str(saved["method_name"]) != "method_chbmit_stft" or int(saved["feature_version"]) != METHOD_VERSION:  # 排除旧特征。
                raise ValueError(f"not METHOD STFT: {path}")  # 不允许混合方法。
            layouts.append(tuple(saved["method_channel_names"].tolist()))  # 记录实际导联。
    if not layouts:  # 至少需要一个有效 EDF。
        raise ValueError(f"no METHOD features: {patient}")  # 报告患者。
    channels = tuple(name for name in layouts[0] if all(name in layout for layout in layouts))  # 按首文件次序取交集。
    if not channels:  # 空交集不能训练。
        raise ValueError(f"no common channels: {patient}")  # 阻止维度错位。
    positive_groups = []  # 每次发作是一组。
    previous_stop = {}  # 只比较同一 EDF 中先前发作。
    for row in seizures:  # 按原 CSV 顺序处理。
        name, onset, stop = row["File_name"], int(row["Seizure_start"]), int(row["Seizure_stop"])  # EDF 内秒数。
        path = raw_root / patient / name  # 查找原始信号。
        if not path.is_file() or path.stat().st_size == 0:  # 缺失或空文件。
            continue  # 不生成阳性。
        if onset - 2100 <= previous_stop.get(name, -10**9):  # 原项目跳过同文件前发作冲突。
            previous_stop[name] = stop  # 保留后续比较语义。
            continue  # 不重用发作后脑电。
        previous_stop[name] = stop  # 更新前一次发作终点。
        with mne.io.read_raw_edf(path, preload=False, verbose="ERROR") as raw:  # 仅读 EDF 头。
            if raw.info["sfreq"] != SAMPLE_RATE or (onset - 300) * SAMPLE_RATE > raw.n_times:  # 当前部分不完整。
                continue  # 不能取足 30 分钟。
        needed = (2100 - onset) * SAMPLE_RATE  # 前一 EDF 需要的样本数。
        if needed > 0:  # 此事件跨文件。
            previous = _previous_filename(name)  # 原仓库编号规则。
            prior_path = raw_root / patient / previous if previous else None  # 上一 EDF。
            if prior_path is None or not prior_path.is_file() or prior_path.stat().st_size == 0:  # 无前驱。
                continue  # 不能补齐。
            with mne.io.read_raw_edf(prior_path, preload=False, verbose="ERROR") as prior:  # 仅读 EDF 头。
                if prior.info["sfreq"] != SAMPLE_RATE or prior.n_times < needed:  # 前驱不足。
                    continue  # 原代码也不保留不足 30 分钟的阳性。
        cache = Path(cache_root) / patient / f"{Path(name).stem}_onset{onset}_method_snn.npz"  # 发作专属缓存。
        event = EventSpec(patient, name, onset, raw_root, cache, channels)  # 延迟读取 EDF。
        regular, augmented = event_window_starts(overlap)  # 与原训练集一致。
        refs = [WindowRef(cache, index, start / SAMPLE_RATE, (start + WINDOW_SAMPLES) / SAMPLE_RATE, event)  # 一窗一引用。
                for index, start in enumerate((*regular, *augmented))]  # 标签 2 排在后面。
        positive_groups.append(SampleGroup(f"{Path(name).stem}_onset{onset}", 1, refs, onset, len(regular)))  # 保留组界。
    negative_groups = []  # 每个原项目指定的阴性 EDF 独立一组。
    for name in negatives:  # 仅第二列为 0 的 EDF。
        path = feature_root / patient / f"{Path(name).stem}_features.npz"  # 复用非重叠 STFT。
        if not path.is_file():  # 未预处理则跳过。
            continue  # 不从错误文件取样。
        lower, upper = crop.get(name, (0, -1))  # 特殊裁剪区间。
        if name in crop:  # 原源码先裁剪原始信号，再从零分 28 秒窗。
            raw_path = raw_root / patient / name  # 特殊阴性原始 EDF。
            if not raw_path.is_file() or raw_path.stat().st_size == 0:  # 无有效原始信号。
                continue  # 不伪造数据。
            with mne.io.read_raw_edf(raw_path, preload=False, verbose="ERROR") as raw:  # 只读头计算窗数。
                end_sample = raw.n_times if upper < 0 else min(raw.n_times, upper * SAMPLE_RATE)  # 裁剪终点。
            starts = range(lower * SAMPLE_RATE, end_sample - WINDOW_SAMPLES + 1, WINDOW_SAMPLES)  # 以裁剪起点对齐。
            cache = Path(cache_root) / patient / f"{Path(name).stem}_interictal_{lower}_{upper}_method_snn.npz"  # 独立缓存。
            spec = NegativeSpec(patient, name, lower, upper, raw_root, cache, channels)  # 懒读取元数据。
            refs = [WindowRef(cache, index, start / SAMPLE_RATE, (start + WINDOW_SAMPLES) / SAMPLE_RATE, spec)  # EDF 内时间。
                    for index, start in enumerate(starts)]  # 缓存行号从零开始。
        else:  # 完整阴性 EDF 已有完全同起点的 METHOD 特征。
            with np.load(path, allow_pickle=False) as saved:  # 仅读时间轴。
                starts, ends = saved["window_start_seconds"], saved["window_end_seconds"]  # EDF 内秒数。
            refs = [WindowRef(path, index, float(start), float(end))  # 保留 NPZ 原行号。
                    for index, (start, end) in enumerate(zip(starts, ends))]  # 不改变整文件窗口。
        if refs:  # 空文件不建组。
            negative_groups.append(SampleGroup(Path(name).stem, 0, refs))  # 阴性 EDF 分组。
    return positive_groups, negative_groups, channels, overlap  # 训练入口使用此契约。


class MethodWindowDataset(Dataset):  # 按引用懒加载时频图。
    """Return a float32 (C,55,114) tensor and a binary label for each sample."""

    def __init__(self, refs, labels, channels, overlap):  # 内存输入：引用、标签、导联、扩增参数。
        if len(refs) != len(labels):  # 每窗必须有标签。
            raise ValueError("refs and labels have different lengths")  # 阻止错标。
        self.refs = list(refs)  # 保持测试输出顺序。
        self.labels = np.asarray(labels, dtype=np.int64)  # 训练阶段标签 2 已映射为 1。
        self.channels = tuple(channels)  # 固定通道排列。
        self.overlap = overlap  # 用于阳性缓存验证。
        self._cache = lru_cache(maxsize=self.cache_size)(self._load)  # 按数据集类型限制解压后的常驻来源数。

    cache_size = 4  # 原始 STFT 占用较大，只保留少量文件。

    def _load(self, path, event):  # 首次访问阳性时生成精确特征。
        if isinstance(event, EventSpec):  # 阳性来源是原始 EDF。
            _ensure_cache(event, self.overlap)  # 写入可复用缓存。
        elif isinstance(event, NegativeSpec):  # 特殊阴性按原始裁剪起点对齐。
            _ensure_negative_cache(event)  # 写入独立缓存。
        with np.load(path, allow_pickle=False) as saved:  # 读取指定 NPZ。
            names = saved["method_channel_names"].tolist()  # 实际特征导联。
            indices = [names.index(name) for name in self.channels]  # 对齐模型轴。
            tensor = saved["method_spectrogram"]  # 阳性缓存为 4 维，旧整文件特征为 5 维。
            tensor = tensor[:, 0] if tensor.ndim == 5 else tensor  # 去掉单个输入通道轴。
            if indices == list(range(len(names))):  # 通道已按目标顺序排列时避免复制整份大文件。
                return tensor.astype(np.float32, copy=False)  # 直接复用刚解压的数组。
            return tensor[:, indices].astype(np.float32, copy=False)  # 仅在需要重排时复制通道。

    def __len__(self):  # DataLoader 查询样本数。
        return len(self.refs)  # 一条引用就是一窗。

    def __getitem__(self, index):  # 按分组划分后的顺序读取。
        ref = self.refs[index]  # 找到来源文件和行号。
        return self._cache(ref.path, ref.event)[ref.index], int(self.labels[index])  # STFT 与二分类标签。


class MethodFrameDeltaDataset(MethodWindowDataset):  # 沿用 METHOD/CNN 的样本、标签和缓存。
    """内存输出：(54, 2×导联×114) 相邻 STFT 帧事件和二分类标签。"""

    cache_size = 16  # 打包后的二值事件约为同源 STFT 的 1/16，可保留更多 EDF。

    def __init__(self, refs, labels, channels, overlap, threshold=0.05):  # 内存输入：窗口引用和帧差分阈值。
        super().__init__(refs, labels, channels, overlap)  # 复用原 STFT 缓存与导联顺序。
        self.threshold = threshold  # 对 METHOD 对数振幅逐帧比较。
        self.event_shape = (54, 2 * len(channels) * 114)  # 单窗事件的固定时间和特征维度。

    def _load(self, path, event):  # 每份 NPZ 只解压一次，常驻内存仅保留打包事件。
        images = super()._load(path, event)  # 读取源文件并对齐导联。
        bit_count = self.event_shape[0] * self.event_shape[1]  # 单窗需要恢复的有效位数。
        packed = np.empty((len(images), (bit_count + 7) // 8), dtype=np.uint8)  # 每个事件只占一位。
        for index, image in enumerate(images):  # 顺序编码整份来源，避免训练时反复解压 NPZ。
            events = encode_frame_delta(image, self.threshold)  # 使用原有的帧差分规则。
            if events.shape != self.event_shape:  # 拒绝与模型输入不符的特征文件。
                raise ValueError(f"unexpected frame Delta shape in {path}: {events.shape}")  # 给出错误来源。
            packed[index] = np.packbits(events.reshape(-1))  # 按位打包，便于跨批次缓存。
        return packed  # 原始浮点 STFT 在函数返回时释放。

    def __getitem__(self, index):  # 对单个 28 秒样本即时编码，无跨窗口历史。
        ref = self.refs[index]  # 找到已对齐的来源与窗口行号。
        packed = self._cache(ref.path, ref.event)[ref.index]  # 只取该窗口的打包事件。
        events = np.unpackbits(packed, count=self.event_shape[0] * self.event_shape[1])  # 还原有效位。
        return events.reshape(self.event_shape).astype(np.bool_), int(self.labels[index])  # 保持原输出契约。
