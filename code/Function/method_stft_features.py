"""作用：按 METHOD.md 的 CHB-MIT 频点规则生成 28 秒窗 STFT，并派生旧链所需的五频段数据。

输入：内存中的 MNE Raw 或同接口对象，采样率 256 Hz，通道信号以伏特为单位。
输出：内存中的逐窗时频张量、功率投影及元数据；本模块不读写磁盘。
"""

import re  # 标准化 EDF 中重复导联的数字后缀。

import numpy as np  # 组织时频张量、统计量及窗口时间。
from scipy import signal  # 固定 Hann 窗、50% 重叠的非居中 STFT。

from Function.band_power_features import BANDS, DELTA_LAGS, FEATURE_NAMES, RATIO_NAMES, SLOPE_MINUTES, historical_trends, log_normalize  # 兼容画图和编码。
from Function.seizure_dataset import COMMON_CHANNELS  # 缺失 METHOD 导联时使用项目公共导联。


METHOD_CHANNELS = (  # METHOD.md 中 CHB-MIT 默认使用的 22 条双极导联。
    "FP1-F7", "F7-T7", "T7-P7", "P7-O1", "FP1-F3", "F3-C3",  # 左侧链。
    "C3-P3", "P3-O1", "FP2-F4", "F4-C4", "C4-P4", "P4-O2",  # 中央和右侧链。
    "FP2-F8", "F8-T8", "T8-P8", "P8-O2", "FZ-CZ", "CZ-PZ",  # 右侧和中线。
    "P7-T7", "T7-FT9", "FT9-FT10", "FT10-T8",  # 额外颞部导联。
)  # 保留 METHOD.md 的顺序。
METHOD_VERSION = 6  # 区分旧版 Welch 与没有独立编码导联的早期 STFT 缓存。
FRAME_SAMPLES = 256  # METHOD.md 固定的 STFT 帧长。
HOP_SAMPLES = 128  # 原 stft 包未固定 hop；这里选择 50% 重叠并记录。
WINDOW_SECONDS = 28.0  # METHOD.md 对 CHB-MIT 的窗口长度。
FREQUENCY_INDICES = np.r_[1:57, 64:117, 124:129]  # 保留 114 个非直流频点。


def _channel_plan(raw, patient):  # 按文档的患者例外确定目标导联及原始来源。
    """Return ordered names and either EDF indices or bipolar electrode pairs."""
    targets = METHOD_CHANNELS[:15] + ("FZ-CZ", "CZ-PZ") if patient in ("chb13", "chb16") else (  # 17 导联例外。
        tuple(name for name in METHOD_CHANNELS if name not in ("T8-P8", "FT9-FT10"))  # 20 导联例外。
        if patient == "chb04" else METHOD_CHANNELS)  # 其余先尝试全部 22 导联。
    eeg_names = [name for name, kind in zip(raw.ch_names, raw.get_channel_types()) if kind == "eeg"]  # 跳过 ECG/EKG。
    eeg_indices = [raw.ch_names.index(name) for name in eeg_names]  # 保留原始 Raw 中的位置。
    direct = {re.sub(r"-\d+$", "", name.strip().upper()): index  # 兼容 MNE 重复名后缀。
              for name, index in zip(eeg_names[::-1], eeg_indices[::-1])}  # 重复导联取第一个。
    electrodes = {}  # 从参考导联 EDF 中寻找单电极信号。
    for name, index in zip(eeg_names, eeg_indices):  # 扫描现有 EEG 导联。
        match = re.fullmatch(r"([A-Z0-9]+)(?:-CS2)?", name.strip().upper())  # 识别 CS2 参考写法。
        if match:  # 只有明确的单电极名可以重构双极导联。
            key = "O1" if match.group(1) == "01" else match.group(1)  # 兼容数字 01。
            electrodes[key] = index  # 后续按左减右重构。
    candidates = tuple(dict.fromkeys((*targets, *COMMON_CHANNELS)))  # 同时准备回退导联的来源。
    available = {name: (direct[name] if name in direct else  # 已有双极导联直接使用。
                        tuple(electrodes[part] for part in name.split("-"))  # 否则尝试电极相减。
                        if all(part in electrodes for part in name.split("-")) else None)  # 缺失时标记。
                 for name in candidates}  # 保持 METHOD 和回退导联的顺序。
    if any(available[name] is None for name in COMMON_CHANNELS):  # 现有编码链需要公共 17 导联。
        missing = [name for name in COMMON_CHANNELS if available[name] is None]  # 报告真实缺口。
        raise ValueError(f"missing common EEG channels: {missing}")  # 不伪造编码输入。
    method_names = tuple(targets if all(available[name] is not None for name in targets) else COMMON_CHANNELS)  # 目标不齐时回退。
    method_sources = tuple(available[name] for name in method_names)  # METHOD 主张量使用的导联。
    projection_sources = tuple(available[name] for name in COMMON_CHANNELS)  # 兼容脉冲链的公共导联。
    return method_names, method_sources, tuple(COMMON_CHANNELS), projection_sources  # 两种字段各有独立通道顺序。


def method_spectrogram(window_uv):  # 计算单个 28 秒窗口的 114 频点时频张量。
    """Return clipped log amplitude and linear one-sided spectrum in microvolts."""
    values = np.asarray(window_uv, dtype=np.float64)  # 统一数据类型和单位。
    if values.ndim != 2 or values.shape[1] != round(WINDOW_SECONDS * 256):  # 固定方法窗口长度。
        raise ValueError("METHOD STFT expects channels x 7168 samples")  # 防止静默变长。
    frequencies, _, spectrum = signal.stft(values, fs=256, window="hann", nperseg=FRAME_SAMPLES,  # 固定窗函数。
                                           noverlap=FRAME_SAMPLES - HOP_SAMPLES, boundary=None,  # 非居中、无补边。
                                           padded=False, scaling="spectrum", axis=-1)  # 输出 (C, frequency, frame)。
    selected = spectrum[:, FREQUENCY_INDICES, :]  # 去掉 DC、57–63 Hz 和 117–123 Hz。
    amplitude = np.abs(selected).transpose(0, 2, 1)  # 变为 (C, T, 114)。
    transformed = np.maximum(np.log10(amplitude + 1e-6), 0.0).astype(np.float32)  # METHOD 顺序：加常数、对数、截零。
    return transformed, amplitude, frequencies[FREQUENCY_INDICES]  # 同时返回线性幅值以求功率。


def extract_method_features(raw, patient, flatline_uv=0.5, peak_to_peak_uv=500.0):  # 逐 EDF 提取 METHOD 时频特征。
    """Return METHOD spectrogram and derived legacy fields using nonoverlapping windows."""
    sfreq = float(raw.info["sfreq"])  # 读取 EDF 原始采样率。
    if sfreq != 256.0:  # METHOD.md 固定按 256 Hz 解释样本。
        raise ValueError(f"METHOD CHB-MIT requires 256 Hz, got {sfreq}")  # 不重采样冒充原方法。
    names, sources, projection_names, projection_sources = _channel_plan(raw, patient)  # 确定 STFT 和投影导联。
    all_names = tuple(dict.fromkeys((*names, *projection_names)))  # 同一窗口每条真实导联只算一次 STFT。
    source_lookup = {**dict(zip(names, sources)), **dict(zip(projection_names, projection_sources))}  # 导联到原始索引。
    all_sources = tuple(source_lookup[name] for name in all_names)  # 统一读取顺序。
    method_indices = [all_names.index(name) for name in names]  # STFT 主张量导联索引。
    projection_indices = [all_names.index(name) for name in projection_names]  # 五频段投影导联索引。
    samples = round(WINDOW_SECONDS * sfreq)  # 28 秒对应 7168 点。
    starts = np.arange(0, raw.n_times - samples + 1, samples, dtype=np.int64)  # 完整且不重叠的窗口。
    spectra = []  # 收集 (1,C,T,114) 的逐窗输入。
    powers = []  # 从同一个 STFT 派生五频段功率，供旧链使用。
    quality = []  # 记录每窗每通道的质量启发式标记。
    for start in starts:  # 仅按需读取一个窗口，控制 EDF 内存占用。
        segment = raw.get_data(start=int(start), stop=int(start + samples))  # 原始数据以 V 为单位。
        eeg = np.stack([segment[source] if isinstance(source, int) else  # 直接取现成双极通道。
                        segment[source[0]] - segment[source[1]] for source in all_sources])  # 参考导联相减。
        if not np.isfinite(eeg).all():  # 不把非有限样本送入 STFT。
            raise ValueError(f"non-finite EEG samples at {start / sfreq:g} s")  # 定位坏窗。
        transformed, amplitude, frequencies = method_spectrogram(eeg * 1e6)  # 模拟 MNE 数据帧的 µV 单位。
        spectra.append(transformed[method_indices][None])  # 主张量只保留 METHOD 目标导联。
        window_gain = signal.get_window("hann", FRAME_SAMPLES)  # 与实际 STFT 使用同一个周期 Hann 窗。
        density = amplitude ** 2 * (window_gain.sum() ** 2 / (sfreq * np.sum(window_gain ** 2)))  # µV²/Hz。
        density *= 2.0  # 所选频点都非 DC/Nyquist；Nyquist 在下一行修正。
        density[:, :, frequencies == sfreq / 2] *= 0.5  # Nyquist 只有单侧贡献。
        power = np.stack([np.sum(density[:, :, (frequencies >= low) & (frequencies < high)], axis=(1, 2))  # 各频段汇总。
                          / density.shape[1] * 1e-12 for _, low, high in BANDS], axis=-1)  # 时间帧均值及 µV² 转 V²。
        powers.append(power[projection_indices])  # 投影保留 SNN 所需公共 17 导联。
        quality.append((np.std(eeg[projection_indices], axis=1) * 1e6 >= flatline_uv)  # 排除平线通道。
                       & (np.ptp(eeg[projection_indices], axis=1) * 1e6 <= peak_to_peak_uv))  # 标记大幅值通道。
    shape = (0, len(projection_names), len(BANDS))  # 空记录保持稳定三维投影形状。
    band_power = np.stack(powers) if powers else np.empty(shape)  # 合并所有功率投影。
    log_power = np.log10(np.maximum(band_power, 1e-20))  # 对数值供画图和趋势使用。
    normalized = np.stack([log_normalize(power)[1] for power in band_power]) if powers else np.empty(shape)  # 兼容 TTFS。
    relative = band_power / np.maximum(band_power.sum(axis=-1, keepdims=True), 1e-20)  # 五频段比例。
    ratios = np.stack((band_power[:, :, 1] / np.maximum(band_power[:, :, 3], 1e-20),  # Theta/Beta。
                       (band_power[:, :, 0] + band_power[:, :, 1]) /  # 慢波之和。
                       np.maximum(band_power[:, :, 2:].sum(axis=-1), 1e-20)), axis=-1) if powers else np.empty((0, len(projection_names), 2))  # 比值。
    distribution = band_power / np.maximum(band_power.sum(axis=-1, keepdims=True), 1e-20)  # 五频段概率。
    entropy = -np.sum(distribution * np.log(np.maximum(distribution, 1e-30)), axis=-1) / np.log(5)  # 五频段投影熵。
    log_centers = np.log10(np.asarray([1.0, 6.0, 10.5, 21.5, 55.0]))  # 用五个频段的代表频率拟合投影斜率。
    centered = log_centers - log_centers.mean()  # 中心化后计算最小二乘斜率。
    slope = np.tensordot(log_power - log_power.mean(axis=-1, keepdims=True), centered, axes=([-1], [0])) / np.sum(centered ** 2)  # 每窗每通道一个值。
    feature_vectors = np.concatenate((band_power, relative, ratios, entropy[..., None], slope[..., None]), axis=-1)  # 旧列序。
    trends, trend_slopes = historical_trends(log_power, WINDOW_SECONDS)  # 基于 28 秒相邻窗口求历史变化。
    return {  # 写入 METHOD 主字段与下游兼容字段。
        "method_spectrogram": np.stack(spectra) if spectra else np.empty((0, 1, len(names), 55, 114), dtype=np.float32),  # (N,1,C,T,F)。
        "method_channel_names": np.asarray(names),  # STFT 主张量的独立导联顺序。
        "method_frequency_hz": FREQUENCY_INDICES.astype(np.float64),  # 256 Hz/256 点下索引即 Hz。
        "method_name": np.asarray("method_chbmit_stft"),  # 标记主输入算法。
        "method_frame_samples": np.asarray(FRAME_SAMPLES),  # STFT 帧长度。
        "method_hop_samples": np.asarray(HOP_SAMPLES),  # 固定的 50% 重叠步长。
        "method_window_seconds": np.asarray(WINDOW_SECONDS),  # 完整信号窗长。
        "method_stft_window": np.asarray("hann"),  # 固定 STFT 窗函数。
        "method_stft_scaling": np.asarray("spectrum"),  # scipy STFT 复数振幅标度。
        "method_input_unit": np.asarray("uV"),  # 对应 MNE 数据帧的 EEG 单位。
        "method_channel_source": np.asarray("method_22_or_documented_exception_or_common_17"),  # 记录通道选择规则。
        "band_power": band_power,  # 从 STFT 派生的 V² 频段功率。
        "log_power": log_power,  # 从派生功率取对数。
        "normalized": normalized,  # 供现有 TTFS/Delta 编码使用。
        "relative_power": relative,  # 各频段占比。
        "band_ratios": ratios,  # 两种功率比值。
        "spectral_entropy": entropy,  # 五频段投影熵。
        "spectral_slope": slope,  # 五频段投影斜率，区别于旧 Welch 斜率。
        "spectral_features": feature_vectors,  # 保持 14 列结构但内容来自 STFT。
        "quality_mask": np.stack(quality) if quality else np.empty((0, len(projection_names)), dtype=bool),  # 质量标记。
        "trend_delta_log_power": trends,  # 相邻/较远窗口变化。
        "trend_slope_log_power_per_min": trend_slopes,  # 过去数分钟内斜率。
        "trend_delta_lag_windows": np.asarray(DELTA_LAGS),  # 历史差分尺度。
        "trend_slope_minutes": np.asarray(SLOPE_MINUTES),  # 历史斜率尺度。
        "feature_names": np.asarray(FEATURE_NAMES),  # 保持已有列名顺序。
        "ratio_names": np.asarray(RATIO_NAMES),  # 保持已有功率比名称。
        "feature_version": np.asarray(METHOD_VERSION),  # 批量缓存必须识别新方法。
        "filter_mode": np.asarray("unfiltered_method_stft"),  # METHOD 不使用滤波或 ICA。
        "quality_flatline_uv": np.asarray(flatline_uv),  # 平线阈值。
        "quality_peak_to_peak_uv": np.asarray(peak_to_peak_uv),  # 大幅伪迹阈值。
        "window_start_seconds": starts / sfreq,  # 窗口相对 EDF 起点的开始秒数。
        "window_end_seconds": (starts + samples) / sfreq,  # 窗口结束秒数。
        "context_before_seconds": np.zeros(len(starts)),  # METHOD 不读窗前缓冲。
        "context_after_seconds": np.zeros(len(starts)),  # METHOD 不读窗后缓冲。
        "channel_names": np.asarray(projection_names),  # 兼容五频段投影的导联顺序。
        "band_names": np.asarray([name for name, _, _ in BANDS]),  # 五频段投影名称。
        "sfreq": np.asarray(sfreq),  # 采样率。
        "notch_hz": np.asarray(np.nan),  # METHOD 无陷波滤波。
    }  # 结束内存特征字典。
