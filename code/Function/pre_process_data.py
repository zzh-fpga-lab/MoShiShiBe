"""作用：计算 EEG 窗口起点，并对窗口信号做去趋势和滤波。

输入：内存中的 EEG 通道 x 采样点数组、采样率与窗口参数。
输出：窗口起点或滤波后数组返回值；本模块不直接读写 EDF 文件。
"""

import numpy as np  # 数组运算，构造窗口起点数组。
from scipy import signal  # 信号处理：去趋势、带通滤波、陷波。


def window_starts(n_samples, sfreq, window_seconds=60.0, step_seconds=30.0):
    """Return sample offsets of complete, regularly spaced windows."""
    # 校验采样率、窗口长度和步长必须为正数。
    if sfreq <= 0 or window_seconds <= 0 or step_seconds <= 0:
        raise ValueError("sampling rate, window and step must be positive")
    # 将窗口秒数转换为采样点数（四舍五入）。
    window = round(window_seconds * sfreq)
    # 将步长秒数转换为采样点数。
    step = round(step_seconds * sfreq)
    # 窗口至少 2 个采样点，步长至少 1 个采样点。
    if window < 2 or step < 1:
        raise ValueError("window or step is shorter than one sample")
    # EEG 总长度不足一个完整窗口时返回空数组。
    if n_samples < window:
        return np.empty(0, dtype=np.int64)
    # 从 0 开始，每隔 step 个采样点取一个窗口起点，直到最后一个完整窗口。
    return np.arange(0, n_samples - window + 1, step, dtype=np.int64)


def preprocess_window(data, sfreq, notch_hz=60.0, causal=False):  # 新特征使用因果模式，旧调用保持默认。
    """Detrend and filter a channel-by-sample array, including any context."""
    # 转换为 float64 数组，保证数值精度。
    data = np.asarray(data, dtype=np.float64)
    # 输入必须是二维数组 (channels, samples) 且至少 2 个采样点。
    if data.ndim != 2 or data.shape[1] < 2:
        raise ValueError("data must have shape (channels, samples)")
    # 拒绝含有 NaN 或 Inf 的无效 EEG 数据。
    if not np.isfinite(data).all():
        raise ValueError("EEG window contains non-finite samples")
    # 采样率必须超过 160 Hz，以便做 80 Hz 高通。
    if sfreq <= 160:
        raise ValueError("sampling rate must exceed 160 Hz for the 80 Hz band")
    # 因果模式不能用整个窗口拟合线性趋势，否则早期输出依赖未来样本。
    filtered = data if causal else signal.detrend(data, axis=-1, type="linear")
    # 构造 4 阶 Butterworth 带通滤波器 (0.5-80 Hz)，使用二阶节形式保证数值稳定。
    sos = signal.butter(4, (0.5, 80.0), btype="bandpass", fs=sfreq, output="sos")
    # 双向滤波（零相位），使用 sosfiltfilt 处理二阶节系数。
    filtered = signal.sosfilt(sos, filtered, axis=-1) if causal else signal.sosfiltfilt(sos, filtered, axis=-1)  # 因果或离线零相位滤波。
    # 可选陷波滤波，去除电源线干扰。
    if notch_hz is not None:
        # 陷波频率必须在 (0, Nyquist) 范围内。
        if not 0 < notch_hz < sfreq / 2:
            raise ValueError("notch frequency must lie below Nyquist")
        # 构造 Q=30 的 IIR 陷波滤波器。
        b, a = signal.iirnotch(notch_hz, Q=30, fs=sfreq)
        # 双向零相位陷波滤波。
        filtered = signal.lfilter(b, a, filtered, axis=-1) if causal else signal.filtfilt(b, a, filtered, axis=-1)  # 陷波遵循同一模式。
    # 返回预处理后的 EEG 数组。
    return filtered
