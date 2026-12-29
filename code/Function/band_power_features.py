"""作用：用 Welch 谱计算 14 维特征，并由历史窗口求多尺度变化趋势。

输入：内存中的 EEG 数组、采样率或五频段功率数组；无直接磁盘读取。
输出：每通道 14 维谱特征及旧版归一化数组；本模块不写文件。
"""

import numpy as np  # 数组运算、分位数计算、对数变换。
from scipy import integrate, signal  # Welch PSD 估计和梯形积分。


# 五个脑电频段定义：名称、低频边界 (Hz)、高频边界 (Hz)。
BANDS = (
    ("delta", 0.5, 4.0),   # Delta 波：深睡、婴幼儿 EEG。
    ("theta", 4.0, 8.0),   # Theta 波：浅睡、注意力涣散。
    ("alpha", 8.0, 13.0),  # Alpha 波：清醒闭眼、放松状态。
    ("beta", 13.0, 30.0),  # Beta 波：清醒活动、焦虑。
    ("gamma", 30.0, 80.0), # Gamma 波：认知整合、高频活动。
)

FEATURE_VERSION = 4  # 标识 14 维谱特征、多尺度历史趋势和因果滤波。
RATIO_NAMES = ("theta_beta", "slow_fast")  # theta/beta、(delta+theta)/(alpha+beta+gamma)。
DELTA_LAGS = (1, 5, 10)  # 分别相隔 30 秒、2.5 分钟、5 分钟。
SLOPE_MINUTES = (5, 10, 20)  # 对过去 5、10、20 分钟功率轨迹拟合斜率。
FEATURE_NAMES = tuple(f"absolute_{name}" for name, _, _ in BANDS) + tuple(  # 前五维是绝对功率。
    f"relative_{name}" for name, _, _ in BANDS) + RATIO_NAMES + (  # 接着是相对功率和比值。
    "spectral_entropy", "spectral_slope")  # 最后是归一化熵和对数 PSD 斜率。


def extract_spectral_features(data, sfreq):  # 一次 Welch 估计提取全部谱特征。
    """Return band power, relative power, ratios, entropy and log-log PSD slope."""
    data = np.asarray(data, dtype=np.float64)  # 保持谱估计数值精度。
    if data.ndim != 2 or data.shape[1] < round(4 * sfreq):  # 每通道至少需要四秒。
        raise ValueError("at least four seconds of channel-by-sample data required")  # 拒绝短窗口。
    segment = round(4 * sfreq)  # 沿用四秒 Welch 子窗。
    frequencies, psd = signal.welch(data, fs=sfreq, nperseg=segment,  # 估计功率谱密度。
                                    noverlap=segment // 2, scaling="density", axis=-1)  # 50% 重叠。
    powers = []  # 收集每个频段的绝对功率。
    for _, low, high in BANDS:  # 用同一 PSD 积分五个频段。
        band = (frequencies >= low) & (frequencies <= high)  # 包含频段两端。
        powers.append(integrate.trapezoid(psd[:, band], frequencies[band], axis=-1))  # 单位 V²。
    power = np.stack(powers, axis=-1)  # 输出形状为通道 x 五频段。
    relative = power / np.maximum(power.sum(axis=1, keepdims=True), 1e-20)  # 五频段总功率归一化。
    theta_beta = power[:, 1] / np.maximum(power[:, 3], 1e-20)  # 中频与 beta 功率比。
    slow_fast = (power[:, 0] + power[:, 1]) / np.maximum(power[:, 2:].sum(axis=1), 1e-20)  # 慢/快波比。
    ratios = np.stack((theta_beta, slow_fast), axis=-1)  # 两种比值维度固定。
    selected = (frequencies >= 0.5) & (frequencies <= 80.0)  # 只分析带通范围内的 PSD。
    spectral = np.maximum(psd[:, selected], 0.0)  # 轻微数值误差不应产生负功率。
    distribution = spectral / np.maximum(spectral.sum(axis=1, keepdims=True), 1e-30)  # PSD 频点概率。
    entropy = -np.sum(distribution * np.log(np.maximum(distribution, 1e-30)), axis=1)  # Shannon 熵。
    entropy /= np.log(distribution.shape[1])  # 按频点数归一化到 [0, 1]。
    log_frequency = np.log10(frequencies[selected])  # 谱斜率使用 log10 频率。
    centered_frequency = log_frequency - log_frequency.mean()  # 预先中心化回归自变量。
    log_psd = np.log10(np.maximum(spectral, 1e-30))  # PSD 取对数并避免 log(0)。
    slope = ((log_psd - log_psd.mean(axis=1, keepdims=True)) @ centered_frequency  # 最小二乘分子。
             / np.sum(centered_frequency ** 2))  # 最小二乘分母。
    combined = np.concatenate((power, relative, ratios, entropy[:, None], slope[:, None]), axis=1)  # 14 维。
    return power, relative, ratios, entropy, slope, combined  # 供预处理阶段分别保存。


def historical_trends(log_power, step_seconds=30.0):  # 从过去窗口提取变化和趋势。
    """Return causal log-power deltas/slopes; unavailable history stays NaN."""
    values = np.asarray(log_power, dtype=np.float64)  # 使用窗口 x 通道 x 频段数组。
    if values.ndim != 3 or values.shape[2] != len(BANDS) or step_seconds <= 0:  # 校验输入约定。
        raise ValueError("log_power must be (windows, channels, five bands); step must be positive")  # 报告错误。
    windows, channels, bands = values.shape  # 获取趋势数组形状。
    deltas = np.full((windows, channels, bands, len(DELTA_LAGS)), np.nan)  # 历史不足时标记 NaN。
    slopes = np.full((windows, channels, bands, len(SLOPE_MINUTES)), np.nan)  # 斜率也用 NaN 标记。
    for index, lag in enumerate(DELTA_LAGS):  # 分别计算三种历史间隔。
        if windows > lag:  # 至少有当前窗和对应历史窗。
            deltas[lag:, :, :, index] = values[lag:] - values[:-lag]  # 当前对数功率减历史对数功率。
    for index, minutes in enumerate(SLOPE_MINUTES):  # 分别拟合三个时间尺度。
        count = max(2, round(minutes * 60 / step_seconds) + 1)  # 至少两点才能拟合斜率。
        if windows < count:  # EDF 太短时此尺度全无效。
            continue  # 保留 NaN，不借用其他文件或未来数据。
        times = np.arange(count) * step_seconds / 60.0  # 自变量单位为分钟。
        centered = times - times.mean()  # 中心化拟合时间轴。
        denominator = np.sum(centered ** 2)  # 计算最小二乘分母。
        for end in range(count - 1, windows):  # 只使用当前窗和过去连续窗口。
            history = values[end - count + 1:end + 1]  # 截取窗口历史。
            slopes[end, :, :, index] = np.tensordot(centered, history, axes=(0, 0)) / denominator  # 每分钟斜率。
    return deltas, slopes  # 两组数组均为窗口 x 通道 x 频段 x 尺度。


def extract_band_power(data, sfreq):
    """Return V-squared powers with shape (channels, five bands)."""
    # 转换为 float64 数组，保证数值精度。
    return extract_spectral_features(data, sfreq)[0]  # 保持旧调用方的返回格式。


def log_normalize(band_power):
    """Return log10 powers and 5/95 percentile scaled values per window."""
    # 转换为 float64 数组，保证数值精度。
    band_power = np.asarray(band_power, dtype=np.float64)
    # 输入必须是 (channels, 5) 的二维数组。
    if band_power.ndim != 2 or band_power.shape[1] != len(BANDS):
        raise ValueError("band_power must have shape (channels, five bands)")
    # 拒绝含有负数或非有限值的功率。
    if not np.isfinite(band_power).all() or np.any(band_power < 0):
        raise ValueError("band powers must be finite and nonnegative")
    # log10 变换：加上 1e-20 防止 log(0)。
    log_power = np.log10(np.maximum(band_power, 1e-20))
    # 计算 5% 和 95% 分位数作为归一化端点。
    low, high = np.percentile(log_power, (5, 95))
    # 如果 high <= low 说明该窗口功率没有变化，归一化结果全零。
    if high <= low:
        normalized = np.zeros_like(log_power)
    else:
        # 线性缩放到 [0, 1] 区间，超过端点的值截断。
        normalized = np.clip((log_power - low) / (high - low), 0.0, 1.0)
    # 返回对数功率和归一化功率。
    return log_power, normalized
