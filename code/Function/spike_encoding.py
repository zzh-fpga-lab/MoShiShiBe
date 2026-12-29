"""作用：把归一化五频段功率编码为 TTFS 状态和阈值化 Delta 脉冲。

输入：内存中的 normalized (windows, channels, bands) 数组及编码参数。
输出：布尔脉冲数组 (windows, bins, 3 * channels * bands)；本模块不写文件。
"""

import numpy as np  # 数组运算、TTFS 时间映射、脉冲矩阵构造。


# 编码格式版本号，用于检测旧版 spike 文件。
ENCODING_VERSION = 2


def _place_spikes(spikes, values, offset, threshold, n_bins, strict=False):
    """在脉冲矩阵中放置满足阈值条件的 TTFS 脉冲。

    参数：
        spikes: 三维布尔数组 (windows, n_bins, total_features)，原地修改。
        values: 二维数值数组 (windows, features)，待编码值。
        offset: 特征通道在 spikes 中的起始偏移量。
        threshold: 发放阈值。
        n_bins: 时间 bin 总数。
        strict: True 时要求严格大于阈值；False 时 >= 阈值或浮点近似等于阈值。
    """
    # 根据 strict 标志判断哪些特征需要发放脉冲。
    active = ((values > threshold) if strict else
              (values >= threshold) | np.isclose(values, threshold, rtol=0, atol=1e-12))
    # 找出所有活跃的 (window, feature) 索引对。
    windows, features = np.nonzero(active)
    if windows.size:
        # TTFS 时间映射：值越大，发放越早。
        # times 取值范围 [0, n_bins-1]：最大 1.0 -> bin 0，最小 0.0 -> bin n_bins-1。
        times = np.rint((1.0 - values[windows, features]) * (n_bins - 1)).astype(int)
        # 在脉冲矩阵对应位置设为 True。
        spikes[windows, times, offset + features] = True


def encode_spikes(normalized, n_bins=16, state_threshold=0.0,
                  change_threshold=0.05):
    """Encode state, rising change, and falling change in separate channels.

    Input is (windows, channels, bands), with values in [0, 1]. Output is a
    boolean (windows, time bins, 3 * channels * bands) array. Each active
    feature fires once; larger values fire earlier. Changes reset at the
    beginning of every call, so call this once per EDF recording.
    """
    # 转换为 numpy 数组。
    normalized = np.asarray(normalized)
    # 形状必须是 (windows, channels, bands)，各维至少 1。
    if normalized.ndim != 3 or normalized.shape[1] < 1 or normalized.shape[2] < 1:
        raise ValueError("normalized must have shape (windows, channels, bands)")
    # 必须是数值类型。
    if not np.issubdtype(normalized.dtype, np.number):
        raise ValueError("normalized features must be numeric")
    # 拒绝含有 NaN/Inf 或超出 [0, 1] 范围的值。
    if not np.isfinite(normalized).all() or np.any((normalized < 0) | (normalized > 1)):
        raise ValueError("normalized features must be finite and in [0, 1]")
    # n_bins 必须是 >= 2 的整数。
    if not isinstance(n_bins, (int, np.integer)) or n_bins < 2:
        raise ValueError("n_bins must be an integer of at least 2")
    # 状态阈值范围 [0, 1]，变化事件阈值范围 (0, 1]。
    if not (0 <= state_threshold <= 1 and 0 < change_threshold <= 1):
        raise ValueError("state threshold must lie in [0, 1]; change in (0, 1]")

    # 提取三个维度的大小。
    n_windows, n_channels, n_bands = normalized.shape
    # 总特征数 = 通道数 × 频段数。
    n_features = n_channels * n_bands
    # 展平为二维数组 (windows, features)，便于逐特征编码。
    flat = normalized.reshape(n_windows, n_features)
    # 初始化脉冲矩阵：三组通道（状态、上升变化、下降变化），每组 n_features 个。
    spikes = np.zeros((n_windows, n_bins, 3 * n_features), dtype=bool)
    # 第一组（偏移 0）：当前窗口的 TTFS 状态编码。
    _place_spikes(spikes, flat, 0, state_threshold, n_bins)
    # 计算窗口间变化量：delta[t] = flat[t] - flat[t-1]。
    changes = np.zeros_like(flat)
    changes[1:] = flat[1:] - flat[:-1]
    # 第二组（偏移 n_features）：上升变化事件（值增加超过阈值）。
    _place_spikes(spikes, np.maximum(changes, 0), n_features, change_threshold, n_bins, strict=True)
    # 第三组（偏移 2*n_features）：下降变化事件（值减少超过阈值）。
    _place_spikes(spikes, np.maximum(-changes, 0), 2 * n_features, change_threshold, n_bins, strict=True)
    # 返回最终脉冲数组。
    return spikes
