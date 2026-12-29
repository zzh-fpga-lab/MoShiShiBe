"""作用：把单个 METHOD STFT 窗口的相邻时间帧差分编码成二值 Delta 事件。

输入：内存中的 (导联, 时间帧, 频点) METHOD 对数振幅张量及差分阈值。
输出：内存中的 (时间帧-1, 2×导联×频点) 上升/下降布尔事件；不读写磁盘。
"""

import numpy as np  # 对 STFT 时间轴求差并排布 SNN 输入。


def encode_frame_delta(spectrogram, threshold=0.05):  # 每个频点的相邻帧变化只保留方向事件。
    values = np.asarray(spectrogram, dtype=np.float32)  # METHOD STFT 的截零对数振幅。
    if values.ndim != 3 or values.shape[0] < 1 or values.shape[1] < 2 or values.shape[2] < 1:  # 至少两帧。
        raise ValueError("spectrogram must be (channels, at least 2 frames, frequencies)")  # 避免轴错位。
    if not np.isfinite(values).all():  # 非有限振幅不能编码成可信事件。
        raise ValueError("spectrogram contains non-finite values")  # 明确坏输入。
    if not np.isfinite(threshold) or threshold <= 0:  # 阈值需与对数振幅处于同一量级。
        raise ValueError("frame Delta threshold must be positive and finite")  # 禁止无阈值编码。
    changes = np.diff(values, axis=1).transpose(1, 0, 2)  # 帧 t 减帧 t-1，得到 (T-1,C,F)。
    rising = (changes > threshold).reshape(changes.shape[0], -1)  # 严格超过阈值的上升事件。
    falling = (-changes > threshold).reshape(changes.shape[0], -1)  # 严格超过阈值的下降事件。
    return np.concatenate((rising, falling), axis=1)  # 输出 (T-1,2*C*F)，不带 TTFS。
