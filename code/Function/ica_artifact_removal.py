"""作用：提供 EEG ICA 拟合、成分总览/检查与手动剔除函数，供特征预处理调用。

输入：内存中的 MNE Raw 对象、成分索引和可选参考通道；剔除须人工确认。
输出：内存中的 ICA 对象、总览/检查图或清理后的 Raw 副本；不读写磁盘文件。
"""

import os  # 设置 MNE 和绘图库的可写缓存位置。
from numbers import Integral  # 接受 Python 和 NumPy 的整数成分序号。

os.environ.setdefault("MNE_DONTWRITE_HOME", "true")  # 避免写入用户目录。
os.environ.setdefault("MNE_DATA", "/tmp/mne-eeg-features")  # MNE 配置写入临时目录。
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-eeg-features")  # 绘图库使用临时缓存。

import mne  # 使用项目已有的 EEG 数据结构和滤波实现。
from mne.preprocessing import ICA  # 使用 MNE 的 ICA 接口。


ICA_REVIEW_GUIDE = {  # 人工判读线索，不是自动分类或剔除规则。
    "EOG": "眨眼/眼球转动：大幅慢偏转，额部导联权重常较高；有眼电参考时检查同步性。",  # 眼电线索。
    "EMG": "咬牙/面肌活动：细碎高频波形，beta/gamma 功率相对较高；注意与真实高频脑电区分。",  # 肌电线索。
    "ECG": "心跳：周期性尖峰；有心电参考时核对峰值是否与心搏同步。",  # 心电线索。
    "EEG": "脑电源：可见相对稳定的 theta/alpha/beta 节律且无明确伪迹证据时应保留。",  # 保留原则。
}  # 任何单一线索都不足以自动判定。


def plot_ica_overview(ica, picks=None, show=False):  # 显示所有或指定成分的通道权重总览。
    """Plot ICA channel loadings without requiring scalp sensor coordinates."""
    import matplotlib.pyplot as plt  # 仅在需要绘图时加载 Matplotlib。
    import numpy as np  # 归一化各成分的空间权重。

    if not isinstance(ica, ICA) or not hasattr(ica, "n_components_"):  # 确保已完成拟合。
        raise TypeError("ica must be a fitted MNE ICA object")  # 避免绘制空模型。
    selected = list(range(ica.n_components_)) if picks is None else list(picks)  # 默认展示全部成分。
    if not selected or any(isinstance(index, bool) or not isinstance(index, Integral)  # 拒绝空选项和非整数索引。
                           or not 0 <= index < ica.n_components_ for index in selected):  # 校验成分范围。
        raise ValueError(f"picks must contain component indices in [0, {ica.n_components_ - 1}]")  # 明确错误。
    loadings = ica.get_components()[:, selected]  # 获取 EEG 导联乘 ICA 成分的权重矩阵。
    scale = np.maximum(np.max(np.abs(loadings), axis=0), np.finfo(float).eps)  # 各成分分别缩放。
    relative = loadings / scale  # 用相对权重显示成分内部的通道分布。
    width = max(8.0, 0.42 * len(selected) + 3.0)  # 根据成分数调整图片宽度。
    height = max(5.0, 0.28 * len(ica.ch_names) + 2.0)  # 根据通道数调整图片高度。
    fig, ax = plt.subplots(figsize=(width, height), layout="constrained")  # 创建独立总览图。
    image = ax.imshow(relative, aspect="auto", cmap="RdBu_r", vmin=-1, vmax=1)  # 画带符号的权重热图。
    ax.set_xticks(range(len(selected)), [f"IC {index}" for index in selected], rotation=90)  # 标成分序号。
    ax.set_yticks(range(len(ica.ch_names)), ica.ch_names)  # 标 EEG 导联名称。
    ax.set_xlabel("Independent component")  # 横轴是成分。
    ax.set_ylabel("EEG channel")  # 纵轴是拟合时使用的导联。
    ax.set_title("ICA channel loadings (scaled within each component)")  # 避免误读跨成分绝对大小。
    fig.colorbar(image, ax=ax, label="Relative signed loading")  # 标注归一化后的颜色范围。
    if show:  # 显式请求时才打开绘图窗口。
        plt.show()  # 不在导入模块时显示。
    return fig  # 返回图形供人工查看或自行保存。


def plot_ica_component(raw, ica, index, start=0.0, duration=20.0,  # 选择要人工检查的时间片段。
                       reference_channel=None, show=False):  # 可选 EOG/ECG 参考并控制显示。
    """Plot one component's trace, spectrum and EEG loadings without changing Raw."""
    import matplotlib.pyplot as plt  # 仅在调用检查图时加载绘图库。
    import numpy as np  # 计算频谱和参考信号的标准化波形。
    from scipy.signal import welch  # 估计成分功率谱。

    if not isinstance(raw, mne.io.BaseRaw):  # 保证输入有采样率和通道信息。
        raise TypeError("raw must be an MNE Raw object")  # 拒绝普通数组。
    if not isinstance(ica, ICA) or not hasattr(ica, "n_components_"):  # 检查 ICA 已拟合。
        raise TypeError("ica must be a fitted MNE ICA object")  # 拒绝空模型。
    if isinstance(index, bool) or not isinstance(index, Integral) or not 0 <= index < ica.n_components_:  # 校验成分序号。
        raise ValueError(f"index must be in [0, {ica.n_components_ - 1}]")  # 提供有效范围。
    if start < 0 or duration <= 0 or start >= raw.times[-1]:  # 只允许有效的记录内时间段。
        raise ValueError("start and duration must select a nonempty part of Raw")  # 避免空片段。
    if reference_channel is not None and reference_channel not in raw.ch_names:  # 检查参考通道名。
        raise ValueError(f"reference channel not found: {reference_channel}")  # 不猜测参考通道。

    stop = min(start + duration, float(raw.times[-1]))  # 把末端限制在记录范围内。
    segment = raw.copy().crop(tmin=start, tmax=stop).load_data()  # 只读取检查片段并保留原始 Raw。
    source = ica.get_sources(segment).get_data(picks=[index])[0]  # 提取该片段的 ICA 源波形。
    times = segment.times + start  # 用原始记录内秒数作为横坐标。
    sfreq = float(raw.info["sfreq"])  # 读取采样率以计算功率谱。
    freqs, power = welch(source, fs=sfreq, nperseg=min(len(source), max(2, round(2 * sfreq))))  # 估计 PSD。
    loadings = ica.get_components()[:, index]  # 读取各拟合 EEG 通道的空间权重。
    order = np.argsort(np.abs(loadings))[-min(12, len(loadings)):]  # 最多显示权重最大的十二个通道。

    fig, axes = plt.subplots(3, 1, figsize=(11, 9), layout="constrained")  # 绘制波形、频谱和权重。
    axes[0].plot(times, source, color="#266a80", linewidth=0.8, label=f"IC {index}")  # 显示成分时域波形。
    if reference_channel is not None:  # 有参考通道时比较波形同步性。
        reference = segment.get_data(picks=[reference_channel])[0]  # 读取相同时间段的参考信号。
        source_sd = float(np.std(source)) or 1.0  # 防止零方差导致除零。
        reference_sd = float(np.std(reference)) or 1.0  # 防止平线参考通道导致除零。
        axes[0].lines[0].set_ydata((source - np.mean(source)) / source_sd)  # 统一为标准差单位。
        axes[0].plot(times, (reference - np.mean(reference)) / reference_sd,  # 叠加参考波形。
                     color="#bd613f", linewidth=0.8, alpha=0.75, label=reference_channel)  # 标明参考通道。
        axes[0].legend(loc="upper right")  # 区分成分和参考波形。
        axes[0].set_ylabel("Standardized amplitude")  # 标明归一化后的纵轴。
    else:  # 无参考通道时保持 ICA 原始单位。
        axes[0].set_ylabel("ICA amplitude")  # 标明波形单位。
    axes[0].set_xlabel("Time in recording (s)")  # 标注记录内时间。
    axes[0].set_title("Component waveform")  # 提示观察慢偏转或周期尖峰。
    limit = min(80.0, sfreq / 2.0)  # 最多展示到 gamma 频段上界。
    band = (freqs > 0) & (freqs <= limit)  # 去除直流分量。
    axes[1].plot(freqs[band], 10 * np.log10(np.maximum(power[band], np.finfo(float).tiny)),  # 绘制对数功率。
                 color="#3f7651", linewidth=1.0)  # 使用可辨识的频谱颜色。
    axes[1].set_xlim(0, limit)  # 限定可解释的频率范围。
    axes[1].set_xlabel("Frequency (Hz)")  # 标注频率单位。
    axes[1].set_ylabel("PSD (dB, ICA units)")  # ICA 幅值无物理电压单位。
    axes[1].set_title("Spectrum: inspect theta/alpha/beta and high-frequency activity")  # 提示看节律与肌电。
    axes[2].barh(np.arange(len(order)), loadings[order], color="#70777c")  # 展示正负空间权重。
    axes[2].set_yticks(np.arange(len(order)), [ica.ch_names[position] for position in order])  # 对应通道名称。
    axes[2].set_xlabel("ICA channel loading")  # 权重不是电压。
    axes[2].set_title("Largest EEG channel loadings")  # 提示看额部导联是否集中。
    if show:  # 显式请求时才打开图形窗口。
        plt.show()  # 由调用者决定是否交互查看。
    return fig  # 返回图形供调用者检查或保存。


def fit_eeg_ica(raw, n_components=0.99, highpass_hz=1.0, random_state=42):  # 只拟合分解，不自动删除成分。
    """Fit ICA on a high-pass-filtered EEG copy; leave the input Raw untouched."""
    if not isinstance(raw, mne.io.BaseRaw):  # ICA 需要带采样率和通道信息的 Raw。
        raise TypeError("raw must be an MNE Raw object")  # 拒绝未定义采样率的普通数组。
    if not 0 < highpass_hz < raw.info["sfreq"] / 2:  # 高通频率必须低于 Nyquist。
        raise ValueError("highpass_hz must be between zero and Nyquist")  # 提示参数范围。
    fitting = raw.copy().pick("eeg", exclude="bads")  # 只用非坏道 EEG 拟合。
    if len(fitting.ch_names) < 2:  # ICA 至少需要两个 EEG 通道。
        raise ValueError("ICA requires at least two good EEG channels")  # 阻止无效分解。
    if isinstance(n_components, Integral) and (isinstance(n_components, bool)  # 整数成分数必须有效。
                                          or not 1 <= n_components <= len(fitting.ch_names)):  # 不可超过 EEG 通道数。
        raise ValueError(f"integer n_components must be in [1, {len(fitting.ch_names)}]")  # 提示通道限制。
    fitting.load_data()  # 校验通过后才把拟合需要的 EEG 读入内存。
    fitting.filter(l_freq=highpass_hz, h_freq=None, method="iir", verbose="ERROR")  # 仅在拟合副本上高通。
    ica = ICA(n_components=n_components, method="infomax", random_state=random_state,  # 使用 MNE 自带算法。
              max_iter="auto", verbose="ERROR")  # 迭代次数由 MNE 处理。
    ica.fit(fitting, picks="eeg", reject_by_annotation=True, verbose="ERROR")  # 跳过 MNE 标注的坏片段。
    return ica  # 返回分解供人工检查各成分。


def apply_eeg_ica(raw, ica, exclude):  # 根据人工选择的成分构建清理后的 Raw。
    """Apply selected ICA exclusions to a copy of Raw, preserving the original."""
    if not isinstance(raw, mne.io.BaseRaw):  # 只接受 MNE Raw。
        raise TypeError("raw must be an MNE Raw object")  # 保证通道元数据可用。
    if not isinstance(ica, ICA) or not hasattr(ica, "n_components_"):  # 检查已拟合的 ICA。
        raise TypeError("ica must be a fitted MNE ICA object")  # 避免使用空模型。
    components = list(exclude)  # 固定一次迭代的待剔除成分。
    if not components:  # 不允许以空列表假装完成伪迹清理。
        raise ValueError("exclude must contain manually reviewed component indices")  # 要求人为判定。
    if any(not isinstance(index, Integral) or isinstance(index, bool)  # 索引必须是整数。
           or index < 0 or index >= ica.n_components_ for index in components):  # 索引需在分解范围内。
        raise ValueError(f"component indices must be in [0, {ica.n_components_ - 1}]")  # 报告有效范围。
    cleaned = raw.copy().load_data()  # 在副本上应用 ICA，保留原始 Raw。
    ica.apply(cleaned, exclude=components, verbose="ERROR")  # 仅剔除指定的成分。
    return cleaned  # 返回内存中的去伪迹结果。
