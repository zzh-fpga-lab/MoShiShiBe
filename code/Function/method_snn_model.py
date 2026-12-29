"""作用：提供 METHOD STFT 与帧内 Delta-only 两种 ALIF 模型；当前训练入口使用帧内 Delta。

输入：内存中的 STFT (batch, 导联, 55, 114) 或帧差分 (batch, 54, 2×导联×114)。
输出：内存中的二分类 logits (batch, 2)；本模块不读写磁盘。
"""

import torch  # 张量重排和 ALIF 初始化。
from torch import nn  # 可训练输入投影、归一化和分类层。
from rockpool.nn.modules import aLIFTorch  # 项目已有的 ALIF 脉冲神经元实现。


class MethodSpectrogramSNN(nn.Module):  # 每个 STFT 时间帧推进一次脉冲状态。
    """Map frequency-channel snapshots to ALIF spikes and classify their readout."""

    def __init__(self, channels, frequencies=114, hidden=64):  # 接受每患者实际导联数。
        super().__init__()  # 注册 PyTorch 子模块。
        if channels < 1 or frequencies < 1 or hidden < 1:  # 形状参数必须有效。
            raise ValueError("channels, frequencies and hidden must be positive")  # 防止空网络。
        self.channels = channels  # 前向验证导联维度。
        self.frequencies = frequencies  # 前向验证频点维度。
        self.input_norm = nn.LayerNorm(channels * frequencies)  # 每帧内平衡各导联频点。
        self.projection = nn.Linear(channels * frequencies, hidden)  # 把一帧 STFT 映射成突触电流。
        self.alif = aLIFTorch(hidden, dt=1e-3, tau_mem=0.02, tau_syn=0.01,  # 使用现有项目的 ALIF 参数。
                              tau_ahp=0.2, threshold=0.1, max_spikes_per_dt=1,  # 每步最多一次发放。
                              w_ahp_init_func=lambda shape: -0.05 * torch.ones(shape))  # 阈值自适应初值。
        for _, parameter in self.alif.named_parameters():  # Rockpool 的 parameters() 返回参数字典，使用 PyTorch 命名迭代接口。
            parameter.requires_grad_(False)  # 只训练输入映射和读出层。
        self.readout = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, 2))  # 输出阴性和阳性 logits。

    def forward(self, spectrogram):  # 由 METHOD 主张量直接分类。
        if (spectrogram.ndim != 4 or spectrogram.shape[1] != self.channels  # 输入需 (B,C,T,F)。
                or spectrogram.shape[3] != self.frequencies):  # 频点顺序必须匹配。
            raise ValueError("spectrogram must be (batch, channels, frames, frequencies)")  # 避免轴互换。
        batch, channels, frames, frequencies = spectrogram.shape  # 获取动态 batch 和时间帧数。
        sequence = spectrogram.permute(0, 2, 1, 3).reshape(batch, frames, channels * frequencies)  # T 为时间轴。
        currents = self.projection(self.input_norm(sequence))  # 每帧产生 ALIF 输入电流。
        self.alif.reset_state()  # 每个独立 EEG 窗口从相同初始膜电位开始。
        spikes, _, _ = self.alif(currents)  # 模型内部产生脉冲序列。
        return self.readout(spikes.mean(dim=1))  # 对 55 帧脉冲率做分类读出。


class MethodFrameDeltaSNN(nn.Module):  # 同一个 STFT 窗口内的 54 次帧变化驱动单支路。
    """内存输入：(B,54,2×C×114) 帧差分事件；输出：(B,2) 分类 logits。"""

    def __init__(self, channels, frequencies=114, hidden=64):  # 导联、频点与可训练投影维度。
        super().__init__()  # 注册 PyTorch 模块。
        if channels < 1 or frequencies < 1 or hidden < 1:  # 禁止空输入或空隐藏层。
            raise ValueError("channels, frequencies and hidden must be positive")  # 明确参数错误。
        self.inputs = channels * frequencies * 2  # 所有 METHOD 频点分别有上升和下降通道。
        self.projection = nn.Linear(self.inputs, hidden)  # 把事件脉冲映射为 ALIF 输入电流。
        self.alif = aLIFTorch(hidden, dt=1e-3, tau_mem=0.02, tau_syn=0.01,  # 与项目现有 ALIF 参数一致。
                              tau_ahp=0.2, threshold=0.1, max_spikes_per_dt=1,  # 每步至多一脉冲。
                              w_ahp_init_func=lambda shape: -0.05 * torch.ones(shape))  # 固定初始自适应权重。
        for _, parameter in self.alif.named_parameters():  # 沿用现有项目固定 ALIF 本征参数。
            parameter.requires_grad_(False)  # 训练输入投影和分类读出。
        self.readout = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, 2))  # 二分类 logits。

    def forward(self, delta):  # 单支路时间序列前向。
        if delta.ndim != 3 or delta.shape[1] != 54 or delta.shape[2] != self.inputs:  # 输入需 (B,54,2×C×114)。
            raise ValueError("delta must be (batch, 54 frame changes, 2 * channels * frequencies)")  # 阻止通道轴错位。
        self.alif.reset_state()  # 每个 EEG 样本从相同膜电位开始。
        spikes, _, _ = self.alif(self.projection(delta))  # 只推进 Delta 事件脉冲。
        return self.readout(spikes.mean(dim=1))  # 读取该窗事件模式。
