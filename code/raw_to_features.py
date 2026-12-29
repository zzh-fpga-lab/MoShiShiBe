"""作用：默认按 METHOD.md 从 EDF 提取 STFT 特征；可显式使用旧频段功率与人工 ICA。

输入：默认 ECG_data/1.0.0/{patient}/*.edf；可指定 EDF、方法和人工 ICA 成分。
输出：默认 data/features/{patient}/*_features.npz；首次覆盖旧文件时写入 data/features_before_method/ 或 data/features_before_ica/。
"""

import argparse  # 解析单患者或单 EDF 命令。
import json  # 读取人工审核的 ICA 清单。
from pathlib import Path  # 管理项目相对路径。
import re  # 解析双极与参考电极名称。
import shutil  # 首次覆盖时保存旧特征。

import numpy as np  # 计算频段字段与来源元数据。

from Function.band_power_features import (BANDS, DELTA_LAGS, FEATURE_NAMES, FEATURE_VERSION,  # 旧特征结构。
                                          RATIO_NAMES, SLOPE_MINUTES, extract_spectral_features,  # Welch 谱特征。
                                          historical_trends, log_normalize)  # 历史趋势与脉冲归一化。
from Function.method_stft_features import extract_method_features  # METHOD 时频主张量。
from Function.npz_io import save_npz  # 原子保存特征归档。
from Function.pre_process_data import preprocess_window, window_starts  # 旧版因果滤波与分窗。
from Function.seizure_dataset import COMMON_CHANNELS  # 共用的 17 条双极导联。


PROJECT_ROOT = Path(__file__).resolve().parents[1]  # 所有默认路径相对项目根目录。


def load_ica_manifest(path):  # 读取按 EDF 文件名索引的人工决定。
    """Return reviewed component indices for each patient/EDF key."""
    manifest = json.loads(Path(path).read_text(encoding="utf-8"))  # 用 JSON 解析清单。
    if not isinstance(manifest, dict):  # 清单顶层必须是对象。
        raise ValueError("ICA manifest must be a JSON object")  # 避免数组与路径混淆。
    for key, indices in manifest.items():  # 检查每份 EDF 的审核结果。
        parts = Path(key).parts if isinstance(key, str) else ()  # 拒绝非字符串路径键。
        if len(parts) != 2 or not parts[0].startswith("chb") or not parts[1].lower().endswith(".edf"):  # 固定格式。
            raise ValueError(f"invalid ICA manifest key: {key}")  # 不接受跨目录路径。
        if (not isinstance(indices, list) or any(type(index) is not int or index < 0 for index in indices)  # 非负整数。
                or len(indices) != len(set(indices))):  # 重复成分没有意义。
            raise ValueError(f"invalid ICA component indices for {key}")  # 保证清单可复现。
    return manifest  # 空列表表示审核后无需剔除。


def mark_ica_reference_channels(raw):  # 将未标类型的心电参考从 EEG 中剔除。
    """Mark explicit ECG/EKG labels on an MNE Raw and return their names."""
    labels = {name: "ecg" for name in raw.ch_names if name.upper().startswith(("ECG", "EKG"))}  # 识别心电。
    if labels:  # 没有心电时不修改 Raw。
        raw.set_channel_types(labels, verbose="ERROR")  # 使 MNE ICA 只拟合脑电。
    return tuple(labels)  # 供 ICA 审查脚本记录参考通道。


def _eeg_picks(raw):  # 获得非心电的 EEG 原始通道下标。
    kinds = raw.get_channel_types() if hasattr(raw, "get_channel_types") else ["eeg"] * len(raw.ch_names)  # 兼容测试对象。
    return [index for index, (name, kind) in enumerate(zip(raw.ch_names, kinds))  # 保留 EDF 通道次序。
            if kind == "eeg" and not name.upper().startswith(("ECG", "EKG"))]  # 不把心电当 EEG。


def _bipolar_pairs(channel_names):  # 识别是否需要重构公共双极导联。
    """Return source index pairs for a complete referential montage, else None."""
    normalized = {re.sub(r"-\d+$", "", name.strip().upper()) for name in channel_names}  # 去重名后缀。
    if all(name in normalized for name in COMMON_CHANNELS):  # 已有完整双极导联。
        return None  # 无需相减。
    electrodes = {}  # 将单电极名称映射到原始位置。
    for index, name in enumerate(channel_names):  # 遍历参考通道。
        match = re.fullmatch(r"([A-Z0-9]+)(?:-CS2)?", name.strip().upper())  # 仅接受明确参考。
        if match:  # 可识别时记录电极。
            electrode = "O1" if match.group(1) == "01" else match.group(1)  # 兼容 EDF 的 01 写法。
            electrodes[electrode] = index  # 保留信号下标。
    required = {part for name in COMMON_CHANNELS for part in name.split("-")}  # 公共导联要求的电极。
    if not required.issubset(electrodes):  # 无法完整重构时不伪造导联。
        return None  # 后续训练阶段检查通道是否齐全。
    return [(electrodes[left], electrodes[right]) for left, right in  # EEG 双极导联为左减右。
            (name.split("-") for name in COMMON_CHANNELS)]  # 顺序与训练一致。


def extract_recording_features(raw, window_seconds=60.0, step_seconds=30.0,  # 旧版窗口配置。
                               context_seconds=5.0, notch_hz=60.0,  # 旧版窗前缓冲和陷波。
                               flatline_uv=0.5, peak_to_peak_uv=500.0):  # 质量阈值。
    """Return causal Welch features for the explicit legacy mode."""
    sfreq = float(raw.info["sfreq"])  # 读取 EDF 采样率。
    starts = window_starts(raw.n_times, sfreq, window_seconds, step_seconds)  # 只保留完整窗口。
    if context_seconds < 0:  # 窗前缓冲不能为负。
        raise ValueError("context_seconds must be nonnegative")  # 及早指出配置错误。
    picks = _eeg_picks(raw)  # ECG/EKG 不进入脑电特征。
    eeg_names = [raw.ch_names[index] for index in picks]  # 保存真实 EEG 通道名称。
    pairs = _bipolar_pairs(eeg_names)  # 参考导联需要先重构。
    names = COMMON_CHANNELS if pairs is not None else eeg_names  # 输出通道顺序。
    samples = round(window_seconds * sfreq)  # 把窗长换算成采样点。
    context = round(context_seconds * sfreq)  # 把历史缓冲换算成采样点。
    powers, relatives, ratios, entropies, slopes, vectors, quality, before = [], [], [], [], [], [], [], []  # 逐窗结果。
    for start in starts:  # 按时间顺序处理每个窗口。
        begin = max(0, int(start) - context)  # 首窗截断历史缓冲。
        data = raw.get_data(start=begin, stop=int(start) + samples)[picks]  # 不读取当前窗之后的 EEG。
        if pairs is not None:  # 在滤波前转换成公共双极导联。
            data = np.stack([data[left] - data[right] for left, right in pairs])  # 左电极减右电极。
        filtered = preprocess_window(data, sfreq, notch_hz, causal=True)  # 因果滤波历史和当前窗口。
        window = filtered[:, int(start) - begin:int(start) - begin + samples]  # 只统计目标窗口。
        power, relative, ratio, entropy, slope, vector = extract_spectral_features(window, sfreq)  # 统一 Welch 谱。
        powers.append(power)  # 保存 V² 频段功率。
        relatives.append(relative)  # 保存相对功率。
        ratios.append(ratio)  # 保存频段比值。
        entropies.append(entropy)  # 保存归一化谱熵。
        slopes.append(slope)  # 保存对数谱斜率。
        vectors.append(vector)  # 保存 14 维综合特征。
        quality.append((np.std(window, axis=1) * 1e6 >= flatline_uv)  # 平线检测。
                       & (np.ptp(window, axis=1) * 1e6 <= peak_to_peak_uv))  # 大幅伪迹检测。
        before.append((int(start) - begin) / sfreq)  # 保存实际窗前缓冲。
    shape = (0, len(names), len(BANDS))  # 空记录维度仍固定。
    band_power = np.stack(powers) if powers else np.empty(shape)  # 合并所有窗。
    log_power = np.log10(np.maximum(band_power, 1e-20))  # 对数功率供趋势和图表。
    normalized = np.stack([log_normalize(power)[1] for power in band_power]) if powers else np.empty(shape)  # 脉冲输入。
    trends, trend_slopes = historical_trends(log_power, step_seconds)  # 只使用已有历史窗口。
    return {  # 保持旧链的特征字段和维度。
        "band_power": band_power,  # V² 频段功率。
        "log_power": log_power,  # 对数 V² 频段功率。
        "normalized": normalized,  # TTFS/Delta 编码使用的数值。
        "relative_power": np.stack(relatives) if relatives else np.empty(shape),  # 相对功率。
        "band_ratios": np.stack(ratios) if ratios else np.empty((0, len(names), 2)),  # 两种功率比。
        "spectral_entropy": np.stack(entropies) if entropies else np.empty((0, len(names))),  # 谱熵。
        "spectral_slope": np.stack(slopes) if slopes else np.empty((0, len(names))),  # 谱斜率。
        "spectral_features": np.stack(vectors) if vectors else np.empty((0, len(names), len(FEATURE_NAMES))),  # 综合特征。
        "quality_mask": np.stack(quality) if quality else np.empty((0, len(names)), dtype=bool),  # 质量掩码。
        "quality_flatline_uv": np.asarray(flatline_uv),  # 平线阈值。
        "quality_peak_to_peak_uv": np.asarray(peak_to_peak_uv),  # 峰峰值阈值。
        "trend_delta_log_power": trends,  # 多尺度功率差分。
        "trend_slope_log_power_per_min": trend_slopes,  # 多尺度历史斜率。
        "trend_delta_lag_windows": np.asarray(DELTA_LAGS),  # 差分窗口间隔。
        "trend_slope_minutes": np.asarray(SLOPE_MINUTES),  # 斜率分钟尺度。
        "feature_names": np.asarray(FEATURE_NAMES),  # 14 个特征名称。
        "ratio_names": np.asarray(RATIO_NAMES),  # 功率比名称。
        "feature_version": np.asarray(FEATURE_VERSION),  # 旧方法缓存版本。
        "filter_mode": np.asarray("causal"),  # 窗口滤波只用历史和当前样本。
        "window_start_seconds": starts / sfreq,  # 相对 EDF 的窗口起点。
        "window_end_seconds": (starts + samples) / sfreq,  # 相对 EDF 的窗口终点。
        "context_before_seconds": np.asarray(before),  # 实际窗前缓冲。
        "context_after_seconds": np.zeros(len(starts)),  # 没有窗后缓冲。
        "channel_names": np.asarray(names),  # 输出 EEG 导联顺序。
        "band_names": np.asarray([name for name, _, _ in BANDS]),  # 五频段名称。
        "sfreq": np.asarray(sfreq),  # 原始采样率。
        "notch_hz": np.asarray(np.nan if notch_hz is None else notch_hz),  # 旧模式陷波频率。
    }  # 返回纯内存字典。


def process_edf(path, output_root, window_seconds=60.0, step_seconds=30.0,  # 单份 EDF 入口。
                context_seconds=5.0, notch_hz=60.0, flatline_uv=0.5,  # 旧版窗口和质量参数。
                peak_to_peak_uv=500.0, ica_exclude=None, ica_components=20,  # 人工 ICA 选项。
                replace_ica_with_raw=False, feature_method="method_stft"):  # 默认 METHOD 特征。
    """Write the selected feature format after backing up the prior output once."""
    import mne  # 仅在读取 EDF 时导入 MNE。

    path = Path(path)  # 统一源路径类型。
    feature_path = Path(output_root) / "features" / path.parent.name / f"{path.stem}_features.npz"  # 固定下游位置。
    if feature_method not in ("method_stft", "legacy_band_power"):  # 只允许两种有标记的方法。
        raise ValueError(f"unknown feature method: {feature_method}")  # 防止写出含糊来源。
    if feature_method == "method_stft" and ica_exclude is not None:  # METHOD 原文没有 ICA。
        raise ValueError("METHOD STFT has no ICA; use legacy_band_power")  # 不混用流程。
    if feature_method == "legacy_band_power" and ica_exclude is None and feature_path.exists():  # 检查既有 ICA。
        with np.load(feature_path, allow_pickle=False) as prior:  # 仅读来源标记。
            if "ica_mode" in prior and str(prior["ica_mode"]) == "manual_offline" and not replace_ica_with_raw:  # 人工清理保护。
                raise ValueError("existing ICA feature requires --replace-ica-with-raw")  # 读 EDF 前停止。
    if not path.is_file() or path.stat().st_size == 0:  # 缺失或空 EDF 无法处理。
        raise ValueError(f"missing or empty EDF: {path}")  # 提示具体文件。
    raw = mne.io.read_raw_edf(path, preload=False, verbose="ERROR")  # 延迟读取原始脑电。
    try:  # 确保 EDF 文件句柄被释放。
        if feature_method == "method_stft":  # 28 秒 STFT 主流程。
            features = extract_method_features(raw, path.parent.name, flatline_uv, peak_to_peak_uv)  # 生成张量及投影。
        else:  # 旧 Welch 频段流程。
            source, fitted = raw, 0  # 默认不做 ICA。
            if ica_exclude:  # 仅非空人工索引触发 ICA。
                from Function.ica_artifact_removal import apply_eeg_ica, fit_eeg_ica  # 延迟加载 ICA。

                source = raw.copy()  # 保持原始 Raw 不变。
                mark_ica_reference_channels(source)  # 排除心电参考参与 ICA。
                ica = fit_eeg_ica(source, n_components=ica_components)  # 全 EDF 离线拟合。
                fitted = int(ica.n_components_)  # 记录实际成分数。
                source = apply_eeg_ica(source, ica, ica_exclude)  # 仅剔除人工确认的成分。
            features = extract_recording_features(source, window_seconds, step_seconds,  # 旧版窗口与滤波。
                                                  context_seconds, notch_hz, flatline_uv, peak_to_peak_uv)  # 质量阈值。
            features.update({  # 保留人工 ICA 的来源信息。
                "ica_mode": np.asarray("manual_offline" if ica_exclude is not None else "none"),  # 模式。
                "ica_exclude": np.asarray(ica_exclude or [], dtype=np.int64),  # 被剔除的索引。
                "ica_components_requested": np.asarray(ica_components),  # 请求成分数。
                "ica_fitted_components": np.asarray(fitted),  # 实际成分数。
                "ica_fit_scope": np.asarray("full_edf" if ica_exclude else "none"),  # 非因果拟合范围。
                "filter_mode": np.asarray("causal_after_offline_ica" if ica_exclude else "causal"),  # 滤波性质。
            })  # 完成来源标记。
    finally:  # 释放原始 EDF 句柄。
        raw.close()  # MNE Raw 关闭。
    if feature_path.exists():  # 首次覆盖已有特征时备份。
        folder = "features_before_method" if feature_method == "method_stft" else "features_before_ica"  # 区分方法。
        backup = Path(output_root) / folder / path.parent.name / feature_path.name  # 保留患者与文件名。
        if not backup.exists():  # 早期备份不能被新运行覆盖。
            backup.parent.mkdir(parents=True, exist_ok=True)  # 创建备份目录。
            shutil.copy2(feature_path, backup)  # 复制旧 NPZ。
    save_npz(feature_path, features)  # 原子替换主特征文件。
    return feature_path, features["band_power"].shape  # 返回投影维度供命令行和报告使用。


def main():  # 单患者或单文件命令行。
    parser = argparse.ArgumentParser(description=__doc__)  # 帮助信息包含路径说明。
    parser.add_argument("--patient", default="chb01")  # 患者目录。
    parser.add_argument("--file")  # 指定一份 EDF。
    parser.add_argument("--input-root", type=Path, default=PROJECT_ROOT / "ECG_data/1.0.0")  # EDF 根目录。
    parser.add_argument("--output-root", type=Path, default=PROJECT_ROOT / "data")  # 特征根目录。
    parser.add_argument("--feature-method", choices=("method_stft", "legacy_band_power"), default="method_stft")  # 默认新方法。
    parser.add_argument("--window-seconds", type=float, default=60.0)  # 旧版窗长。
    parser.add_argument("--step-seconds", type=float, default=30.0)  # 旧版步长。
    parser.add_argument("--context-seconds", type=float, default=5.0)  # 旧版前缓冲。
    parser.add_argument("--notch-hz", type=float, default=60.0)  # 旧版陷波。
    parser.add_argument("--flatline-uv", type=float, default=0.5)  # 平线质量阈值。
    parser.add_argument("--peak-to-peak-uv", type=float, default=500.0)  # 幅值质量阈值。
    parser.add_argument("--ica-components", type=int, default=20)  # 旧版 ICA 成分数。
    parser.add_argument("--ica-exclude", type=int, nargs="*")  # 人工确认的成分序号。
    parser.add_argument("--ica-manifest", type=Path)  # 逐 EDF 人工审核清单。
    parser.add_argument("--replace-ica-with-raw", action="store_true")  # 显式覆盖旧 ICA 特征。
    args = parser.parse_args()  # 固定运行参数。
    if args.feature_method == "method_stft" and (args.ica_exclude is not None or args.ica_manifest):  # METHOD 不用 ICA。
        parser.error("METHOD STFT has no ICA; use --feature-method legacy_band_power")  # 指出兼容模式。
    if args.ica_exclude is not None and args.ica_manifest:  # 只接受一个人工来源。
        parser.error("use --ica-exclude or --ica-manifest")  # 防止互相覆盖。
    if args.ica_components < 2 or args.flatline_uv < 0 or args.peak_to_peak_uv <= 0:  # 基本参数校验。
        parser.error("invalid ICA component count or quality threshold")  # 提前退出。
    try:  # 运行前解析完整清单。
        manifest = load_ica_manifest(args.ica_manifest) if args.ica_manifest else None  # 可选清单。
    except (OSError, ValueError) as exc:  # 缺失或损坏的清单不应部分运行。
        parser.error(f"invalid ICA manifest: {exc}")  # 输出原因。
    patient_dir = args.input_root / args.patient  # 定位患者 EDF 目录。
    if args.file:  # 单文件模式。
        if Path(args.file).name != args.file or not args.file.lower().endswith(".edf"):  # 只允许文件名。
            parser.error("--file must be an EDF filename")  # 不接受跨目录路径。
        paths = [patient_dir / args.file]  # 只处理请求的 EDF。
    else:  # 默认处理该患者全部 EDF。
        paths = sorted(patient_dir.glob("*.edf"))  # 文件名排序便于核查。
    if not paths:  # 空输入不报告成功。
        parser.error(f"no EDF files found in {patient_dir}")  # 显示期望路径。
    if manifest is not None:  # ICA 清单需覆盖本次的全部非空 EDF。
        missing = [path.name for path in paths if path.stat().st_size and  # 零字节 EDF 无需审核。
                   f"{path.parent.name}/{path.name}" not in manifest]  # 查找缺失项。
        if missing:  # 有未审核 EDF 时停止。
            parser.error(f"ICA manifest missing {len(missing)} entries; first: {missing[0]}")  # 指出首个文件。
    failed = 0  # 累计单文件失败。
    for path in paths:  # EDF 独立处理。
        if not path.is_file() or path.stat().st_size == 0:  # 缺失或空文件。
            print(f"skip {path.name}: missing or empty EDF")  # 显示跳过原因。
            failed += bool(args.file)  # 显式请求空文件算失败。
            continue  # 继续其他 EDF。
        try:  # 单文件错误不影响后续记录。
            exclusions = manifest[f"{path.parent.name}/{path.name}"] if manifest is not None else args.ica_exclude  # 人工决定。
            feature, shape = process_edf(path, args.output_root, args.window_seconds, args.step_seconds,  # 处理 EDF。
                                         args.context_seconds, args.notch_hz, args.flatline_uv,  # 旧版参数。
                                         args.peak_to_peak_uv, exclusions, args.ica_components,  # ICA 参数。
                                         args.replace_ica_with_raw, args.feature_method)  # 处理模式。
            print(f"{path.name}: features {shape} -> {feature}")  # 报告输出路径。
        except (OSError, ValueError, RuntimeError) as exc:  # 收集单文件处理错误。
            print(f"failed {path.name}: {exc}")  # 定位失败。
            failed += 1  # 最终以非零状态退出。
    if failed:  # 批次结束后统一返回状态。
        raise SystemExit(1)  # 使自动化可识别失败。


if __name__ == "__main__":  # 直接运行脚本时进入命令行。
    main()  # 执行选定 EDF 的预处理。
