"""作用：先运行全部受试者内帧差分 ALIF SNN，再用各受试者内模型直接测试 CHB24，每轮打印敏感度与误报。

输入：父项目 ECG_data/1.0.0/{patient}/*.edf 与 data/features/{patient}/*_features.npz，本目录原 CNN 四个 CSV。
输出：models/method_snn_frame_delta_seed43/{patient}/{mode}/{split_protocol}/ 下的权重、历史、预测和指标；run_state.json 记录整次训练状态；logs/train_method_snn/ 集中保存带时间的终端日志；特征缓存写入 data/method_snn_cache/；chb24_transfer/ 保存各已训练模型直接测试 CHB24 的预测和指标。
"""

import argparse  # 提供患者、折号、路径和训练超参数。
from contextlib import contextmanager, redirect_stdout, redirect_stderr  # 同时记录终端标准输出和错误输出。
import csv  # 写出可审计的逐窗预测。
from datetime import datetime  # 记录每次运行及日志行的时间。
import gc  # 每折结束后回收数据集缓存形成的引用环。
from importlib.util import find_spec  # 在导入 PyTorch 前定位其安装目录。
import json  # 写出每折配置与评估指标。
import os  # 原子提交每轮训练状态。
import random  # 固定 Python 采样顺序。
import sys  # 仅在交互式终端启用动态进度条。
import tempfile  # 在目标目录内写临时检查点。
import time  # 记录每轮训练和验证耗时。
import traceback  # 将运行异常的堆栈同步保存到日志。
from pathlib import Path  # 默认路径相对项目根目录。
from zoneinfo import ZoneInfo  # 日志时间统一使用北京时间。

if __name__ == "__main__":  # 直接启动时先配置 MKL 所需的动态库搜索路径，模块导入不重启进程。
    torch_library = str(Path(find_spec("torch").origin).parent / "lib")  # 使用当前解释器实际安装的 PyTorch 动态库目录。
    library_paths = os.environ.get("LD_LIBRARY_PATH", "").split(os.pathsep)  # 保留终端原有的动态库目录。
    if torch_library not in library_paths:  # 仅在尚未配置时重启一次，让 Linux 加载器读取新路径。
        os.environ["LD_LIBRARY_PATH"] = os.pathsep.join([torch_library, *filter(None, library_paths)])  # 将 libtorch_cpu.so 所在目录放在搜索路径首位。
        os.execv(sys.executable, [sys.executable, *sys.argv])  # 沿用原解释器与全部训练参数，替换当前进程后继续启动。

import numpy as np  # 平衡训练类别和计算指标。
import torch  # SNN 训练与模型保存。
from torch import nn  # 交叉熵损失。
from torch.utils.data import DataLoader  # 分批加载 STFT。
from tqdm.auto import tqdm  # 患者、折和批次进度条。

from Function.method_snn_dataset import MethodFrameDeltaDataset, SampleGroup, discover_groups  # 沿用 CNN 的 CSV 分组，输入改为帧级 Delta。
from Function.method_snn_model import MethodFrameDeltaSNN  # 54 次帧变化驱动单支路 ALIF。
from Function.evaluation_metrics import window_metrics  # 复用项目现有 AUC 实现。

ROOT = Path(__file__).resolve().parents[1]  # 项目根目录。


def _log_time():  # 输出：带时区的北京时间，用于终端日志。
    return datetime.now(ZoneInfo("Asia/Shanghai"))  # 避免运行环境时区影响日志时间。


class _TerminalTee:  # 内存输入：终端流与日志句柄；输出：向两处同步写入的文本流。
    def __init__(self, terminal, log):  # 保存原终端流和本次日志句柄。
        self.terminal, self.log = terminal, log  # 两个流都由调用方管理。
        self.line_start = True  # 在日志每行开头记录时间。

    def write(self, text):  # 将打印和进度条文本同时写入终端与日志。
        self.terminal.write(text)  # 保留原终端输出。
        for fragment in text.splitlines(keepends=True):  # 兼容打印分块及进度条换行。
            if self.line_start:  # 每行只写一次时间。
                self.log.write(f"[{_log_time().isoformat(timespec='seconds')}] ")  # 保留北京时间及UTC偏移。
            self.log.write(fragment)  # 保存原输出文本。
            self.line_start = fragment.endswith(("\n", "\r"))  # 下次新行重新记录时间。
        self.log.flush()  # 运行中即可查看最新日志。
        return len(text)  # 遵循文本流写入返回值。

    def flush(self):  # 同步刷新两处输出。
        self.terminal.flush()  # 刷新终端。
        self.log.flush()  # 刷新日志。

    def isatty(self):  # 保留原终端的进度条显示方式。
        return self.terminal.isatty()  # 不改变交互终端判定。


@contextmanager  # 退出时恢复终端流并关闭日志。
def _terminal_log(path):  # 输入：日志路径；输出：追加终端文本的日志文件。
    with path.open("a", encoding="utf-8") as log:  # 每次运行追加，保留之前日志。
        with redirect_stdout(_TerminalTee(sys.stdout, log)), redirect_stderr(_TerminalTee(sys.stderr, log)):  # 同步记录两个输出流。
            try:  # 运行调用方的训练流程。
                yield  # 保持原训练行为。
            finally:  # 异常继续传播，先在日志保留原始堆栈。
                error_type, error, stack = sys.exc_info()  # 获取退出时已有的异常信息。
                if error_type is not None:  # 正常结束无需写异常堆栈。
                    for line in "".join(traceback.format_exception(error_type, error, stack)).splitlines(keepends=True):  # 将原始异常展开为日志行。
                        log.write(f"[{_log_time().isoformat(timespec='seconds')}] {line}")  # 异常每行同样保留时间，原异常继续传播。


def _split(groups_positive, groups_negative, mode, fold):  # 按完整发作与 EDF 分组划分。
    count = len(groups_positive)  # 发作组数。
    if count < 2:  # 至少要有训练和测试发作。
        raise ValueError("at least two complete seizure groups are required")  # 小样本无法评估。
    if mode == "cv":  # 留一发作交叉验证。
        if fold < 0 or fold >= count:  # 折号从 0 开始。
            raise ValueError(f"fold must be between 0 and {count - 1}")  # 避免静默错折。
        test_ids = {fold}  # 仅当前发作做测试。
    else:  # 对应原源码末尾 35% 发作留出。
        held = max(1, int(0.35 * count))  # 修正原源码少量发作时 K=0 的错误。
        test_ids = set(range(count - held, count))  # 选择末尾完整发作组。
    if len(groups_negative) < 2:  # 训练和测试至少各需要一份阴性 EDF。
        raise ValueError("at least two negative EDF groups are required")  # 不跨组借用窗口。
    if mode == "cv":  # 测试每折至少有一份阴性 EDF。
        negative_parts = (np.array_split(np.arange(len(groups_negative)), count)  # EDF 足够时按块分配。
                          if len(groups_negative) >= count else  # EDF 少于发作时允许跨折复用测试 EDF。
                          [np.asarray([index % len(groups_negative)]) for index in range(count)])  # 同折仍隔离。
        test_negative = {int(index) for event_id in test_ids for index in negative_parts[event_id]}  # 本折测试 EDF。
    else:  # 末尾留出时保留部分阴性 EDF 供训练。
        held_negative = min(len(groups_negative) - 1, max(1, int(0.35 * len(groups_negative))))  # 至少一份且不取尽。
        test_negative = set(range(len(groups_negative) - held_negative, len(groups_negative)))  # 最后几份 EDF。
    remaining_positive = [index for index in range(count) if index not in test_ids]  # 剩余发作组。
    validation_id = remaining_positive[-1] if len(remaining_positive) >= 2 else None  # 有足够组时独立验证。
    train_positive = [groups_positive[index] for index in remaining_positive if index != validation_id]  # 发作组不交叉。
    val_positive = [groups_positive[validation_id]] if validation_id is not None else []  # 整组验证。
    test_positive = [groups_positive[index] for index in sorted(test_ids)]  # 保持时间顺序。
    remaining_negative = [index for index in range(len(groups_negative)) if index not in test_negative]  # 训练候选 EDF。
    val_negative = {remaining_negative[-1]} if validation_id is not None and len(remaining_negative) >= 2 else set()  # 单独 EDF 验证。
    train_negative = [groups_negative[index] for index in remaining_negative if index not in val_negative]  # 训练 EDF。
    validation_negative = [groups_negative[index] for index in sorted(val_negative)]  # 验证 EDF。
    test_negative_groups = [groups_negative[index] for index in sorted(test_negative)]  # 测试 EDF。
    return train_positive, train_negative, val_positive, validation_negative, test_positive, test_negative_groups  # 六份分组。


def _cnn_split(groups_positive, groups_negative, fold):  # 对齐原 CNN 的 CV 窗口切分，包括其同 EDF 交叉行为。
    count = len(groups_positive)  # 每个发作作为一个测试折。
    if count < 2 or not 0 <= fold < count:  # 拒绝无法评估的折。
        raise ValueError("CNN comparison requires at least two events and a valid CV fold")  # 错折直接报错。
    negative = [ref for group in groups_negative for ref in group.windows]  # 按 CSV 顺序展平阴性 EDF。
    fold_size = round(len(negative) / count)  # 原 CNN 使用 Python round。
    lower, upper = fold * fold_size, (fold + 1) * fold_size  # 测试阴性窗口边界。
    test_negative = negative[lower:upper]  # 该折连续阴性窗口。
    if fold == 0:  # 原 CNN 在第一折额外跳过测试区间后的一个阴性窗。
        train_negative = negative[upper + 1:]  # 保留源码切片规则。
    elif fold < count - 1:  # 中间折也跳过测试区间后的一个窗口。
        train_negative = negative[:lower] + negative[upper + 1:]  # 保留源码切片规则。
    else:  # 最后一折仅使用之前的阴性窗口。
        train_negative = negative[:lower]  # 保留源码切片规则。
    train_positive = [ref for index, group in enumerate(groups_positive) if index != fold for ref in group.windows]  # 扩增阳性参与训练。
    factor = len(train_negative) // len(train_positive)  # 原 CNN 的阴性欠采样倍数。
    if factor > 1:  # 阴性比阳性多两倍以上时按步长采样。
        train_negative = train_negative[::factor]  # 不随机采样。
    elif factor == 1:  # 约一比一时截断阴性。
        train_negative = train_negative[:len(train_positive)]  # 与源码一致。
    positive_cut = int(len(train_positive) * 0.75)  # 原 CNN 按每类自身长度切分。
    negative_cut = int(len(train_negative) * 0.75)  # 阴性类别独立切分。
    validation_positive = train_positive[positive_cut:]  # 保留阳性原始顺序。
    validation_negative = train_negative[negative_cut:]  # 保留阴性原始顺序。
    validation_size = (len(validation_positive) + len(validation_negative)) // 4 * 4  # 原 CNN 验证截断到四的倍数。
    if validation_size < len(validation_positive):  # 截断落在阳性末端时。
        validation_positive, validation_negative = validation_positive[:validation_size], []  # 保留类别顺序。
    else:  # 通常只从阴性末尾截断。
        validation_negative = validation_negative[:validation_size - len(validation_positive)]  # 精确匹配原实现。
    test_positive = groups_positive[fold].windows[:groups_positive[fold].regular_count]  # 测试去掉阳性扩增窗。
    def group(name, label, refs):  # 用现有六组接口承载窗口切分。
        return [SampleGroup(name, label, refs, regular_count=len(refs) if label else 0)] if refs else []  # 测试阳性保留全部非扩增窗。
    return (group("cnn_train_positive", 1, train_positive[:positive_cut]),  # 训练阳性。
            group("cnn_train_negative", 0, train_negative[:negative_cut]),  # 训练阴性。
            group("cnn_validation_positive", 1, validation_positive),  # 验证阳性。
            group("cnn_validation_negative", 0, validation_negative),  # 验证阴性。
            group(groups_positive[fold].name, 1, test_positive),  # 测试阳性。
            group("cnn_test_negative", 0, test_negative))  # 测试阴性。


def _samples(positive, negative, test=False):  # 从组转换成轻量引用与标签。
    positives = [ref for group in positive for ref in  # 按发作组顺序连接。
                 (group.windows[:group.regular_count] if test else group.windows)]  # 测试排除扩增窗。
    negatives = [ref for group in negative for ref in group.windows]  # 阴性 EDF 全部保留。
    return positives + negatives, [1] * len(positives) + [0] * len(negatives)  # 二分类标签。


def _score(model, dataset, batch_size, max_samples=None):  # 推理并收集阳性概率。
    model.eval()  # 固定训练状态。
    labels, probabilities = [], []  # 保存逐窗结果。
    indices = list(range(len(dataset)))  # 默认评估全体窗口。
    if max_samples is not None:  # 冒烟运行时每类取少量窗口。
        chosen = [index for target in (1, 0) for index in  # 逐类保留相同数量。
                  [item for item in indices if dataset.labels[item] == target][:max_samples]]  # 不会只抽到阳性。
        indices = chosen  # 记录限制后的索引。
    loader = DataLoader(torch.utils.data.Subset(dataset, indices), batch_size=batch_size, shuffle=False)  # 稳定预测顺序。
    with torch.no_grad():  # 推理无需梯度。
        for images, target in tqdm(loader, desc="Test batches", unit="batch", position=2, leave=False,  # 显示推理进度。
                                   disable=not sys.stderr.isatty()):  # 日志重定向时不写控制字符。
            logits = model(images.float())  # ALIF 前向。
            probabilities.extend(torch.softmax(logits, dim=1)[:, 1].tolist())  # 阳性类别概率。
            labels.extend(target.tolist())  # 对应真值。
    return indices, labels, probabilities  # CSV 需要原索引。


def _metrics(labels, probabilities, cnn_comparison=False):  # 仅双类别齐全时计算排序指标。
    if len(set(labels)) < 2:  # AUC 对单类别无定义。
        return {"auc_roc": None, "auc_pr": None}  # JSON 明确缺失。
    metrics = window_metrics(labels, probabilities)  # 项目原有的 AP 与 ROC 定义。
    if cnn_comparison:  # 原 CNN 将梯形 PR AUC 和阶梯式 AP 分开输出。
        truth, scores = np.asarray(labels), np.asarray(probabilities)  # 排序前转换为数组。
        order = np.argsort(-scores, kind="stable")  # 分数降序，平分保持稳定。
        ranked, sorted_scores = truth[order], scores[order]  # 同步排序标签和概率。
        boundaries = np.r_[np.flatnonzero(np.diff(sorted_scores) != 0) + 1, len(scores)]  # 相同概率共享一个阈值。
        true_positives = np.cumsum(ranked)[boundaries - 1]  # 每个阈值的累计阳性。
        recall = np.r_[0.0, true_positives / truth.sum()]  # sklearn 曲线含 recall=0 端点。
        precision = np.r_[1.0, true_positives / boundaries]  # sklearn 曲线含 precision=1 端点。
        metrics["average_precision"] = metrics["auc_pr"]  # 项目原有阶梯积分即 sklearn AP。
        metrics["auc_pr"] = float(np.trapezoid(precision, recall))  # 与 CNN 的 auc(PR) 梯形积分一致。
        metrics["samples"] = len(labels)  # 与 CNN 测试 JSON 的字段一致。
        metrics["positive"] = int(truth.sum())  # 真实阳性数。
        metrics["negative"] = int(len(truth) - truth.sum())  # 真实阴性数。
        metrics["threshold"] = 0.5  # 项目 window_metrics 的默认分类阈值。
        metrics["accuracy"] = (metrics["tp"] + metrics["tn"]) / len(labels)  # 总正确率。
        metrics["specificity"] = metrics["tn"] / (metrics["tn"] + metrics["fp"])  # 阴性识别率。
    return metrics  # 返回固定 0.5 阈值下的混淆矩阵和排序指标。


def _epoch_metrics(labels, probabilities, cnn_comparison=False):  # 汇总训练或验证逐窗分类表现。
    metrics = _metrics(labels, probabilities, cnn_comparison) if len(set(labels)) == 2 else window_metrics(labels, probabilities)  # 对照模式采用 CNN 的 PR 积分。
    tp, fp, fn, tn = (metrics[name] for name in ("tp", "fp", "fn", "tn"))  # 读取混淆矩阵。
    total = tp + fp + fn + tn  # 当前轮实际处理的样本数。
    metrics["auc_pr"] = metrics["auc_pr"] if np.isfinite(metrics["auc_pr"]) else None  # 单类别时 AUC 无定义。
    metrics["auc_roc"] = metrics["auc_roc"] if np.isfinite(metrics["auc_roc"]) else None  # JSON 使用 null 表示无定义。
    metrics["accuracy"] = (tp + tn) / total if total else None  # 总体正确率。
    metrics["specificity"] = tn / (tn + fp) if tn + fp else None  # 阴性识别率。
    metrics["negative_predictive_value"] = tn / (tn + fn) if tn + fn else None  # 阴性预测值。
    metrics["balanced_accuracy"] = ((metrics["recall"] + metrics["specificity"]) / 2  # 两类召回率的平均值。
                                    if tp + fn and tn + fp else None)  # 缺一类时不计算。
    metrics["samples"] = total  # 实际已评估窗口数。
    metrics["positive_samples"] = tp + fn  # 真实阳性窗口数。
    metrics["predicted_positive"] = tp + fp  # 阈值判定阳性窗口数。
    metrics["sensitivity"] = tp / (tp + fn) if tp + fn else None  # 敏感度为阳性窗口召回率。
    metrics["false_positives"] = fp  # 误报的阴性窗口数。
    metrics["false_positive_rate"] = fp / (fp + tn) if fp + tn else None  # 阴性窗口误报比例。
    metrics["negative_hours"] = (fp + tn) * 28 / 3600  # 非重叠阴性窗的累计观测小时数。
    metrics["window_false_positives_per_hour"] = fp / metrics["negative_hours"] if fp + tn else None  # 每小时误报窗口数，不合并报警事件。
    return metrics  # 返回原分类指标与明确口径的敏感度和误报。


def _metric_text(value):  # 把数值显示为适合终端阅读的短文本。
    return "N/A" if value is None else f"{value:.4f}"  # 缺失 AUC 不显示 Python 的 None。


def _print_epoch(patient, fold, total_epochs, row):  # 逐行输出一轮的训练和验证指标。
    print(f"[epoch] {patient} fold {fold + 1} "  # 第一行定位患者和折号。
          f"{row['epoch']}/{total_epochs}  time={row['epoch_seconds']:.1f}s  "  # 显示当前轮次和耗时。
          f"lr={row['learning_rate']:.6g}", flush=True)  # 显示当前学习率。
    for name, loss_key, metric_key in (("train", "train_loss", "train_metrics"),  # 训练阶段。
                                       ("validation", "val_loss", "validation_metrics")):  # 验证阶段。
        metrics = row[metric_key]  # 获取该阶段已经计算好的完整指标。
        if metrics is None:  # 受限运行或无独立验证集。
            print(f"  {name}: N/A", flush=True)  # 明确没有结果。
            continue  # 处理下一个阶段。
        print(f"  [敏感度与误报] {name}: sensitivity={_metric_text(metrics['sensitivity'])}  "  # 当前阶段敏感度。
              f"误报数={metrics['false_positives']}  FPR={_metric_text(metrics['false_positive_rate'])}  "  # 窗口误报计数与比例。
              f"窗口误报/小时={_metric_text(metrics['window_false_positives_per_hour'])}", flush=True)  # 明确每小时口径。
        print(f"  {name}: loss={_metric_text(row[loss_key])}  "  # 损失和正确率独占一行。
              f"accuracy={_metric_text(metrics['accuracy'])}  "  # 总体正确率。
              f"balanced={_metric_text(metrics['balanced_accuracy'])}", flush=True)  # 类别平衡正确率。
        print(f"    precision={_metric_text(metrics['precision'])}  "  # 阳性预测精确率。
              f"recall={_metric_text(metrics['recall'])}  "  # 阳性检出率。
              f"F1={_metric_text(metrics['f1'])}", flush=True)  # 两者调和平均。
        print(f"    specificity={_metric_text(metrics['specificity'])}  "  # 阴性识别率。
              f"NPV={_metric_text(metrics['negative_predictive_value'])}", flush=True)  # 阴性预测值。
        print(f"    AUC-PR={_metric_text(metrics['auc_pr'])}  "  # 精确率召回率曲线下面积。
              f"AUC-ROC={_metric_text(metrics['auc_roc'])}", flush=True)  # ROC 曲线下面积。
        print(f"    TP={metrics['tp']}  FP={metrics['fp']}  "  # 混淆矩阵第一行。
              f"FN={metrics['fn']}  TN={metrics['tn']}", flush=True)  # 混淆矩阵第二行。
        print(f"    samples={metrics['samples']}  positive={metrics['positive_samples']}  "  # 样本规模。
              f"predicted_positive={metrics['predicted_positive']}", flush=True)  # 预测阳性数。
    print(f"  best_val_loss={_metric_text(row['best_val_loss'])}  "  # 早停参考值。
          f"epochs_without_improvement={row['epochs_without_improvement']}", flush=True)  # 早停等待轮数。


def _run_config(args, patient, fold, split, channels, overlap):  # 验证续训使用相同的数据划分和超参数。
    return {"patient": patient, "fold": fold + 1, "mode": args.mode, "split_protocol": args.split_protocol, "seed": args.seed,  # 折与随机种子。
            "batch_size": args.batch_size, "learning_rate": args.learning_rate, "hidden": args.hidden,  # 模型参数。
            "patience": args.patience, "channels": list(channels), "ictal_ovl": overlap,  # 早停、导联与扩增步长。
            "encoding": "stft_frame_delta", "delta_threshold": args.delta_threshold,  # 防止复用旧 STFT 检查点。
            "max_train_batches": args.max_train_batches, "max_test_per_class": args.max_test_per_class,  # 冒烟限制。
            "raw_root": str(args.raw_root.resolve()), "feature_root": str(args.feature_root.resolve()),  # 数据来源目录。
            "source_root": str(args.source_root.resolve()),  # 原仓库标注来源。
            "train_events": [group.name for group in split[0]],  # 训练发作来源。
            "validation_events": [group.name for group in split[2]],  # 验证发作来源。
            "test_events": [group.name for group in split[4]],  # 测试发作来源。
            "train_negative_edfs": [group.name for group in split[1]],  # 训练阴性来源。
            "validation_negative_edfs": [group.name for group in split[3]],  # 验证阴性来源。
            "test_negative_edfs": [group.name for group in split[5]]}  # 测试阴性来源。


def _save_checkpoint(path, payload):  # 仅在完整写入后替换上一轮检查点。
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".pth", delete=False) as handle:  # 临时文件与目标同盘。
        temporary = Path(handle.name)  # 保留临时路径供异常时清理。
        try:  # 写入过程被中断时保留上一轮已完成状态。
            torch.save(payload, handle)  # 保存模型、优化器、最佳权重与随机状态。
        except BaseException:  # 包括 KeyboardInterrupt。
            temporary.unlink(missing_ok=True)  # 只删除本次未提交的临时文件。
            raise  # 原异常继续交给调用方。
    os.replace(temporary, path)  # 原子替换检查点。


def _save_history(path, patient, fold, history):  # 每轮将人可读的指标文件原子更新。
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, suffix=".json",  # 与目标同目录。
                                     delete=False) as handle:  # 完整写入后才提交。
        temporary = Path(handle.name)  # 保存临时文件路径。
        try:  # 写入失败时保留上一轮历史。
            json.dump({"patient": patient, "fold": fold + 1, "history": history}, handle,  # 逐轮指标。
                      indent=2, ensure_ascii=False)  # 方便直接阅读。
        except BaseException:  # 中断时不破坏旧文件。
            temporary.unlink(missing_ok=True)  # 只清理未完成的临时文件。
            raise  # 保留真实异常。
    os.replace(temporary, path)  # 原子发布最新逐轮历史。


def run_fold(args, patient, fold):  # 单患者单折端到端运行。
    positive, negative, channels, overlap = discover_groups(  # 直接读原仓库 CSV。
        patient, args.feature_root, args.raw_root, args.source_root, args.cache_root)  # 保留 METHOD 导联与 CNN 分组。
    split = _cnn_split(positive, negative, fold) if args.split_protocol == "cnn" else _split(positive, negative, args.mode, fold)  # 按所选协议划分。
    train_refs, train_labels = _samples(split[0], split[1])  # 训练含阳性扩增窗口。
    val_refs, val_labels = _samples(split[2], split[3])  # 验证也可含扩增但组独立。
    test_refs, test_labels = _samples(split[4], split[5], test=True)  # 测试只保留不重叠阳性。
    if not train_refs or not test_refs or len(set(train_labels)) < 2 or len(set(test_labels)) < 2:  # 两类都必须可用。
        raise ValueError(f"insufficient train or test data for {patient} fold {fold + 1}")  # 不伪造指标。
    rng = np.random.default_rng(args.seed + fold)  # 可重现的训练阴性欠采样。
    pos_indices = np.flatnonzero(np.asarray(train_labels) == 1)  # 全部阳性训练窗。
    neg_indices = np.flatnonzero(np.asarray(train_labels) == 0)  # 全部阴性训练窗。
    if args.split_protocol != "cnn" and len(neg_indices) > len(pos_indices):  # CNN 对照已按原源码完成确定性欠采样。
        kept = np.sort(np.r_[pos_indices, rng.choice(neg_indices, len(pos_indices), replace=False)])  # 不重复抽取。
        train_refs = [train_refs[index] for index in kept]  # 同时调整引用。
        train_labels = [train_labels[index] for index in kept]  # 同时调整标签。
    train = MethodFrameDeltaDataset(train_refs, train_labels, channels, overlap, args.delta_threshold)  # 同窗相邻帧事件。
    validation = MethodFrameDeltaDataset(val_refs, val_labels, channels, overlap, args.delta_threshold) if val_refs else None  # 独立验证。
    test = MethodFrameDeltaDataset(test_refs, test_labels, channels, overlap, args.delta_threshold)  # 测试无阳性扩增。
    output = args.output_dir / patient / args.mode / args.split_protocol  # 协议隔离检查点与指标。
    output.mkdir(parents=True, exist_ok=True)  # 检查点在开始训练前就需要目录。
    prefix = output / f"fold_{fold + 1:02d}"  # 每折独立文件名。
    checkpoint = prefix.with_name(prefix.name + "_checkpoint.pth")  # 每轮完成后保存的续训状态。
    history_path = prefix.with_name(prefix.name + "_history.json")  # 训练中即可读取的逐轮指标。
    metrics_path = prefix.with_suffix(".json")  # 完整测试后才写入的指标。
    weights_path = prefix.with_suffix(".pth")  # 完整测试后才写入的模型。
    config = _run_config(args, patient, fold, split, channels, overlap)  # 明确续训参数契约。
    config.update({"train_samples": len(train), "validation_samples": len(val_refs),  # 识别特征文件数或划分变化。
                   "test_samples": len(test)})  # 防止在样本规模已变时复用旧权重。
    completed = metrics_path.is_file() and weights_path.is_file()  # 指标和最终权重均存在时该折已完成。
    fold_key = f"{patient}/{args.mode}/{args.split_protocol}/{fold + 1}"  # 区分本次任务内的每一折。
    if args.resume and fold_key in getattr(args, "_run_state", {}).get("completed_folds", []) and completed:  # 只复用本次任务在中断前已完成的折。
        result = json.loads(metrics_path.read_text(encoding="utf-8"))  # 读取既有结果。
        if (result.get("training_config") == config and result.get("requested_epochs") == args.epochs  # 完整配置相同。
                and result.get("limited_run") == bool(args.max_train_batches or args.max_test_per_class)):  # 冒烟和正式实验不能混用。
            print(f"[resume] {patient} fold {fold + 1}: completed, using {metrics_path}", flush=True)  # 跳过重复训练。
            return result  # 保留原有评估结果。
    if completed or not args.resume:  # 完整训练后的新运行或显式重训，从第一轮重新开始。
        for previous in (metrics_path, weights_path, checkpoint, history_path):  # 清理本折旧状态，避免中断后误认旧结果为本次完成。
            previous.unlink(missing_ok=True)  # 特征缓存和其他折不受影响。
        print(f"[restart] {patient} fold {fold + 1}: starting a new training", flush=True)  # 日志注明重新训练。
    print(f"[fold] {patient} {args.mode} {fold + 1}: train={len(train)} validation={len(val_refs)} test={len(test)} "  # 在任何大型缓存读取前告知任务规模。
          f"events={len(split[0])}/{len(split[2])}/{len(split[4])}", flush=True)  # 分别是训练/验证/测试发作组数。
    model = MethodFrameDeltaSNN(len(channels), hidden=args.hidden)  # 只用窗口内帧差分事件。
    optimizer = torch.optim.Adam((parameter for parameter in model.parameters() if parameter.requires_grad),  # 只更新可训练参数。
                                 lr=args.learning_rate)  # 原源码使用 Adam。
    criterion = nn.CrossEntropyLoss()  # 二分类 logits 损失。
    best_loss, best_state, stale = float("inf"), None, 0  # 仅有验证组时做早停。
    history = []  # 记录逐轮损失。
    start_epoch = 0  # 默认从第一轮训练。
    if args.resume and checkpoint.is_file():  # 中断过的折从上一完整轮继续。
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)  # 检查点包含随机状态等非张量字段。
        if saved["training_config"] != config:  # 数据或模型设置已变化。
            raise ValueError(f"checkpoint settings differ: {checkpoint}; use --no-resume to restart")  # 避免错误续训。
        if saved["limited_run"] != bool(args.max_train_batches or args.max_test_per_class):  # 冒烟不可续成正式实验。
            raise ValueError(f"checkpoint run type differs: {checkpoint}; use --no-resume to restart")  # 保持指标可信。
        model.load_state_dict(saved["model_state"])  # 恢复本折最近完整轮的权重。
        optimizer.load_state_dict(saved["optimizer_state"])  # 恢复 Adam 动量。
        best_loss, best_state, stale = saved["best_loss"], saved["best_state"], saved["stale"]  # 恢复早停。
        history = saved["history"]  # 恢复此前损失曲线。
        _save_history(history_path, patient, fold, history)  # 如果上次在写历史前中断，先与检查点对齐。
        start_epoch = int(saved["completed_epochs"])  # 下一轮从此处开始。
        if args.epochs < start_epoch:  # 不能把训练更多轮的权重当作更短实验。
            raise ValueError(f"checkpoint already has {start_epoch} epochs: {checkpoint}; use --no-resume to restart")  # 防止误标。
        torch.set_rng_state(saved["torch_rng_state"])  # 恢复 DataLoader 洗牌顺序。
        np.random.set_state(saved["numpy_rng_state"])  # 恢复 NumPy 随机序列。
        random.setstate(saved["python_rng_state"])  # 恢复 Python 随机序列。
        print(f"[resume] {patient} fold {fold + 1}: continuing at epoch {start_epoch + 1}/{args.epochs}", flush=True)  # 显示续训位置。
        if stale >= args.patience:  # 上轮已触发早停，但可能在评估前中断。
            start_epoch = args.epochs  # 直接使用保存的最佳验证权重做测试。
    for epoch in range(start_epoch, args.epochs):  # 训练剩余轮次。
        epoch_started = time.perf_counter()  # 记录该轮完整耗时。
        model.train()  # 开启训练模式。
        total_loss, count = 0.0, 0  # 累计窗口加权损失。
        train_epoch_labels, train_epoch_probabilities = [], []  # 记录训练时各批次的在线预测。
        loader = DataLoader(train, batch_size=args.batch_size, shuffle=True, num_workers=0)  # 默认单进程避免缓存写入竞态。
        print(f"[train] {patient} fold {fold + 1} epoch {epoch + 1}/{args.epochs}: "  # 首批读取前给出进度。
              f"{min(len(loader), args.max_train_batches) if args.max_train_batches else len(loader)} batches", flush=True)  # 可能受冒烟参数限制。
        batch_limit = min(len(loader), args.max_train_batches) if args.max_train_batches else len(loader)  # 冒烟模式的真实批次数。
        batch_iterator = iter(loader)  # 显式限制迭代，避免额外读取下一批。
        for batch_index in tqdm(range(batch_limit), desc=f"Train {patient} F{fold + 1} E{epoch + 1}/{args.epochs}",  # 显示当前轮次的批次进度。
                                unit="batch", position=2, leave=False, disable=not sys.stderr.isatty()):  # 非终端仍有文字日志。
            images, labels = next(batch_iterator)  # 只读取真正训练的批次。
            optimizer.zero_grad()  # 清除上一批梯度。
            logits = model(images.float())  # 54 次相邻 STFT 帧变化进入 ALIF。
            loss = criterion(logits, labels.long())  # 计算两类交叉熵。
            if not torch.isfinite(loss):  # 阻止非有限权重写入。
                raise ValueError(f"non-finite loss at epoch {epoch + 1}")  # 指明轮次。
            train_epoch_labels.extend(labels.tolist())  # 保存当前批真实标签。
            train_epoch_probabilities.extend(torch.softmax(logits.detach(), dim=1)[:, 1].tolist())  # 保存更新权重前的阳性概率。
            loss.backward()  # 穿过输入投影与分类读出。
            for parameter in model.parameters():  # 检查所有训练梯度。
                if parameter.grad is not None:  # 冻结参数无梯度。
                    torch.nan_to_num_(parameter.grad, nan=0.0, posinf=1.0, neginf=-1.0)  # 与现有 ALIF 训练保护一致。
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # 限制异常大梯度。
            optimizer.step()  # 更新可训练权重。
            total_loss += loss.detach().item() * len(labels)  # 加权累计且不持有计算图。
            count += len(labels)  # 已训练窗口数。
            if not sys.stderr.isatty() and ((batch_index + 1) % 10 == 0 or batch_index + 1 == batch_limit):  # 非交互日志保留批次进度。
                print(f"[train] {patient} fold {fold + 1} epoch {epoch + 1}: "  # 给出批次位置。
                      f"batch {batch_index + 1}/{batch_limit}, samples={count}", flush=True)  # 可判断训练是否前进。
        if count == 0:  # 限制批次数设置不合理。
            raise ValueError("no training batches were run")  # 防止空模型评估。
        row = {"epoch": epoch + 1, "train_loss": total_loss / count, "train_samples_seen": count,  # 轮次和在线损失。
               "train_metrics": _epoch_metrics(train_epoch_labels, train_epoch_probabilities, args.split_protocol == "cnn"),  # 训练时在线分类指标。
               "learning_rate": optimizer.param_groups[0]["lr"], "val_loss": None,  # 当前学习率和可选验证损失。
               "validation_metrics": None}  # 没有验证或受限冒烟训练时明确写 null。
        if validation is not None and not args.max_train_batches:  # 完整训练时评估独立验证组。
            model.eval()  # 暂停训练状态。
            print(f"[validation] {patient} fold {fold + 1} epoch {epoch + 1}: "  # 验证可能需要首次创建新阳性缓存。
                  f"{len(validation)} windows", flush=True)  # 显示即将评估的窗口数。
            val_loss, val_count = 0.0, 0  # 累计验证损失。
            val_epoch_labels, val_epoch_probabilities = [], []  # 保存轮末模型的验证预测。
            with torch.no_grad():  # 不保存验证梯度。
                val_loader = DataLoader(validation, batch_size=args.batch_size)  # 验证批次顺序固定。
                for images, labels in tqdm(val_loader, desc="Validation batches", unit="batch", position=2,  # 显示验证进度。
                                           leave=False, disable=not sys.stderr.isatty()):  # 日志文件保持整洁。
                    logits = model(images.float())  # 轮末模型的验证预测。
                    val_loss += criterion(logits, labels.long()).item() * len(labels)  # 批次损失。
                    val_count += len(labels)  # 窗口计数。
                    val_epoch_labels.extend(labels.tolist())  # 验证标签。
                    val_epoch_probabilities.extend(torch.softmax(logits, dim=1)[:, 1].tolist())  # 阳性概率。
            row["val_loss"] = val_loss / val_count  # 保存验证损失。
            row["validation_metrics"] = _epoch_metrics(val_epoch_labels, val_epoch_probabilities, args.split_protocol == "cnn")  # 完整验证指标。
            if len(set(val_labels)) == 2 and row["val_loss"] < best_loss:  # 双类别验证集才用于早停选权重。
                best_loss, stale = row["val_loss"], 0  # 重置早停计数。
                best_state = {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}  # 保存内存副本。
            elif len(set(val_labels)) == 2:  # 双类别验证损失无改善。
                stale += 1  # 累计耐心值。
        row["best_val_loss"] = best_loss if np.isfinite(best_loss) else None  # 当前最佳验证损失。
        row["epochs_without_improvement"] = stale  # 距离早停的无改善轮数。
        row["epoch_seconds"] = round(time.perf_counter() - epoch_started, 2)  # 训练和验证耗时。
        history.append(row)  # 保留每轮数值。
        _save_checkpoint(checkpoint, {"training_config": config,  # 校验折和数据来源。
                                      "limited_run": bool(args.max_train_batches or args.max_test_per_class),  # 运行类别。
                                      "completed_epochs": epoch + 1, "model_state": model.state_dict(),  # 最近完整轮。
                                      "optimizer_state": optimizer.state_dict(),  # Adam 续训状态。
                                      "best_loss": best_loss, "best_state": best_state, "stale": stale,  # 验证最佳状态。
                                      "history": history, "torch_rng_state": torch.get_rng_state(),  # 数据顺序。
                                      "numpy_rng_state": np.random.get_state(), "python_rng_state": random.getstate()})  # 其它随机序列。
        _save_history(history_path, patient, fold, history)  # 中断前也能直接查看逐轮指标。
        _print_epoch(patient, fold, args.epochs, row)  # 持久化后按阶段分行打印全部指标。
        if stale >= args.patience:  # 达到用户设置的早停阈值。
            break  # 结束本折训练。
    if best_state is not None:  # 使用验证最佳权重。
        model.load_state_dict(best_state)  # 测试只在选定权重上运行。
    print(f"[test] {patient} fold {fold + 1}: evaluating {len(test)} windows", flush=True)  # 测试也可能首次生成缓存。
    selected, labels, probabilities = _score(model, test, args.batch_size, args.max_test_per_class)  # 逐窗测试。
    predictions = prefix.with_name(prefix.name + "_predictions.csv")  # 逐窗结果路径。
    with predictions.open("w", newline="", encoding="utf-8") as handle:  # 写出来源与概率。
        writer = csv.writer(handle)  # 结构化 CSV 输出。
        writer.writerow(("source", "window_start_seconds", "window_end_seconds", "label", "probability"))  # 表头。
        for index, label, probability in zip(selected, labels, probabilities):  # 按测试集原顺序。
            ref = test.refs[index]  # 找到原始 EDF 或阳性缓存。
            writer.writerow((ref.event.filename if ref.event else ref.path.stem, ref.start, ref.end, label, probability))  # 可追溯行。
    training_sources = {ref.path for ref in train_refs}  # 检查真实训练来源文件。
    validation_sources = {ref.path for ref in val_refs}  # 检查真实验证来源文件。
    test_sources = {ref.path for ref in test_refs}  # 检查真实测试来源文件。
    shared_sources = sorted(str(path) for path in test_sources & (training_sources | validation_sources))  # 记录同源文件交叉。
    result = {"patient": patient, "mode": args.mode, "split_protocol": args.split_protocol,  # 明确是否复现 CNN 的窗口切分。
              "same_edf_cross_split": bool(shared_sources), "shared_test_sources": shared_sources,  # 具体交叉来源可审计。
              "encoding": "stft_frame_delta", "fold": fold + 1,  # 对照口径和模型编码。
              "train_events": [group.name for group in split[0]], "validation_events": [group.name for group in split[2]],  # 发作组。
              "test_events": [group.name for group in split[4]], "test_negative_edfs": [group.name for group in split[5]],  # 测试来源。
              "channels": list(channels), "ictal_ovl": overlap, "train_samples": len(train),  # 数据规模。
              "validation_samples": len(val_refs),  # 与 CNN 报告字段对齐。
              "test_samples": len(labels), "test_positive": int(sum(labels)), "history": history,  # 实际评估规模。
              "metrics": _epoch_metrics(labels, probabilities, args.split_protocol == "cnn"), "predictions_file": str(predictions),  # 性能与输出。
              "limited_run": bool(args.max_train_batches or args.max_test_per_class),  # 防止把冒烟指标当正式结果。
              "training_config": config, "requested_epochs": args.epochs}  # 供重跑时验证结果是否可复用。
    torch.save({"state_dict": model.state_dict(), "channels": channels, "hidden": args.hidden,  # 复现模型结构。
                "result": result}, weights_path)  # 保存模型权重。
    metrics_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")  # 保存元数据。
    print(f"[test metrics] {patient} fold {fold + 1}: {json.dumps(result['metrics'], ensure_ascii=False)}", flush=True)  # 终端直接展示测试指标。
    return result  # 供调用方汇总。


def main():  # 命令行运行入口。
    parser = argparse.ArgumentParser(description=__doc__)  # 展示作用与路径。
    parser.add_argument("--workflow", choices=("within-then-chb24", "within", "chb24"), default="within-then-chb24")  # 默认受试者内全部结束后直接用各模型测试 CHB24。
    parser.add_argument("--patient", default="ALL", help="chbXX or ALL (default: ALL)")  # 默认处理全部患者。
    parser.add_argument("--mode", choices=("cv", "test"), default="cv")  # 留一发作或末尾留出。
    parser.add_argument("--split-protocol", choices=("strict", "cnn"), default="cnn")  # CNN 对照复现原窗口切分。
    parser.add_argument("--fold", type=int, help="1-based CV fold; default all folds")  # 单折调试。
    parser.add_argument("--raw-root", type=Path, default=ROOT.parent / "ECG_data/1.0.0")  # EDF 根目录。
    parser.add_argument("--feature-root", type=Path, default=ROOT.parent / "data/features")  # 已有 METHOD 特征。
    parser.add_argument("--source-root", type=Path, default=ROOT / "seizure-prediction-CNN-main")  # 原仓库 CSV。
    parser.add_argument("--cache-root", type=Path, default=ROOT / "data/method_snn_cache")  # 精确阳性缓存。
    parser.add_argument("--output-dir", type=Path, default=ROOT / "models/method_snn_frame_delta_seed43")  # 单独保存种子 43，保留已有种子 42 结果。
    parser.add_argument("--epochs", type=int, default=50)  # 与原 CV 上限一致。
    parser.add_argument("--batch-size", type=int, default=16)  # 控制时频张量内存。
    parser.add_argument("--learning-rate", type=float, default=5e-4)  # 原 CNN 的 Adam 学习率。
    parser.add_argument("--hidden", type=int, default=64)  # ALIF 神经元数。
    parser.add_argument("--delta-threshold", type=float, default=0.05)  # 对数振幅的相邻帧变化阈值。
    parser.add_argument("--patience", type=int, default=10)  # 独立验证组的早停耐心值。
    parser.add_argument("--seed", type=int, default=43)  # 使用新种子固定训练和阴性采样。
    parser.add_argument("--no-resume", dest="resume", action="store_false", help="restart folds instead of using checkpoints")  # 默认自动续训。
    parser.add_argument("--max-train-batches", type=int, help="limited smoke run only")  # 冒烟用批次数。
    parser.add_argument("--max-test-per-class", type=int, help="limited smoke run only")  # 冒烟用每类测试样本数。
    args = parser.parse_args()  # 解析用户参数。
    args.output_dir.mkdir(parents=True, exist_ok=True)  # 创建训练状态和结果目录。
    log_dir = ROOT / "logs/train_method_snn"  # 所有输出目录的训练日志集中保存。
    log_dir.mkdir(parents=True, exist_ok=True)  # 创建统一日志目录。
    log_path = log_dir / f"training_{_log_time().strftime('%Y%m%d_%H%M%S_%f')}.log"  # 每次启动使用独立时间文件名。
    with _terminal_log(log_path):  # 将后续训练、验证、测试及错误输出同步写入日志。
        print(f"[log] {log_path.resolve()}", flush=True)  # 显示本次集中保存的日志路径。
        state_path = args.output_dir / "run_state.json"  # 记录整次多患者多折任务的完成状态。
        config = {key: str(value.resolve()) if isinstance(value, Path) else value for key, value in vars(args).items() if key != "resume"}  # 比较同一命令的训练范围与设置。
        previous = json.loads(state_path.read_text(encoding="utf-8")) if state_path.is_file() else {}  # 读取上次整次训练状态。
        args._resume_completed = args.resume and previous.get("status") == "running" and previous.get("config") == config  # 仅同任务中断重启时跳过已完成折。
        state = {"status": "running", "config": config, "started_at": previous["started_at"] if args._resume_completed else _log_time().isoformat(), "log_file": str(log_path), "completed_folds": previous.get("completed_folds", []) if args._resume_completed else []}  # 保留本次任务已完成的折，避免复用更早训练结果。
        args._run_state, args._run_state_path = state, state_path  # 各折完成时更新同一个运行状态。
        _write_run_state(state_path, state)  # 开始训练前保存未完成状态。
        print(f"[run] {'resume interrupted training' if args._resume_completed else 'start new training'} seed={args.seed} output={args.output_dir.resolve()}", flush=True)  # 在日志记录本次种子、续训或重训及结果目录。
        _run_training(args, parser)  # 使用原参数执行现有训练流程。
        state.update(status="completed", finished_at=_log_time().isoformat())  # 只有全部训练流程正常返回才标记完成。
        _write_run_state(state_path, state)  # 下次同命令将开始全新训练。
        print(f"[finished] {_log_time().isoformat()}", flush=True)  # 保留本次正常结束时间。


def _write_run_state(path, state):  # 输入：运行状态字典；输出：可供下次启动读取的任务状态文件。
    temporary = path.with_suffix(".json.tmp")  # 在同目录保存完整状态后再替换。
    temporary.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")  # 写本次范围、时间和状态。
    temporary.replace(path)  # 中断不会破坏已提交状态。


def _run_within_training(args, parser):  # 输入：训练参数；输出：所有可划分患者的受试者内训练结果。
    if args.split_protocol == "cnn" and args.mode != "cv":  # 原 CNN 留出模式另有独立规则。
        parser.error("--split-protocol cnn currently supports --mode cv only")  # 防止错误对照。
    if args.epochs < 1 or args.batch_size < 1 or args.hidden < 1 or args.learning_rate <= 0 or args.patience < 1 or not np.isfinite(args.delta_threshold) or args.delta_threshold <= 0:  # 参数检查。
        parser.error("invalid training parameters")  # 明确反馈。
    random.seed(args.seed)  # 固定 Python 随机数。
    np.random.seed(args.seed)  # 固定 NumPy 随机数。
    torch.manual_seed(args.seed)  # 固定 PyTorch 随机数。
    patients = [f"chb{number:02d}" for number in range(1, 24)] if args.patient.upper() == "ALL" else [args.patient]  # CHB24 只用于最终跨患者测试。
    patients = [patient for patient in patients if patient != "chb24"]  # 从拟合和验证范围排除 CHB24。
    print(f"[start] encoding=stft_frame_delta patients={','.join(patients)} "  # 明确使用帧内 Delta 实验。
          f"mode={args.mode} split_protocol={args.split_protocol} epochs={args.epochs} "  # 启动时给出任务范围。
          f"batch_size={args.batch_size} cache={args.cache_root}", flush=True)  # 指明慢阶段的输出位置。
    reports, skipped = [], []  # 分别保存成功折与无法划分的目标。
    for patient in tqdm(patients, desc="Patients", unit="patient", position=0,  # 总进度覆盖全部患者。
                        disable=not sys.stderr.isatty()):  # 非终端使用下面的文字日志。
        print(f"[patient] {patient}: discovering eligible events and EDF files", flush=True)  # 每名患者开始时有明确提示。
        try:  # 沿用原入口对不可用患者的跳过行为，仅覆盖分组发现。
            positive, negative, _, _ = discover_groups(patient, args.feature_root, args.raw_root, args.source_root, args.cache_root)  # 仅读取分组元数据。
        except ValueError as error:  # 特征缺失等情况不产生可训练模型。
            skipped.append({"patient": patient, "reason": str(error)})  # 将原始原因写入阶段汇总。
            print(f"skip {patient}: {error}", flush=True)  # 终端同步说明无法划分。
            continue  # 继续其他患者，训练阶段本身的错误仍正常退出。
        if len(positive) < 2 or not negative or (args.split_protocol == "strict" and len(negative) < 2):  # 沿用受试者内所需来源组数。
            skipped.append({"patient": patient, "reason": "insufficient events or negatives"})  # 记录无法划分的目标。
            print(f"skip {patient}: insufficient events or negatives", flush=True)  # 无法划分的患者不产生后续迁移模型。
            continue  # 处理下一患者。
        folds = [args.fold - 1] if args.fold else (range(len(positive)) if args.mode == "cv" else [0])  # 选择折号。
        for fold in tqdm(folds, desc=f"{patient} folds", unit="fold", position=1, leave=False, disable=not sys.stderr.isatty()):  # 执行全部指定折。
            reports.append(run_fold(args, patient, fold))  # 单折失败直接退出，不能提前开始 CHB24 测试。
            fold_key = f"{patient}/{args.mode}/{args.split_protocol}/{fold + 1}"  # 本次完成的折标识。
            if fold_key not in args._run_state["completed_folds"]:  # 续训复用的折已经记录。
                args._run_state["completed_folds"].append(fold_key)  # 标记本次实际完成的折。
            _write_run_state(args._run_state_path, args._run_state)  # 保存续训进度。
            gc.collect()  # 释放上一折数据集缓存。
    if not reports:  # 没有成功折时以非零状态退出。
        raise SystemExit("no METHOD SNN fold completed")  # 防止误判完成。
    summary = {"completed_folds": len(reports), "skipped_targets": skipped, "excluded_test_patient": "chb24"}  # 保存阶段实际完成情况。
    (args.output_dir / "within_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")  # 写受试者内汇总。
    print(f"[受试者内完成] completed={len(reports)} output={args.output_dir}", flush=True)  # 全部受试者内结束后才返回。
    return reports  # 后续只使用这次实际完成的受试者内模型。


def _evaluate_chb24(args, reports):  # 内存输入：本次全部受试者内结果；输出：各模型在 CHB24 上的最终测试指标及预测。
    positive, negative, _, overlap = discover_groups("chb24", args.feature_root, args.raw_root, args.source_root, args.cache_root)  # CHB24 仅在训练阶段完整返回后才读取。
    refs, labels = _samples(positive, negative, test=True)  # 阳性只使用非扩增窗，阴性使用全部可用窗口。
    results = []  # 分别记录每位来源患者每一折模型的迁移测试结果。
    for report in reports:  # 不根据 CHB24 表现挑选或淘汰模型。
        patient, fold = report["patient"], report["fold"]  # 受试者内训练来源与折号。
        source = args.output_dir / patient / report["mode"] / report["split_protocol"] / f"fold_{fold:02d}.pth"  # 已完成的最终模型。
        saved = torch.load(source, map_location="cpu", weights_only=False)  # 只加载模型，不恢复优化器或继续训练。
        channels = tuple(saved["channels"])  # 每个模型沿用自己训练时的导联与排列。
        test = MethodFrameDeltaDataset(refs, labels, channels, overlap, report["training_config"]["delta_threshold"])  # CHB24 按该模型的导联和编码阈值对齐。
        model = MethodFrameDeltaSNN(len(channels), hidden=saved["hidden"])  # 重建与已保存权重一致的模型结构。
        model.load_state_dict(saved["state_dict"])  # 使用该患者受试者内验证选定的最终权重。
        print(f"[CHB24最终测试] source={patient} fold={fold} windows={len(test)} channels={list(channels)}", flush=True)  # 明确仅推理、不再训练。
        selected, truth, probabilities = _score(model, test, args.batch_size, args.max_test_per_class)  # CHB24 不参与验证和权重更新。
        output = args.output_dir / "chb24_transfer" / patient  # 各来源患者的跨患者结果独立保存。
        output.mkdir(parents=True, exist_ok=True)  # 创建结果目录。
        prefix = output / f"fold_{fold:02d}"  # 保留受试者内模型的原折号。
        predictions = prefix.with_name(prefix.name + "_predictions.csv")  # 保存完整逐窗预测以便核对。
        with predictions.open("w", newline="", encoding="utf-8") as handle:  # 保存来源和真实标签。
            writer = csv.writer(handle)  # 使用标准 CSV 表格。
            writer.writerow(("source", "window_start_seconds", "window_end_seconds", "label", "probability"))  # 可追溯列名。
            for index, label, probability in zip(selected, truth, probabilities):  # 顺序与测试集一致。
                ref = test.refs[index]  # 找到当前测试窗口来源。
                writer.writerow((ref.event.filename if ref.event else ref.path.stem, ref.start, ref.end, label, probability))  # 写对应预测。
        result = {"source_patient": patient, "source_fold": fold, "test_patient": "chb24",  # 记录唯一的留出患者。
                  "source_model": str(source), "channels": list(channels), "test_samples": len(truth),  # 原模型和测试规模。
                  "metrics": _epoch_metrics(truth, probabilities, report["split_protocol"] == "cnn"),  # 敏感度及三种窗口误报表达。
                  "predictions_file": str(predictions), "limited_run": bool(args.max_test_per_class)}  # 标明冒烟限制是否启用。
        prefix.with_suffix(".json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")  # 输出该模型独立结果。
        print(f"[CHB24指标] {patient} fold={fold} {json.dumps(result['metrics'], ensure_ascii=False)}", flush=True)  # 打印该模型最终敏感度与误报。
        results.append(result)  # 保留所有模型，不按测试性能选模型。
        del model, test  # 释放本模型和数据集引用。
        gc.collect()  # 回收数据集与 LRU 缓存的引用环。
    summary = args.output_dir / "chb24_transfer_summary.json"  # 全部模型在同一留出患者上的指标表。
    summary.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")  # 便于集中读取每个模型的结果。
    print(f"[CHB24测试完成] models={len(results)} summary={summary}", flush=True)  # 整个两阶段任务结束。


def _saved_within_reports(args):  # 输入：已有结果目录；输出：CHB01～CHB23 中已完成的受试者内结果列表。
    patients = [f"chb{number:02d}" for number in range(1, 24)] if args.patient.upper() == "ALL" else [args.patient]  # 单独测试时仍排除 CHB24 来源。
    paths = [path for patient in patients if patient != "chb24" for path in sorted((args.output_dir / patient / args.mode / args.split_protocol).glob("fold_[0-9][0-9].json"))]  # 仅读最终指标文件。
    return [json.loads(path.read_text(encoding="utf-8")) for path in paths if args.fold is None or path.stem == f"fold_{args.fold:02d}"]  # 匹配已有模型范围。


def _run_training(args, parser):  # 输入：命令行参数；输出：先全部受试者内训练、后各模型直接测试 CHB24。
    if args.workflow in ("within-then-chb24", "within"):  # 默认先运行全部可划分的 CHB01～CHB23。
        args._run_state["stage"] = "within"  # 记录当前阶段。
        _write_run_state(args._run_state_path, args._run_state)  # 支持查看整次任务进度。
        reports = _run_within_training(args, parser)  # 全部训练完成后才返回模型列表。
    else:  # 用户显式选择仅复用已有模型测试 CHB24。
        reports = _saved_within_reports(args)  # 加载已有受试者内结果。
    if args.workflow in ("within-then-chb24", "chb24"):  # CHB24 只做最终测试。
        args._run_state["stage"] = "chb24_test"  # 标记训练已经结束。
        _write_run_state(args._run_state_path, args._run_state)  # 保存阶段切换。
        _evaluate_chb24(args, reports)  # 不新建优化器，不更新任何模型权重。


if __name__ == "__main__":  # 直接运行脚本。
    main()  # 启动 SNN 实验。
