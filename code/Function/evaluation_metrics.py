"""作用：计算逐窗分类指标和发作事件报警指标。

输入：内存中的标签、预测概率、窗口元数据及评估阈值；无直接磁盘读取。
输出：指标字典返回值；本模块不写文件。
"""

from collections import defaultdict  # 按患者分组统计。

import numpy as np  # 数组运算、排序、分位数。
from scipy import integrate  # 梯形积分计算 AUC。


def window_metrics(labels, probabilities, threshold=0.5):
    """计算逐窗口的分类指标：混淆矩阵、F1、AUC-PR、AUC-ROC。"""
    # 转为 numpy 数组。
    labels = np.asarray(labels, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    # shape 必须一致且是一维。
    if labels.shape != probabilities.shape or labels.ndim != 1:
        raise ValueError("labels and probabilities must be matching vectors")
    # 标签必须只含 0/1，概率必须是有限值。
    if np.any((labels != 0) & (labels != 1)) or not np.isfinite(probabilities).all():
        raise ValueError("invalid labels or probabilities")
    # 按阈值二值化预测。
    predicted = probabilities >= threshold
    # 统计 TP/FP/FN/TN。
    tp = int(np.sum(predicted & (labels == 1)))
    fp = int(np.sum(predicted & (labels == 0)))
    fn = int(np.sum(~predicted & (labels == 1)))
    tn = int(np.sum(~predicted & (labels == 0)))
    # Precision、Recall、F1（处理除零）。
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    # AUC-PR 和 AUC-ROC 先设为 NaN，只有同时含正负样本时才计算。
    ap = roc = float("nan")
    if len(labels) and 0 < labels.sum() < len(labels):
        # 按预测概率从大到小排序。
        order = np.argsort(-probabilities, kind="stable")
        ranked = labels[order]
        scores = probabilities[order]
        # 找到所有分数变化的位置作为"阈值边界"。
        boundaries = np.r_[np.flatnonzero(np.diff(scores) != 0) + 1, len(scores)]
        # 在每个边界处计算累计 TP 和 FP。
        cum_tp = np.cumsum(ranked)[boundaries - 1]
        cum_fp = boundaries - cum_tp
        # Precision-Recall 曲线。
        recalls = cum_tp / labels.sum()
        precisions = cum_tp / boundaries
        # AUC-PR：梯形积分（加 (0, P@R=0) 端点）。
        ap = float(np.sum(np.diff(np.r_[0, recalls]) * precisions))
        # ROC 曲线。
        fpr = cum_fp / (len(labels) - labels.sum())
        # AUC-ROC：梯形积分（加 (0,0) 和 (1,1) 端点）。
        roc = float(integrate.trapezoid(np.r_[0, recalls], np.r_[0, fpr]))
    # 返回所有指标。
    return {"auc_pr": ap, "auc_roc": roc, "f1": f1,
            "precision": precision, "recall": recall,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def event_metrics(metadata, probabilities, threshold=0.5,
                  horizon_minutes=30, refractory_minutes=30, step_seconds=30):
    """Match refractory alarms to evaluable seizures; count observable negatives.

    参数：
        metadata: [(patient, end, seizure_start_or_None, label), ...] 每窗口元数据。
        probabilities: 对应每窗口的预测概率。
        threshold: 报警判定阈值。
        horizon_minutes: 报警匹配发作的前瞻窗口（分钟）。
        refractory_minutes: 报警冷却期（分钟）。
        step_seconds: 每个窗口覆盖的时间步长（秒），用于计算 background_hours。
    """
    probabilities = np.asarray(probabilities, dtype=float)
    if len(metadata) != len(probabilities):
        raise ValueError("metadata and probabilities differ in length")
    if not np.isfinite(probabilities).all():
        raise ValueError("probabilities must be finite")
    # 按患者分组。
    by_patient = defaultdict(list)
    # 按患者分组的可评估发作（有正样本标签且知道精确发作时间）。
    eligible = defaultdict(set)
    # 负样本窗口的 (patient, end_time) 集合，用于计算背景时长。
    negative_endpoints = set()
    for (patient, end, seizure, label), probability in zip(metadata, probabilities):
        by_patient[patient].append((float(end), float(probability)))
        if label == 1 and seizure is not None:
            eligible[patient].add(float(seizure))
        elif label == 0:
            negative_endpoints.add((patient, float(end)))

    # 开始事件级评估。
    false_alarms = 0            # 误报计数。
    detected = set()            # 已成功匹配的发作 (patient, seizure_start)。
    lead_minutes = []           # 每次成功报警的提前分钟数。
    alarm_count = 0             # 总报警次数。
    horizon = horizon_minutes * 60    # 前瞻窗口（秒）。
    refractory = refractory_minutes * 60  # 冷却期（秒）。
    for patient, rows in by_patient.items():
        last_alarm = float("-inf")  # 该患者上一次报警时间。
        for end, probability in sorted(rows):  # 按时间顺序遍历。
            # 未达阈值 或 冷却期内，跳过。
            if probability < threshold or end - last_alarm < refractory:
                continue
            last_alarm = end
            alarm_count += 1
            # 找出所有未被检测过、且在 (end, end+horizon] 窗口内的发作。
            matches = [seizure for seizure in eligible[patient]
                       if (patient, seizure) not in detected and 0 < seizure - end <= horizon]
            if matches:
                # 匹配最早的那次发作。
                seizure = min(matches)
                detected.add((patient, seizure))
                lead_minutes.append((seizure - end) / 60)
            else:
                # 没有匹配的发作 => 误报。
                false_alarms += 1
    # 汇总统计。
    event_count = sum(len(events) for events in eligible.values())  # 可评估的发作总数。
    background_hours = len(negative_endpoints) * step_seconds / 3600  # 负样本窗口累计覆盖的小时数。
    return {
        "event_sensitivity": len(detected) / event_count if event_count else float("nan"),
        "detected_events": len(detected), "evaluable_events": event_count,
        "false_alarms": false_alarms, "alarms": alarm_count,
        "background_hours": background_hours,
        "fpr_per_hour": false_alarms / background_hours if background_hours else float("nan"),
        "mean_lead_minutes": float(np.mean(lead_minutes)) if lead_minutes else float("nan"),
    }