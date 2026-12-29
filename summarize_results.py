"""作用：直接汇总三个已完成种子的受试者内与CHB24完整结果。
输入：models/下三个种子的最终指标JSON；内存只保存指标与统计量，不读取EEG或权重。
输出：results_summary.json及终端均值、种子间标准差；不改写历史日志。
"""

import json  # 读原结果与写汇总。
from pathlib import Path  # 定位归档结果。
import statistics as st  # 计算折均值与种子标准差。

ROOT = Path(__file__).resolve().parent  # 本提交项目目录。
RUNS = {42: 'method_snn_frame_delta', 43: 'method_snn_frame_delta_seed43', 44: 'method_snn_frame_delta_seed44'}  # 三个完成种子。
KEYS = ('accuracy', 'sensitivity', 'specificity', 'f1', 'auc_roc', 'auc_pr', 'window_false_positives_per_hour')  # 与训练输出相同的窗口指标。
result = {'seeds': {}, 'three_seed_summary': {}}  # 逐种子和整体统计分开。
for seed, name in RUNS.items():  # 读取三个独立运行。
    root = ROOT / 'models' / name  # 归档模型目录。
    state = json.loads((root / 'run_state.json').read_text())  # 保留原始完成状态。
    entry = {'status': state['status']}  # 每个种子的最终状态。
    for stage, pattern in [('within', 'chb*/cv/cnn/fold_[0-9][0-9].json'), ('chb24', 'chb24_transfer/chb*/fold_[0-9][0-9].json')]:  # 分开两种测试场景。
        reports = [json.loads(path.read_text()) for path in sorted(root.glob(pattern))]  # 只读最终指标文件。
        entry[stage] = {'completed_models': len(reports), 'fold_mean': {key: st.mean(report['metrics'][key] for report in reports) for key in KEYS}}  # 101折/模型等权平均。
    result['seeds'][str(seed)] = entry  # 保存单种子结果。
for stage in ('within', 'chb24'):  # 每个种子先平均，再求种子间统计。
    result['three_seed_summary'][stage] = {key: {'mean': st.mean(result['seeds'][str(seed)][stage]['fold_mean'][key] for seed in RUNS), 'seed_sample_std': st.stdev(result['seeds'][str(seed)][stage]['fold_mean'][key] for seed in RUNS)} for key in KEYS}  # 不把折间差异当种子间差异。
(ROOT / 'results_summary.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')  # 保存可核查汇总。
print(json.dumps(result, ensure_ascii=False, indent=2))  # 命令行即可查看统计。
