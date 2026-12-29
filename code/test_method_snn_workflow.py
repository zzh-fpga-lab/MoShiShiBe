"""作用：验证逐轮敏感度与误报、阶段顺序、CHB24 隔离和复用模型的最终推理。

输入：临时目录中的合成 STFT、分组引用和小型模型权重；不读取真实 EEG。
输出：unittest 结果；临时特征、检查点、预测和指标随临时目录删除。
"""

import argparse  # 构造训练参数。
import contextlib  # 收集终端输出。
import io  # 保存内存中的日志。
import json  # 核对逐轮与最终指标。
import tempfile  # 所有测试数据写入自动清理的临时目录。
import unittest  # 执行针对流程行为的测试。
from pathlib import Path  # 管理临时文件。
from unittest.mock import patch  # 替换真实数据发现，保留真实模型训练与推理。

import numpy as np  # 生成小型 STFT 张量。
import torch  # 保存合成模型权重。

import train_method_snn as training  # 被测训练入口。
from Function.method_snn_dataset import SampleGroup, WindowRef  # 使用真实数据引用结构。


class WorkflowTests(unittest.TestCase):  # 测试输入均为合成数据。
    def test_metric_definitions(self):  # 核对敏感度、误报计数、比例及小时换算。
        metrics = training._epoch_metrics([1, 1, 0, 0], [0.9, 0.1, 0.8, 0.2], True)  # TP、FN、FP、TN 各一。
        self.assertEqual(metrics["sensitivity"], 0.5)  # 阳性检出一半。
        self.assertEqual(metrics["false_positives"], 1)  # 一个阴性窗误报。
        self.assertEqual(metrics["false_positive_rate"], 0.5)  # 阴性误报比例一半。
        self.assertAlmostEqual(metrics["window_false_positives_per_hour"], 3600 / 56)  # 两个 28 秒阴性窗口。

    def test_stage_order_and_training_failure(self):  # 验证全部训练返回后才可读取 CHB24。
        with tempfile.TemporaryDirectory() as folder:  # 阶段状态仅写临时目录。
            args = argparse.Namespace(workflow="within-then-chb24", _run_state={}, _run_state_path=Path(folder) / "state.json")  # 最小编排参数。
            events, reports = [], [{"patient": "chb01"}, {"patient": "chb02"}]  # 模拟两个已完成模型。
            def complete(_args, _parser):  # 模拟全部受试者内训练完成。
                events.append("all_training_finished")  # 记录训练结束。
                return reports  # 只有完成后才返回模型列表。
            def evaluate(_args, models):  # 模拟 CHB24 推理。
                self.assertIs(models, reports)  # 必须使用此次训练返回的全部模型。
                events.append("chb24_test")  # 记录最终测试。
            with patch.object(training, "_run_within_training", side_effect=complete), patch.object(training, "_evaluate_chb24", side_effect=evaluate):  # 替换耗时阶段。
                training._run_training(args, None)  # 运行真实顺序编排。
            self.assertEqual(events, ["all_training_finished", "chb24_test"])  # 验证先全部训练、后 CHB24。
            with patch.object(training, "_run_within_training", side_effect=RuntimeError("interrupted")), patch.object(training, "_evaluate_chb24") as evaluate_mock:  # 模拟训练中断。
                with self.assertRaises(RuntimeError):  # 失败必须传播。
                    training._run_training(args, None)  # 不能将失败当成全部完成。
                evaluate_mock.assert_not_called()  # 训练失败不得启动 CHB24 测试。

    def test_chb24_excluded_from_training(self):  # 核对全部患者范围确实排除了 CHB24。
        with tempfile.TemporaryDirectory() as folder:  # 不写真实运行目录。
            args = argparse.Namespace(split_protocol="cnn", mode="cv", epochs=1, batch_size=2, hidden=4, learning_rate=0.001, patience=1, delta_threshold=0.05, seed=42, patient="ALL", cache_root=Path(folder), feature_root=Path(folder), raw_root=Path(folder), source_root=Path(folder))  # 全部患者范围。
            with patch.object(training, "discover_groups", return_value=([], [], (), 1)) as discover, contextlib.redirect_stdout(io.StringIO()):  # 模拟全部目标无法划分。
                with self.assertRaises(SystemExit):  # 原入口在没有成功折时退出。
                    training._run_within_training(args, argparse.ArgumentParser())  # 运行真实患者枚举。
            self.assertEqual([call.args[0] for call in discover.call_args_list], [f"chb{number:02d}" for number in range(1, 24)])  # 仅 CHB01～CHB23。

    def test_epoch_history_and_saved_model_transfer(self):  # 用真实小模型验证每轮输出和 CHB24 只推理。
        with tempfile.TemporaryDirectory() as folder:  # 特征、模型和结果全部自动清理。
            root = Path(folder)  # 临时项目根目录。
            channels = ("C3-P3",)  # 单导联合成数据降低测试耗时。
            features = root / "synthetic_features.npz"  # 合成 STFT 路径。
            images = np.random.default_rng(42).uniform(0, 1, (24, 1, 55, 114)).astype(np.float32)  # 保留真实时间和频率维度。
            np.savez(features, method_channel_names=np.asarray(channels), method_spectrogram=images)  # 写入真实 Dataset 可读取的字段。
            refs = [WindowRef(features, index, index * 28, (index + 1) * 28) for index in range(24)]  # 一窗 28 秒。
            positives = [SampleGroup("event_1", 1, refs[:6], regular_count=2), SampleGroup("event_2", 1, refs[6:12], regular_count=2)]  # 两个可做 CV 的事件。
            negatives = [SampleGroup("negative", 0, refs[12:])]  # 阴性来源。
            args = argparse.Namespace(split_protocol="cnn", mode="cv", seed=42, batch_size=2, learning_rate=0.001, hidden=4, patience=2, delta_threshold=0.05, max_train_batches=None, max_test_per_class=None, raw_root=root, feature_root=root, source_root=root, cache_root=root, output_dir=root / "models", epochs=2, resume=True, _run_state={"completed_folds": []})  # 两轮真实训练与验证。
            logs = io.StringIO()  # 收集每轮终端输出。
            with patch.object(training, "discover_groups", return_value=(positives, negatives, channels, 1.0)), contextlib.redirect_stdout(logs):  # 仅替换真实 EEG 发现。
                report = training.run_fold(args, "chb01", 0)  # 保留实际前向、反向、验证、检查点与最终测试。
            self.assertIn("[敏感度与误报] train", logs.getvalue())  # 训练阶段每轮可见。
            self.assertIn("[敏感度与误报] validation", logs.getvalue())  # 验证阶段每轮可见。
            history = json.loads((args.output_dir / "chb01/cv/cnn/fold_01_history.json").read_text())["history"]  # 实际落盘的逐轮历史。
            self.assertEqual(len(history), 2)  # 每个训练轮次均保存历史。
            self.assertEqual(logs.getvalue().count("[敏感度与误报] validation"), 2)  # 每轮均打印验证敏感度和误报。
            self.assertIn("sensitivity", history[0]["validation_metrics"])  # 历史保存敏感度。
            self.assertIn("window_false_positives_per_hour", history[0]["train_metrics"])  # 历史保存误报小时指标。
            weights = args.output_dir / "chb01/cv/cnn/fold_01.pth"  # 已完成的受试者内模型。
            original = weights.read_bytes()  # 保存原始权重字节。
            with patch.object(training, "discover_groups", return_value=(positives, negatives, channels, 1.0)), patch.object(torch.optim, "Adam") as optimizer, contextlib.redirect_stdout(io.StringIO()):  # 不允许跨患者阶段创建训练优化器。
                training._evaluate_chb24(args, [report])  # 真实加载已保存模型并推理。
                optimizer.assert_not_called()  # 最终测试没有继续训练。
            self.assertEqual(original, weights.read_bytes())  # CHB24 推理不能改写源模型。
            result = json.loads((args.output_dir / "chb24_transfer_summary.json").read_text())[0]  # 核对最终结果。
            self.assertEqual(result["test_patient"], "chb24")  # 唯一测试患者。
            self.assertEqual(result["source_patient"], "chb01")  # 正确记录来源模型。
            self.assertEqual(result["test_samples"], 16)  # 4 个非扩增阳性窗加 12 个阴性窗。


if __name__ == "__main__":  # 可直接运行测试。
    unittest.main()  # 输出验证结果，所有临时文件自动删除。
