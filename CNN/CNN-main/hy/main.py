import matplotlib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.express as px
import torch
import json
import hashlib
import os
import shutil
from trainer import hyperparam_scan, train_model
from model import get_model, calculate_model_metrics
import multiprocessing  # 导入多进程模块


matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimSun", "FangSong"]
matplotlib.rcParams['axes.unicode_minus'] = False
matplotlib.use('TkAgg')


# 解决Windows多进程问题
multiprocessing.freeze_support()

# 设备配置
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"使用设备: {DEVICE}")

# 1. 定义各模型的超参数网格
hyperparam_grids = {
    "lenet5": [
        {"lr": 0.01, "batch_size": 128, "dropout_rate": 0.2, "optimizer": "sgd"},
        {"lr": 0.001, "batch_size": 128, "dropout_rate": 0.2, "optimizer": "adam"},
        {"lr": 0.01, "batch_size": 64, "dropout_rate": 0.5, "optimizer": "sgd"}
    ],
    "alexnet": [
        {"lr": 0.001, "batch_size": 64, "optimizer": "sgd"},
        {"lr": 0.0001, "batch_size": 64, "optimizer": "adam"},
        {"lr": 0.001, "batch_size": 32, "optimizer": "sgd"}
    ],
    "vgg16": [
        {"lr": 0.001, "batch_size": 32, "optimizer": "sgd"},
        {"lr": 0.0001, "batch_size": 32, "optimizer": "adam"},
        {"lr": 0.0005, "batch_size": 16, "optimizer": "sgd"}
    ],
    "googlenet": [
        {"lr": 0.01, "batch_size": 64, "optimizer": "sgd"},
        {"lr": 0.001, "batch_size": 64, "optimizer": "adam"},
        {"lr": 0.01, "batch_size": 32, "optimizer": "sgd"}
    ],
    "resnet50": [
        {"lr": 0.01, "batch_size": 32, "optimizer": "sgd"},
        {"lr": 0.001, "batch_size": 32, "optimizer": "adam"},
        {"lr": 0.005, "batch_size": 16, "optimizer": "sgd"}
    ]
}


def get_hyperparam_hash(hyperparams):
    """生成超参数的稳定哈希值"""
    hyperparam_str = json.dumps(hyperparams, sort_keys=True)
    return hashlib.md5(hyperparam_str.encode()).hexdigest()[:8]


def cleanup_all_checkpoints(keep_final_only=True):
    """清理所有检查点，可选择只保留最终模型"""
    checkpoint_dir = "checkpoints"
    if not os.path.exists(checkpoint_dir):
        return

    print(f"清理检查点目录: {checkpoint_dir}")

    # 获取所有检查点文件
    all_checkpoints = [f for f in os.listdir(checkpoint_dir) if f.endswith(".pth")]

    if keep_final_only:
        # 只保留每个模型-超参数组合的最终检查点（epoch100）
        final_checkpoints = [f for f in all_checkpoints if f.endswith("epoch100.pth")]
        intermediate_checkpoints = [f for f in all_checkpoints if not f.endswith("epoch100.pth")]

        print(f"删除 {len(intermediate_checkpoints)} 个中间检查点...")
        for checkpoint in intermediate_checkpoints:
            os.remove(os.path.join(checkpoint_dir, checkpoint))

        print(f"保留 {len(final_checkpoints)} 个最终检查点")
    else:
        # 删除所有检查点
        print(f"删除 {len(all_checkpoints)} 个检查点...")
        shutil.rmtree(checkpoint_dir)
        os.makedirs(checkpoint_dir, exist_ok=True)


# 主执行函数（必须放在if __name__ == '__main__'中）
def main():
    print("=" * 60)
    print("CIFAR-100 CNN模型对比实验")
    print("=" * 60)

    # 询问是否清理旧的检查点
    if os.path.exists("checkpoints"):
        print(f"\n发现已有检查点目录，包含 {len(os.listdir('checkpoints'))} 个文件")
        response = input("是否清理旧的检查点？(y/n, 回车默认n): ").strip().lower()
        if response == 'y':
            keep_final = input("是否保留最终模型？(y/n, 回车默认y): ").strip().lower()
            keep_final = keep_final != 'n'
            cleanup_all_checkpoints(keep_final_only=keep_final)
        else:
            print("跳过检查点清理")

    # 2. 执行超参数扫描实验
    all_results = {}
    for model_name, param_grid in hyperparam_grids.items():
        print(f"\n{'=' * 60}")
        print(f"开始 {model_name.upper()} 超参数实验")
        print(f"{'=' * 60}")

        all_results[model_name] = hyperparam_scan(model_name, param_grid)

        # 每个模型实验完成后显示简要结果
        if all_results[model_name]:
            print(f"\n{model_name.upper()} 实验结果总结:")
            for i, result in enumerate(all_results[model_name]):
                print(f"  实验 {i + 1}: 最佳准确率 = {result['best_test_acc']:.2f}%, "
                      f"最终准确率 = {result['final_test_acc']:.2f}%")

    # 3. 选择各模型最优超参数结果（按最高测试准确率）
    best_results = {}
    for model_name, results in all_results.items():
        if results:
            best_idx = np.argmax([r["best_test_acc"] for r in results])
            best_results[model_name] = results[best_idx]
            print(f"\n{model_name.upper()} 最优结果:")
            print(f"  最佳准确率: {results[best_idx]['best_test_acc']:.2f}%")
            print(f"  超参数: {results[best_idx]['hyperparams']}")

    # 4. 计算模型结构指标（参数量、FLOPs）
    print(f"\n{'=' * 60}")
    print("计算模型结构指标")
    print(f"{'=' * 60}")

    model_struct_metrics = {}
    for model_name in hyperparam_grids.keys():
        print(f"计算 {model_name} 的参数量和FLOPs...")
        model = get_model(model_name, num_classes=100).to(DEVICE)
        model_struct_metrics[model_name] = calculate_model_metrics(model)
        print(f"  {model_name}: {model_struct_metrics[model_name]}")

    # 5. 生成最终对比数据
    comparison_data = []
    for model_name, result in best_results.items():
        struct_metrics = model_struct_metrics[model_name]
        comparison_data.append({
            "模型名称": model_name.upper(),
            "最优测试准确率(%)": round(result["best_test_acc"], 2),
            "最终测试准确率(%)": round(result["final_test_acc"], 2),
            "平均Epoch时间(s)": round(result["avg_epoch_time"], 2),
            "总参数量(M)": struct_metrics["total_params(M)"],
            "可训练参数量(M)": struct_metrics["trainable_params(M)"],
            "计算量(FLOPs/G)": struct_metrics["flops(G)"],
            "最优超参数": result["hyperparams"],
            "训练完成": "是"
        })

    # 转换为DataFrame并保存
    comparison_df = pd.DataFrame(comparison_data)
    comparison_df.to_csv("cnn_model_comparison_cifar100.csv", index=False, encoding="utf-8-sig")
    print(f"\n{'=' * 60}")
    print("模型对比结果已保存至: cnn_model_comparison_cifar100.csv")
    print(f"{'=' * 60}")
    print(comparison_df.to_string(index=False))

    # 6. 可视化超参数影响（学习率-准确率曲线）
    plt.rcParams["font.sans-serif"] = ["SimHei"]  # 支持中文
    plt.rcParams["axes.unicode_minus"] = False  # 解决负号显示问题
    plt.figure(figsize=(15, 10))

    for i, (model_name, results) in enumerate(all_results.items()):
        if results:  # 跳过失败的实验
            plt.subplot(2, 3, i + 1)
            lrs = [r["hyperparams"]["lr"] for r in results]
            best_accs = [r["best_test_acc"] for r in results]

            # 为每个点添加超参数标签
            for j, (lr, acc) in enumerate(zip(lrs, best_accs)):
                plt.scatter(lr, acc, s=100, alpha=0.7)
                params = results[j]["hyperparams"]
                label = f"LR={lr}\nBS={params.get('batch_size', 'N/A')}\nOpt={params.get('optimizer', 'N/A')}"
                plt.annotate(label, (lr, acc), xytext=(10, 10),
                             textcoords='offset points', fontsize=8)

            plt.xlabel("学习率 (log scale)")
            plt.ylabel("最高测试准确率(%)")
            plt.title(f"{model_name.upper()} - 超参数影响分析")
            plt.grid(True, alpha=0.3)
            plt.xscale("log")  # 学习率对数刻度

    plt.suptitle("CIFAR-100 CNN模型超参数影响分析", fontsize=16, y=1.02)
    plt.tight_layout()
    plt.savefig("lr_impact.png", dpi=300, bbox_inches='tight')
    print(f"\n超参数影响图已保存至: lr_impact.png")
    plt.show()

    # 7. 可视化模型性能对比（柱状图）
    if comparison_data:
        fig = px.bar(
            comparison_df,
            x="模型名称",
            y="最优测试准确率(%)",
            color="总参数量(M)",
            hover_data=["计算量(FLOPs/G)", "平均Epoch时间(s)", "最优超参数"],
            title="CIFAR-100上CNN模型性能对比（100 Epochs）",
            text="最优测试准确率(%)"
        )
        fig.update_traces(texttemplate='%{text:.1f}%', textposition='outside')
        fig.update_layout(
            yaxis_title="测试准确率 (%)",
            xaxis_title="模型名称",
            showlegend=True
        )
        fig.write_html("model_performance_comparison.html")
        fig.write_image("model_performance_comparison.png", width=1200, height=600)
        print(f"模型性能对比图已保存至: model_performance_comparison.html 和 .png")
        fig.show()

    # 8. 保存详细实验日志
    detailed_log = []
    for model_name, results in all_results.items():
        for result in results:
            detailed_log.append({
                "model": model_name,
                "hyperparams": result["hyperparams"],
                "best_test_acc": result["best_test_acc"],
                "final_test_acc": result["final_test_acc"],
                "avg_epoch_time": result["avg_epoch_time"],
                "training_completed": "Yes"
            })

    detailed_df = pd.DataFrame(detailed_log)
    detailed_df.to_csv("detailed_experiment_log.csv", index=False, encoding="utf-8-sig")
    print(f"\n详细实验日志已保存至: detailed_experiment_log.csv")

    print(f"\n{'=' * 60}")
    print("所有实验完成！")
    print(f"总模型数: {len(hyperparam_grids)}")
    print(f"成功完成实验数: {sum(len(r) for r in all_results.values())}")
    print(f"{'=' * 60}")


# 关键：Windows下必须将主执行代码放在该块中
if __name__ == '__main__':
    main()