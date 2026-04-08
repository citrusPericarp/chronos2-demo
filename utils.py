import numpy as np

import matplotlib.pyplot as plt
from typing import Optional
import torch
import math
from model import Chronos2Model
from config import Chronos2Config




# ═══════════════════════════════════════════════════════════════════════════════
#  推理工具 —— 对应论文 3.4 节
#  通过 group_id 与未来输入 W 配置实现场景切换
# ═══════════════════════════════════════════════════════════════════════════════


@torch.no_grad()
def predict(
    model: Chronos2Model,
    context: torch.Tensor,
    prediction_length: int,
    context_mask: Optional[torch.Tensor] = None,
    group_ids: Optional[torch.Tensor] = None,
    future_covariates: Optional[torch.Tensor] = None,
    future_covariates_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """统一推理接口

    Returns:
        quantile_preds: (batch, num_quantiles, prediction_length)
    """
    model.eval()
    P = model.config.patch_size
    num_output_patches = math.ceil(prediction_length / P)

    output = model(
        context=context,
        context_mask=context_mask,
        group_ids=group_ids,
        future_covariates=future_covariates,
        future_covariates_mask=future_covariates_mask,
        num_output_patches=num_output_patches,
    )
    return output["quantile_preds"][:, :, :prediction_length]


# ═══════════════════════════════════════════════════════════════════════════════
#  数据生成工具
# ═══════════════════════════════════════════════════════════════════════════════


def generate_synthetic_data(
    n_series: int = 1,
    length: int = 256,
    prediction_length: int = 48,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """生成模拟时序数据（trend + seasonality + noise）"""
    rng = np.random.RandomState(seed)
    t = np.arange(length + prediction_length)
    data = []
    for i in range(n_series):
        trend = 0.02 * (i + 1) * t
        seasonal = 5 * np.sin(2 * np.pi * t / (24 + i * 4))
        noise = rng.randn(len(t)) * 0.5
        data.append(trend + seasonal + noise + 50 * (i + 1))
    data = np.stack(data)  # (n_series, length + prediction_length)
    history = data[:, :length]
    future = data[:, length:]
    return history, future


# ═══════════════════════════════════════════════════════════════════════════════
#  可视化工具
# ═══════════════════════════════════════════════════════════════════════════════


def plot_forecast(
    history: np.ndarray,
    future_true: np.ndarray,
    quantile_preds: np.ndarray,
    quantiles: list[float],
    title: str = "Chronos-2 Forecast",
    series_idx: int = 0,
    save_path: Optional[str] = None,
):
    """绘制预测结果：历史序列 + 真实未来 + 分位数预测区间"""
    T = len(history)
    H = len(future_true)
    median_idx = quantiles.index(0.5)

    fig, ax = plt.subplots(1, 1, figsize=(12, 5))
    ax.plot(range(T), history, color="black", label="History")
    ax.plot(range(T, T + H), future_true, color="blue", linestyle="--", label="Ground Truth")
    ax.plot(range(T, T + H), quantile_preds[median_idx], color="red", label="Median Prediction")

    # 绘制对称分位数区间
    alphas = [0.1, 0.2, 0.3]
    q_pairs = [(0, -1), (1, -2), (2, -3)]
    for alpha, (lo_i, hi_i) in zip(alphas, q_pairs):
        ax.fill_between(
            range(T, T + H),
            quantile_preds[lo_i],
            quantile_preds[hi_i],
            alpha=alpha,
            color="red",
            label=f"Q{quantiles[lo_i]:.2f}-Q{quantiles[hi_i]:.2f}",
        )

    ax.set_title(title)
    ax.legend(loc="upper left", fontsize=8)
    ax.set_xlabel("Time Step")
    ax.set_ylabel("Value")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"  图表已保存: {save_path}")
    plt.close()


# ═══════════════════════════════════════════════════════════════════════════════
#  训练最小示例 —— 对应论文 3.3 节
# ═══════════════════════════════════════════════════════════════════════════════


def train_demo(model: Chronos2Model, device: torch.device, num_steps: int = 200):
    """两阶段训练的简化 Demo

    阶段 1：短上下文预训练（模拟论文中 context_length=2048 阶段）
    阶段 2：长上下文微调（模拟论文中扩展至 8192 阶段）
    """
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_steps)
    P = model.config.patch_size

    print("=" * 60)
    print("训练 Demo（论文 3.3 节）")
    print("=" * 60)

    # ── 阶段 1：短上下文预训练 ──
    print("\n[阶段 1] 短上下文预训练 (context=128)")
    stage1_steps = num_steps * 2 // 3
    for step in range(stage1_steps):
        # 生成异构批次：混合单变量 + 多变量任务
        batch_size = model.config.batch_size
        ctx_len = model.config.context_length
        pred_len = model.config.prediction_length
        num_out_patches = math.ceil(pred_len / P)

        history, future = generate_synthetic_data(
            n_series=batch_size, length=ctx_len, prediction_length=pred_len,
            seed=step,
        )
        context = torch.tensor(history, dtype=torch.float32, device=device)
        target = torch.tensor(future, dtype=torch.float32, device=device)

        # 异构组 ID：前 2 条为一组（多变量），中间 3 条各自独立，最后 1 条独立
        group_ids = torch.tensor([0, 0, 1, 2, 3, 4], device=device)

        optimizer.zero_grad()
        output = model(
            context=context,
            group_ids=group_ids,
            num_output_patches=num_out_patches,
            future_target=target,
        )
        loss = output["loss"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        if (step + 1) % 20 == 0:
            print(f"  Step {step + 1}/{stage1_steps}, Loss: {loss.item():.4f}")

    # ── 阶段 2：长上下文微调 ──
    print("\n[阶段 2] 长上下文微调 (context=256)")
    stage2_steps = num_steps - stage1_steps
    for step in range(stage2_steps):
        batch_size = 4
        ctx_len = 256
        pred_len = 48
        num_out_patches = math.ceil(pred_len / P)

        history, future = generate_synthetic_data(
            n_series=batch_size, length=ctx_len, prediction_length=pred_len,
            seed=step + 10000,
        )
        context = torch.tensor(history, dtype=torch.float32, device=device)
        target = torch.tensor(future, dtype=torch.float32, device=device)
        group_ids = torch.tensor([0, 1, 2, 3], device=device)

        optimizer.zero_grad()
        output = model(
            context=context,
            group_ids=group_ids,
            num_output_patches=num_out_patches,
            future_target=target,
        )
        loss = output["loss"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        if (step + 1) % 10 == 0:
            print(f"  Step {stage1_steps + step + 1}/{num_steps}, Loss: {loss.item():.4f}")

    print("\n训练完成！")
    return model


# ═══════════════════════════════════════════════════════════════════════════════
#  4 个推理场景示例 —— 对应论文 3.4 节 Table 2
# ═══════════════════════════════════════════════════════════════════════════════


def demo_univariate(model: Chronos2Model, device: torch.device):
    """场景 1：单变量独立预测

    组 ID 配置：批次内每条时序分配唯一组 ID
    未来输入：目标维度全设为缺失值
    """
    print("\n" + "=" * 60)
    print("场景 1：单变量独立预测（论文 Table 2 第 1 行）")
    print("=" * 60)

    history, future = generate_synthetic_data(n_series=3, length=200, prediction_length=48, seed=100)

    for i in range(3):
        ctx = torch.tensor(history[i:i+1], dtype=torch.float32, device=device)
        # 每条时序独立 -> 唯一 group_id
        group_ids = torch.tensor([0], device=device)

        preds = predict(model, ctx, prediction_length=48, group_ids=group_ids)
        preds_np = preds[0].cpu().numpy()  # (Q, H)

        plot_forecast(
            history[i], future[i], preds_np,
            model.config.quantiles,
            title=f"Univariate Forecast - Series {i+1}",
            save_path=f"output/univariate_series_{i+1}.png",
        )
    print("  单变量预测完成。")


def demo_multivariate(model: Chronos2Model, device: torch.device):
    """场景 2：多变量联合预测

    组 ID 配置：同一多变量序列的所有维度分配相同组 ID
    未来输入：所有目标维度全设为缺失值
    """
    print("\n" + "=" * 60)
    print("场景 2：多变量联合预测（论文 Table 2 第 2 行）")
    print("=" * 60)

    n_vars = 3
    history, future = generate_synthetic_data(n_series=n_vars, length=200, prediction_length=48, seed=200)

    ctx = torch.tensor(history, dtype=torch.float32, device=device)
    # 同一多变量序列的所有维度分配相同 group_id = 0
    group_ids = torch.zeros(n_vars, dtype=torch.long, device=device)

    preds = predict(model, ctx, prediction_length=48, group_ids=group_ids)

    for i in range(n_vars):
        preds_np = preds[i].cpu().numpy()
        plot_forecast(
            history[i], future[i], preds_np,
            model.config.quantiles,
            title=f"Multivariate Joint Forecast - Dim {i+1} (shared group_id=0)",
            save_path=f"output/multivariate_dim_{i+1}.png",
        )
    print("  多变量联合预测完成。")


def demo_with_covariates(model: Chronos2Model, device: torch.device):
    """场景 3：带未来已知协变量的预测

    组 ID 配置：目标 + 协变量分配相同组 ID
    未来输入：已知协变量填入真实值，目标维度设为缺失值（NaN）
    """
    print("\n" + "=" * 60)
    print("场景 3：带未来已知协变量预测（论文 Table 2 第 3 行）")
    print("=" * 60)

    pred_len = 48
    # 目标序列
    target_hist, target_future = generate_synthetic_data(
        n_series=1, length=200, prediction_length=pred_len, seed=300
    )
    # 协变量序列（已知未来值）
    cov_hist, cov_future = generate_synthetic_data(
        n_series=1, length=200, prediction_length=pred_len, seed=301
    )

    # 上下文：拼接目标 + 协变量
    ctx = torch.tensor(
        np.concatenate([target_hist, cov_hist], axis=0),
        dtype=torch.float32, device=device,
    )
    # 目标 + 协变量同一组
    group_ids = torch.zeros(2, dtype=torch.long, device=device)

    # 未来协变量：目标维度为 NaN，协变量维度为真实值
    future_cov = np.concatenate([
        np.full((1, pred_len), np.nan),   # 目标维度未知
        cov_future,                        # 协变量维度已知
    ], axis=0)
    future_cov = torch.tensor(future_cov, dtype=torch.float32, device=device)

    preds = predict(
        model, ctx, prediction_length=pred_len,
        group_ids=group_ids, future_covariates=future_cov,
    )

    preds_np = preds[0].cpu().numpy()  # 取目标维度的预测
    plot_forecast(
        target_hist[0], target_future[0], preds_np,
        model.config.quantiles,
        title="Forecast with Known Future Covariates - Target Series",
        save_path="output/with_covariates.png",
    )
    print("  带协变量预测完成。")


def demo_cross_series(model: Chronos2Model, device: torch.device):
    """场景 4：跨序列联合学习（Cross Learning）

    组 ID 配置：批次内所有时序分配相同组 ID
    未来输入：目标维度全设为缺失值
    适用场景：冷启动、少样本预测
    """
    print("\n" + "=" * 60)
    print("场景 4：跨序列联合学习（论文 Table 2 第 4 行）")
    print("=" * 60)

    n_series = 4
    history, future = generate_synthetic_data(
        n_series=n_series, length=200, prediction_length=48, seed=400
    )

    ctx = torch.tensor(history, dtype=torch.float32, device=device)
    # 所有序列分配相同 group_id -> 跨序列信息共享
    group_ids = torch.zeros(n_series, dtype=torch.long, device=device)

    preds = predict(model, ctx, prediction_length=48, group_ids=group_ids)

    for i in range(n_series):
        preds_np = preds[i].cpu().numpy()
        plot_forecast(
            history[i], future[i], preds_np,
            model.config.quantiles,
            title=f"Cross-Series Learning - Series {i+1} (all share group_id=0)",
            save_path=f"output/cross_series_{i+1}.png",
        )
    print("  跨序列联合学习完成。")
