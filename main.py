import torch
from model import Chronos2Model
from config import Chronos2Config
from utils import train_demo, demo_univariate, demo_multivariate, demo_with_covariates, demo_cross_series
import os


def main():
    print("╔" + "═" * 58 + "╗")
    print("║    Chronos-2 极简可运行 Demo                              ║")
    print("║    论文: Chronos-2: From Univariate to Universal          ║")
    print("║          Forecasting                                      ║")
    print("╚" + "═" * 58 + "╝")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n设备: {device}")

    # ── 模型初始化 ──
    config = Chronos2Config(
        d_model=128,
        d_kv=32,
        d_ff=512,
        num_layers=3,
        num_heads=4,
        patch_size=16,
        context_length=512,
        max_output_patches=4,
        use_reg_token=True,
        use_arcsinh=True,
    )
    model = Chronos2Model(config).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"模型参数量: {total_params:,}")

    # ── 训练 ──
    model = train_demo(model, device, num_steps=100)

    # ── 4 个推理场景 ──
    os.makedirs("output", exist_ok=True)
    demo_univariate(model, device)
    demo_multivariate(model, device)
    demo_with_covariates(model, device)
    demo_cross_series(model, device)

    print("\n" + "=" * 60)
    print("全部 Demo 运行完成！")
    print("=" * 60)

    # ── 核心超参数说明 ──
    print("""
╔══════════════════════════════════════════════════════════════╗
║  核心超参数说明                                              ║
╠══════════════════════════════════════════════════════════════╣
║  d_model     : Transformer 隐藏维度                          ║
║  d_kv        : 每个注意力头的 QKV 投影维度                      ║
║  d_ff        : 前馈网络中间维度                                ║
║  num_layers  : Transformer 编码器块的层数                      ║
║  num_heads   : 注意力头数                                     ║
║  patch_size  : 每个 patch 包含的时间步数                        ║
║  context_length : 最大历史上下文长度                             ║
║  use_reg_token  : 是否使用 REG 特殊 Token                     ║
║  use_arcsinh    : 是否使用 arcsinh 变换                        ║
║  quantiles      : 21 个分位数 (0.01~0.99)                    ║
╠══════════════════════════════════════════════════════════════╣
║  场景配置方法（通过 group_ids 切换）                             ║
║  · 单变量：每条序列唯一 group_id                                ║
║  · 多变量：同一序列所有维度相同 group_id                          ║
║  · 带协变量：目标+协变量相同 group_id + 未来值                    ║
║  · 跨序列：所有序列相同 group_id                                ║
╚══════════════════════════════════════════════════════════════╝
""")


if __name__ == "__main__":
    main()
