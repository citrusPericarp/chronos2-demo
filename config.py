from dataclasses  import dataclass, field


@dataclass
class Chronos2Config:

    # 模型参数
    d_model: int = 256
    d_kv: int = 64
    d_ff: int = 1024
    num_layers: int = 4
    num_heads: int = 4
    dropout_rate: float = 0.1  # Attn 中 dropout 率
    layer_norm_eps: float = 1e-6 
    activation: str = "relu"

    # 数据参数
    patch_size: int = 16
    context_length: int = 512
    max_output_patches: int = 4

    # 训练参数
    use_reg_token: bool = True  # 是否使用 REG token
    use_arcsinh: bool = True  # 是否使用 arcsinh 归一化 (robust scaling)
    rope_theta: float = 10000.0

    batch_size: int = 6
    prediction_length: int = 32

    # quantiles
    quantiles: list[float] = field(default_factory=lambda: [
        0.01, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45,
        0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.99,
    ])

