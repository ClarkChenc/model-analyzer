from __future__ import annotations


ELEMENTWISE_FLOP_FACTORS: dict[str, int] = {
    "relu": 1,
    "silu": 4,
    "gelu": 6,
    "softmax": 5,
    "layer_norm": 5,
    "skip_layer_norm": 6,
    "bias_gelu": 7,
}

ONNX_ELEMENTWISE_OP_FACTORS: dict[str, int] = {
    "Relu": ELEMENTWISE_FLOP_FACTORS["relu"],
    "Clip": ELEMENTWISE_FLOP_FACTORS["relu"],
    "Gelu": ELEMENTWISE_FLOP_FACTORS["gelu"],
    "FastGelu": ELEMENTWISE_FLOP_FACTORS["gelu"],
    "Softmax": ELEMENTWISE_FLOP_FACTORS["softmax"],
    "LayerNormalization": ELEMENTWISE_FLOP_FACTORS["layer_norm"],
    "SimplifiedLayerNormalization": ELEMENTWISE_FLOP_FACTORS["layer_norm"],
    "SkipLayerNormalization": ELEMENTWISE_FLOP_FACTORS["skip_layer_norm"],
    "BiasGelu": ELEMENTWISE_FLOP_FACTORS["bias_gelu"],
    "Add": 1,
    "Sub": 1,
    "Mul": 1,
    "Div": 1,
}


def get_elementwise_factor(name: str, default: int = 1) -> int:
    return ELEMENTWISE_FLOP_FACTORS.get(name, default)
