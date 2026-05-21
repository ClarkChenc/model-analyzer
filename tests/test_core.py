from model_analyzer.core import (
    compute_mfu,
    conv_flops,
    elementwise_flops,
    linear_flops,
    matmul_flops,
    mha_flops,
    transformer_encoder_layer_flops,
)
from model_analyzer.core import AnalysisSummary, NodeStat, RuntimeResult


def test_linear_flops():
    assert linear_flops((2, 16, 64), 128) == 524288


def test_matmul_flops():
    assert matmul_flops((2, 16, 64), (2, 64, 32), (2, 16, 32)) == 131072


def test_conv_flops():
    assert conv_flops((1, 64, 32, 32), in_channels=32, kernel_shape=(3, 3)) == 37748736


def test_elementwise_flops():
    assert elementwise_flops((2, 16, 128), factor=5) == 20480


def test_mha_flops():
    assert mha_flops(batch_size=2, sequence_length=16, embed_dim=64, num_heads=4) == 1189888


def test_transformer_encoder_layer_flops():
    assert (
        transformer_encoder_layer_flops(
            batch_size=2,
            sequence_length=16,
            embed_dim=64,
            num_heads=4,
            ff_hidden_dim=256,
            activation="gelu",
        )
        == 3360768
    )


def test_compute_mfu():
    summary = AnalysisSummary(
        framework="pytorch",
        source="demo.py",
        total_flops=2_000_000,
        total_params=1_000,
        total_activation_elements=100,
        covered_flops=2_000_000,
        unknown_ops=[],
        nodes=[NodeStat(name="x", op_type="Linear", flops=2_000_000)],
        input_shapes=[(2, 10)],
        tokens_per_step=20,
    )
    runtime = RuntimeResult(
        framework="pytorch",
        source="demo.py",
        device="cuda",
        warmup_steps=1,
        measured_steps=10,
        avg_latency_ms=1.0,
        steps_per_second=100.0,
        tokens_per_step=20,
        tokens_per_second=2_000.0,
    )
    mfu = compute_mfu(summary, runtime, dtype="fp16", peak_tflops=100.0)
    assert mfu.achieved_tflops == 0.0002
    assert mfu.mfu == 0.000002
