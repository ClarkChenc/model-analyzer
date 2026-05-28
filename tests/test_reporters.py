from model_analyzer.core import AnalysisSummary, MFUResult, NodeStat
from model_analyzer.reporters import render_mfu, render_summary


def test_render_summary_prefers_gflops_with_exact_flops():
    summary = AnalysisSummary(
        framework="pytorch",
        source="demo.py",
        total_flops=2_500_000_000,
        total_params=1_000,
        total_activation_elements=256,
        covered_flops=2_500_000_000,
        unknown_ops=[],
        nodes=[NodeStat(name="linear_0", op_type="Linear", flops=1_250_000_000, output_shapes=[(1, 128)])],
        input_shapes=[(1, 128)],
        tokens_per_step=10,
    )

    rendered = render_summary(summary)

    assert "total_flops          : 2.5000 GFLOPs (2,500,000,000 FLOPs)" in rendered
    assert "flops_per_token      : 0.2500 GFLOPs (250,000,000.0000 FLOPs)" in rendered
    assert "flops=1.2500 GFLOPs (1,250,000,000 FLOPs)" in rendered


def test_render_mfu_prefers_gflops_for_model_flops_per_token():
    mfu = MFUResult(
        gpu="h100",
        dtype="bf16",
        peak_tflops=989.4,
        achieved_tflops=412.3,
        model_flops_per_token=4_200_000_000,
        tokens_per_second=98_765.4,
        mfu=0.4167,
    )

    rendered = render_mfu(mfu)

    assert "model_flops_per_token: 4.2000 GFLOPs (4,200,000,000 FLOPs)" in rendered
