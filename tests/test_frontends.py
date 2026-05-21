from __future__ import annotations

from pathlib import Path

import pytest

from model_analyzer.frontends import analyze_pytorch

pytest.importorskip("torch", exc_type=ImportError)

def test_analyze_pytorch_transformer_example():
    project_root = Path(__file__).resolve().parents[1]
    entry = project_root / "examples" / "torch_transformer.py"
    summary = analyze_pytorch(str(entry))
    assert summary.total_flops == 7004160
    assert summary.tokens_per_step == 64
    assert "MultiheadAttention" in [node.op_type for node in summary.nodes]
    assert "GetItem" not in summary.unknown_ops
