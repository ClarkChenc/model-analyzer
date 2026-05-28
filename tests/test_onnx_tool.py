from __future__ import annotations

from pathlib import Path

import pytest

from model_analyzer.tools import analyze_onnx_with_onnx_tool

pytest.importorskip("onnx_tool", exc_type=ImportError)


def test_analyze_onnx_with_onnx_tool_example_model():
    project_root = Path(__file__).resolve().parents[1]
    model_path = project_root / "examples" / "tmp" / "wangzhibo_model.onnx"

    summary = analyze_onnx_with_onnx_tool(str(model_path))

    assert summary.framework == "onnx-tool"
    assert summary.total_flops > 0
    assert summary.total_params > 0
    assert len(summary.nodes) > 100
