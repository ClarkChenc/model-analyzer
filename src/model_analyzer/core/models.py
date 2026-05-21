from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(slots=True)
class NodeStat:
    name: str
    op_type: str
    input_shapes: list[tuple[int, ...]] = field(default_factory=list)
    output_shapes: list[tuple[int, ...]] = field(default_factory=list)
    flops: int = 0
    activation_elements: int = 0
    params: int = 0
    covered: bool = True
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class AnalysisSummary:
    framework: str
    source: str
    total_flops: int
    total_params: int
    total_activation_elements: int
    covered_flops: int
    unknown_ops: list[str]
    nodes: list[NodeStat]
    input_shapes: list[tuple[int, ...]] = field(default_factory=list)
    tokens_per_step: int | None = None

    @property
    def coverage_ratio(self) -> float:
        if self.total_flops == 0:
            return 1.0 if not self.unknown_ops else 0.0
        return self.covered_flops / self.total_flops

    @property
    def flops_per_token(self) -> float | None:
        if not self.tokens_per_step:
            return None
        return self.total_flops / self.tokens_per_step

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["coverage_ratio"] = self.coverage_ratio
        payload["flops_per_token"] = self.flops_per_token
        return payload


@dataclass(slots=True)
class RuntimeResult:
    framework: str
    source: str
    device: str
    warmup_steps: int
    measured_steps: int
    avg_latency_ms: float
    steps_per_second: float
    tokens_per_step: int | None
    tokens_per_second: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class MFUResult:
    gpu: str | None
    dtype: str
    peak_tflops: float
    achieved_tflops: float
    model_flops_per_token: float
    tokens_per_second: float
    mfu: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
