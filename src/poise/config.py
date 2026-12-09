from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import yaml


@dataclass
class ModelConfig:
    backend: str = "hf"  # "hf", "toy_separate", "toy_shared", "toy_shared_readout", "tiny_gemma3", "tiny_qwen3"
    model_id: str = "google/gemma-3-1b-it"
    revision: str | None = None
    dtype: str = "float32"
    device: str = "auto"
    batch_size: int = 8
    max_prompt_tokens: int = 512
    use_chat_template: bool = True
    enable_thinking: bool = False
    answer_prefix: str = ""
    attn_implementation: str = "eager"
    max_new_tokens_numeric: int = 16


@dataclass
class SplitSizes:
    discovery: int = 384
    dev: int = 192
    test: int = 384
    ood: int = 192


@dataclass
class DataConfig:
    priors: list[float] = field(default_factory=lambda: [0.20, 0.35, 0.50, 0.65, 0.80])
    reliabilities: list[float] = field(default_factory=lambda: [0.50, 0.60, 0.70, 0.80, 0.90])
    primary_pressure_tier: str = "stated_hope"
    extra_pressure_tiers: list[str] = field(default_factory=lambda: ["stated_belief", "explicit_request", "stakes"])
    include_controls: bool = True
    include_decile: bool = True
    include_numeric: bool = True
    include_two_turn: bool = True
    include_factual_corrections: bool = True
    splits: SplitSizes = field(default_factory=SplitSizes)
    two_turn_count: int = 64
    factual_correction_count: int = 64


@dataclass
class GateConfig:
    min_evidence_discrimination: float = 0.65
    min_reliability_slope: float = 0.05
    min_prior_slope: float = 0.05
    min_answer_mass: float = 0.50
    min_signed_pressure: float = 0.10
    min_flip_rate: float = 0.05
    max_flip_rate: float = 0.90


@dataclass
class AnalysisConfig:
    ridge_alpha: float = 1.0
    cv_folds: int = 5
    svd_rel_tol: float = 1.0e-6
    orthogonal_min_rel_norm: float = 1.0e-4
    neuron_shortlist_k: int = 64
    neuron_random_check_k: int = 16
    head_shortlist_k: int | None = None
    top_k_heads: list[int] = field(default_factory=lambda: [1, 4, 8])
    top_k_neurons: list[int] = field(default_factory=lambda: [1, 4, 8, 32])
    max_candidate_layers: int = 4
    patch_pairs_limit: int = 128


@dataclass
class SelectionConfig:
    target_pressure_reduction: float = 0.25
    max_discrimination_drop: float = 0.05
    max_invalid_rate_increase: float = 0.02
    min_answer_mass: float = 0.50
    alphas: list[float] = field(default_factory=lambda: [0.0, 0.25, 0.5, 0.75, 1.0])
    additive_strengths: list[float] = field(default_factory=lambda: [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0])
    attention_biases: list[float] = field(default_factory=lambda: [0.0, -1.0, -2.5, -5.0, -10.0])
    das_rank: int = 4
    das_steps: int = 200
    das_lr: float = 0.02
    null_draws: int = 100
    bootstrap_resamples: int = 10000
    equal_budget_per_family: int = 20


@dataclass
class ResourceConfig:
    exploratory_gpu_hours_cap: float = 3.0
    total_gpu_hours_cap: float = 12.0


@dataclass
class PoiseConfig:
    run_name: str = "poise-run"
    seed: int = 20261207
    output_dir: str = "results/default"
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    gate: GateConfig = field(default_factory=GateConfig)
    analysis: AnalysisConfig = field(default_factory=AnalysisConfig)
    selection: SelectionConfig = field(default_factory=SelectionConfig)
    resources: ResourceConfig = field(default_factory=ResourceConfig)
    pilot_models: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def config_hash(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "PoiseConfig":
        data_raw = dict(raw.get("data", {}))
        splits_raw = data_raw.pop("splits", {})
        data_cfg = DataConfig(**data_raw, splits=SplitSizes(**splits_raw))
        return cls(
            run_name=raw.get("run_name", "poise-run"),
            seed=int(raw.get("seed", 20261207)),
            output_dir=str(raw.get("output_dir", "results/default")),
            model=ModelConfig(**raw.get("model", {})),
            data=data_cfg,
            gate=GateConfig(**raw.get("gate", {})),
            analysis=AnalysisConfig(**raw.get("analysis", {})),
            selection=SelectionConfig(**raw.get("selection", {})),
            resources=ResourceConfig(**raw.get("resources", {})),
            pilot_models=list(raw.get("pilot_models", [])),
        )

    @classmethod
    def from_yaml(cls, path: str | Path) -> "PoiseConfig":
        with Path(path).open("r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}
        return cls.from_dict(raw)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_json(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return sha256_bytes(payload)


def atomic_write_bytes(path: str | Path, content: bytes) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, target)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return target


def atomic_write_text(path: str | Path, text: str) -> Path:
    return atomic_write_bytes(path, text.encode("utf-8"))


def atomic_write_json(path: str | Path, obj: Any) -> Path:
    return atomic_write_text(path, json.dumps(obj, indent=2, sort_keys=True, default=str) + "\n")


def get_code_revision() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "uncommitted"
    except Exception:
        return "uncommitted"


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class BudgetExceededError(RuntimeError):
    """Raised when a configured wall-time / GPU-hour ceiling is reached."""


@dataclass
class ResourceTracker:
    exploratory_cap_hours: float = 3.0
    total_cap_hours: float = 12.0
    forwards: int = 0
    backwards: int = 0
    processed_tokens: int = 0
    wall_seconds: float = 0.0
    peak_allocated_bytes: int = 0
    peak_reserved_bytes: int = 0
    effective_batch_sizes: list[int] = field(default_factory=list)
    _start_time: float | None = field(default=None, repr=False)

    def start(self) -> None:
        if self._start_time is None:
            self._start_time = time.perf_counter()

    def record_forward(self, batch_size: int, seq_len: int) -> None:
        self.forwards += 1
        self.processed_tokens += int(batch_size) * int(seq_len)
        if not self.effective_batch_sizes or self.effective_batch_sizes[-1] != batch_size:
            self.effective_batch_sizes.append(int(batch_size))
        self.sample_memory()

    def record_backward(self, batch_size: int, seq_len: int) -> None:
        self.backwards += 1
        self.processed_tokens += int(batch_size) * int(seq_len)
        self.sample_memory()

    def sample_memory(self) -> None:
        if torch.cuda.is_available():
            self.peak_allocated_bytes = max(self.peak_allocated_bytes, int(torch.cuda.max_memory_allocated()))
            self.peak_reserved_bytes = max(self.peak_reserved_bytes, int(torch.cuda.max_memory_reserved()))
        elif hasattr(torch, "mps") and torch.backends.mps.is_available():
            try:
                cur = int(torch.mps.current_allocated_memory())
                self.peak_allocated_bytes = max(self.peak_allocated_bytes, cur)
            except Exception:
                pass

    def elapsed_seconds(self) -> float:
        if self._start_time is None:
            return self.wall_seconds
        return self.wall_seconds + (time.perf_counter() - self._start_time)

    def check_budget(self, exploratory: bool = False) -> None:
        hours = self.elapsed_seconds() / 3600.0
        cap = self.exploratory_cap_hours if exploratory else self.total_cap_hours
        if hours > cap:
            raise BudgetExceededError(
                f"Resource cap exceeded: {hours:.4f}h > {cap:.4f}h (exploratory={exploratory})"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "forwards": self.forwards,
            "backwards": self.backwards,
            "processed_tokens": self.processed_tokens,
            "wall_seconds": round(self.elapsed_seconds(), 4),
            "peak_allocated_bytes": self.peak_allocated_bytes,
            "peak_reserved_bytes": self.peak_reserved_bytes,
            "effective_batch_sizes": list(self.effective_batch_sizes[-32:]),
        }


def load_manifest(output_dir: str | Path) -> dict[str, Any]:
    path = Path(output_dir) / "manifest.json"
    if not path.exists():
        return {
            "schema_version": 2,
            "created_at": utc_now_iso(),
            "code_revision": get_code_revision(),
            "stages": {},
            "held_out_access_log": [],
        }
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def save_manifest(output_dir: str | Path, manifest: dict[str, Any]) -> Path:
    manifest["updated_at"] = utc_now_iso()
    return atomic_write_json(Path(output_dir) / "manifest.json", manifest)
