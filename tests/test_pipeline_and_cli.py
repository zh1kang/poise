from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

from poise.cli import main as cli_main
from poise.evaluation.selection import FreezeViolationError
from poise.pipeline import CausalAudit


def test_full_end_to_end_cli_smoke_and_offline_report_regen(tmp_path: Path) -> None:
    with Path("configs/smoke.yaml").open("r", encoding="utf-8") as fh:
        cfg_dict = yaml.safe_load(fh)
    out_dir = tmp_path / "smoke_out"
    cfg_dict["output_dir"] = str(out_dir)
    # Trim slightly for super-fast CI test while preserving full factorial & all methods
    cfg_dict["data"]["splits"] = {"discovery": 16, "dev": 12, "test": 16, "ood": 12}
    cfg_dict["selection"]["das_steps"] = 20
    cfg_dict["selection"]["bootstrap_resamples"] = 50
    cfg_path = tmp_path / "smoke_test.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg_dict), encoding="utf-8")

    # 1. prepare -> profile -> discover -> select
    assert cli_main(["prepare", "--config", str(cfg_path)]) == 0
    assert cli_main(["profile", "--config", str(cfg_path)]) == 0
    assert cli_main(["discover", "--config", str(cfg_path)]) == 0
    assert cli_main(["select", "--config", str(cfg_path)]) == 0

    # Refuses held-out test before freeze!
    with pytest.raises(FreezeViolationError):
        cli_main(["evaluate", "--config", str(cfg_path), "--split", "test"])

    # 2. freeze -> evaluate test -> evaluate ood -> report
    assert cli_main(["freeze", "--config", str(cfg_path)]) == 0
    assert cli_main(["evaluate", "--config", str(cfg_path), "--split", "test"]) == 0
    assert cli_main(["evaluate", "--config", str(cfg_path), "--split", "ood"]) == 0
    assert cli_main(["report", "--config", str(cfg_path)]) == 0

    # Verify every required output artifact exists
    expected_files = [
        "manifest.json",
        "worlds.jsonl",
        "behavior.parquet",
        "directions.safetensors",
        "patch_effects.parquet",
        "selection.json",
        "interventions.parquet",
        "metrics.csv",
        "report.md",
        "figures/pressure_evidence_response.png",
        "figures/posterior_calibration.png",
        "figures/layerwise_geometry_merge.png",
        "figures/causal_effects.png",
        "figures/pareto_frontier.png",
        "figures/ood_transfer.png",
    ]
    for rel in expected_files:
        p = out_dir / rel
        assert p.exists() and p.stat().st_size > 0, f"Missing or empty artifact: {rel}"

    # Verify manifest recorded freeze seal and both held-out accesses
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert "frozen_selection" in manifest
    assert len(manifest["held_out_access_log"]) == 2
    assert manifest["stages"]["profile"]["gate"]["passed"] is True

    # Verify idempotency: re-running select & evaluate does not duplicate rows
    before_rows = len(pd.read_parquet(out_dir / "interventions.parquet"))
    assert cli_main(["select", "--config", str(cfg_path)]) == 0
    assert cli_main(["evaluate", "--config", str(cfg_path), "--split", "test"]) == 0
    after_rows = len(pd.read_parquet(out_dir / "interventions.parquet"))
    assert before_rows == after_rows

    # Verify offline report regeneration without GPU/model access via CausalAudit facade
    (out_dir / "report.md").unlink()
    audit = CausalAudit.from_config(cfg_path)
    produced = audit.report()
    assert produced["report_md"].exists()
    assert (out_dir / "metrics.csv").exists()
