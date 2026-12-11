import importlib.util
from pathlib import Path

import pytest


def test_real_football_pipeline_runs_on_simulated_data_in_the_same_format():
    pytest.importorskip("pandas")
    path = Path(__file__).resolve().parents[1] / "experiments" / "real_football_referee.py"
    spec = importlib.util.spec_from_file_location("rfr", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out = mod.main(smoke=True, boot=100, write=False)
    assert out["data_snooping"]["variants_tried"] == 45
    assert 0 <= out["data_snooping"]["spa"]["p_consistent"] <= 1
    assert "pinnacle_close" in out["model_confidence_set_90"] or len(out["model_confidence_set_90"]) >= 1
    assert set(out["referee"]) == {"elo vs pinnacle close", "blend 0.3 vs pinnacle close", "blend 0.1 vs pinnacle close", "elo vs average bookmaker"}
