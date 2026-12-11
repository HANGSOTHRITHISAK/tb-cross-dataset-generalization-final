"""Target the allowed Epoch 1 controller transition and its rejection paths."""

from dataclasses import asdict, replace

import pytest

from scripts.comparative_extension import extension_state
from src.training.baseline import ExperimentConfig
from src.training.full_data import digest_state


@pytest.mark.parametrize("old_cap", [1, 10])
def test_epoch_one_transition_preserves_continuation_payload(old_cap):
    old_config = replace(ExperimentConfig(), max_epochs=old_cap)
    state = {
        "completed_epochs": 1,
        "optimizer_steps": 2890,
        "binding": {"origin": True},
        "rng": {"loader": [1, 2]},
        "optimizer_state": {"state": [3, 4]},
        "model_state": {"weight": [5, 6]},
        "history": [{"epoch": 1}],
        "m3b_controller": {
            "completed_sessions": 1,
            "version": 1,
            "experiment_id": "preserved",
            "stale_epochs": 0,
            "experiment_config": asdict(old_config),
            "termination_reason": "max_epochs" if old_cap == 1 else None,
        },
    }
    new, cfg = extension_state(state, old_config, {"origin": False})
    assert cfg == replace(old_config, max_epochs=3)
    assert new.pop("m3b_payload_sha256") == digest_state(new)
    assert new["m3b_controller"]["termination_reason"] is None
    assert new["m3b_controller"]["experiment_id"] == "preserved"
    for key in state.keys() - {"m3b_controller", "binding"}:
        assert new[key] == state[key]
    assert state["m3b_controller"]["experiment_config"]["max_epochs"] == old_cap
    with pytest.raises(ValueError, match="expected Epoch 1"):
        extension_state({**state, "completed_epochs": 2}, old_config, {})
