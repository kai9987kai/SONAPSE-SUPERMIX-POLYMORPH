from pathlib import Path

import pytest
import torch

from polymorph.pilot import load_model, train, world_bank
from polymorph.polytext import batch, sample
from polymorph.reader_study import QueryReader


def test_resume_preserves_exact_optimizer_trajectory(tmp_path):
    config = {"steps": 5, "batch_size": 4, "learning_rate": .003}
    bank = world_bank(22, 3)
    direct = tmp_path / "direct"
    resumed = tmp_path / "resumed"
    direct.mkdir()
    resumed.mkdir()
    full_path = train("world", "adaptive", 22, config, direct, bank=bank)
    train("world", "adaptive", 22, config, resumed, bank=bank, stop_after=2)
    resumed_path = train("world", "adaptive", 22, config, resumed, bank=bank, resume=True)
    state_a, state_b = (load_model(path)[1] for path in (full_path, resumed_path))
    assert state_a["history"] == state_b["history"]
    assert state_a["curriculum"] == state_b["curriculum"]
    assert all(torch.equal(w, state_b["model"][name]) for name, w in state_a["model"].items())


@pytest.mark.parametrize("matched", [True, False])
def test_reader_is_padding_invariant(matched):
    torch.manual_seed(1)
    model = QueryReader(matched)
    a = sample(17, "train", length=24)
    b = sample(42, "train", length=128)
    with torch.no_grad():
        single = model(*batch([a])[:2])[0]
        paired = model(*batch([a, b])[:2])[0]
    torch.testing.assert_close(single, paired, atol=1e-6, rtol=1e-6)


def test_gymnasium_contract():
    pytest.importorskip("gymnasium")
    from gymnasium.utils.env_checker import check_env
    from polymorph.gym_adapter import PolyWorldEnv
    check_env(PolyWorldEnv(), skip_render_check=True)


def test_released_receipt_is_available_and_hashed():
    from polymorph.lab import Lab
    lab = Lab(Path(__file__).resolve().parents[1] / "evidence/pilot-v1/receipt.json")
    assert lab.results()["available"]
    world = lab.world({"policy": "world-adaptive-101.pt", "seed":"3", "geometry":"hex"})
    assert len(world["frames"][0]["probabilities"]) == 7
    assert sum(world["frames"][0]["probabilities"]) == pytest.approx(1)


def test_supermix_adapter_rejects_unpinned_shard(tmp_path):
    from polymorph.supermix_data import cases
    (tmp_path / "test.jsonl.gz").write_bytes(b"unverified content")
    with pytest.raises(ValueError, match="checksum mismatch"):
        next(cases(tmp_path, "test"))

