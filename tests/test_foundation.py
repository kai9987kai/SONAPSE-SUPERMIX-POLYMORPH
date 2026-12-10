import pytest

from polymorph.polyworld import Spec, World, GEOMETRIES
from polymorph.polytext import sample, batch, SPLIT_START
from polymorph.polycurriculum import Curriculum
from polymorph.polyground import paired


@pytest.mark.parametrize("geometry", GEOMETRIES)
@pytest.mark.parametrize("size", [(4, 4), (8, 64), (16, 9)])
def test_seeded_world_has_playable_route(geometry, size):
    spec = Spec(*size, geometry=geometry, density=.32, switch_at=2)
    world = World(spec, 481)
    assert world.snapshot() == World(spec, 481).snapshot()
    assert len(world.observe()) == len(World(Spec(), 20).observe())
    while not world.done:
        action = world.route()[0]
        world.step(action)
    assert world.success


def test_torus_connects_across_boundary():
    world = World(Spec(8, 6, "torus", 0), 2)
    assert world.edges((0, 0))[3] == (7, 0)


def test_pair_has_executable_action_and_stable_provenance():
    world = World(Spec(), 17)
    pair = paired(world, "fr")
    assert pair["seed"] == 17
    assert pair["observation"] == world.observe()
    assert pair["action"] == world.route()[0]
    world.step(pair["action"])
    assert world.pos == tuple(pair["next_position"])


@pytest.mark.parametrize("lang", ["en", "es", "fr", "de", "it", "pt"])
def test_text_oracle_and_padding(lang):
    a = sample(SPLIT_START["train"] + 9, "train", lang, 64)
    b = sample(SPLIT_START["test"] + 9, "test", lang, 128)
    assert a.answer == next(value for key, value in reversed(a.records) if key == a.query)
    assert a.group != b.group
    assert set(a.template).isdisjoint(b.template)
    tokens, lengths, targets = batch([a, b])
    assert lengths.tolist() == [64, 128]
    assert not tokens[0, 64:].any()
    assert targets.tolist() == [a.answer, b.answer]


def test_text_rejects_seed_in_other_partition():
    with pytest.raises(ValueError):
        sample(SPLIT_START["test"], "train")


def test_curriculum_replays_all_buckets_and_resumes():
    import random
    c = Curriculum(("short", "long", "noisy"), "adaptive")
    for value in [0, 0, 1, 1]:
        c.record("long", value)
    probabilities = c.probabilities()
    assert probabilities["long"] > probabilities["short"]
    assert sum(probabilities.values()) == pytest.approx(1)
    assert min(probabilities.values()) >= .1
    replica = Curriculum(("short", "long", "noisy"), "adaptive")
    replica.restore(c.state())
    assert c.draw(random.Random(42)) == replica.draw(random.Random(42))

