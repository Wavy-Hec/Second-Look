"""Learning to walk: rewards, falls, and a policy that acts the same after it's saved."""

import numpy as np
import pytest

from vlmrl import go2, scenes

torch = pytest.importorskip("torch")
if not scenes.FOLDER.exists():
    pytest.skip("needs the rooms, see jobs/get_rooms.sh", allow_module_level=True)

from vlmrl import check_walk, train_walk  # noqa: E402

STAND_STILL = np.zeros((8, 12))


@pytest.fixture
def robots():
    robots = train_walk.Robots(8)
    robots.command[:] = 0
    for _ in range(50):  # one second to settle
        robots.step(STAND_STILL, strict=0)
        robots.command[:] = 0
    return robots


def test_standing_still_pays_when_told_to_stand(robots):
    told_to_stand, _ = robots.step(STAND_STILL, strict=0)
    robots.command[:] = [1.0, 0]
    told_to_walk, _ = robots.step(STAND_STILL, strict=0)
    robots.command[:] = [0, 1.0]
    told_to_turn, _ = robots.step(STAND_STILL, strict=0)
    assert told_to_stand.min() > told_to_walk.max() + 1
    assert told_to_stand.min() > told_to_turn.max() + 0.5


def test_a_robot_that_falls_loses_points_and_starts_over(robots):
    robots.position[3, 2] = 0.1
    reward, fell = robots.step(STAND_STILL, strict=0)
    assert fell.tolist() == [number == 3 for number in range(8)]
    assert reward[3] == -5
    assert robots.position[3, 2] > 0.3


def test_the_saved_policy_acts_like_the_trained_one(tmp_path):
    actor = train_walk.network(46, 12)
    train_walk.save(actor, tmp_path / "walk.npz")
    dog = go2.Go2(scenes.empty_ground().compile(), policy=tmp_path / "walk.npz")
    order = np.array([0.7, -0.4])
    data = dog.data
    seen = go2.observe(
        data.qpos[3:7],
        data.qvel[3:6],
        order,
        data.qpos[dog.angles],
        data.qvel[dog.speeds],
        dog.action,
        dog.clock,
    )
    with torch.no_grad():
        expected = actor(torch.as_tensor(np.float32(seen))).numpy()
    dog.decide(order)
    assert dog.action == pytest.approx(expected, abs=1e-5)


def test_trains_and_checks_from_start_to_finish(tmp_path, monkeypatch, capsys):
    policy, chart = tmp_path / "walk.npz", tmp_path / "walk.png"
    options = ["--robots", "8", "--rounds", "2", "--output", str(policy)]
    monkeypatch.setattr("sys.argv", ["train_walk", *options])
    train_walk.main()
    monkeypatch.setattr(check_walk, "SPEEDS", [0.5])
    monkeypatch.setattr(check_walk, "TURNS", [30])
    monkeypatch.setattr("sys.argv", ["check_walk", str(policy), "--output", str(chart)])
    check_walk.main()
    assert "0.5 m/s,  30 deg/s" in capsys.readouterr().out
    assert chart.stat().st_size > 10_000
