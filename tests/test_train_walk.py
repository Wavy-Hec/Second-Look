"""Learning to walk: rewards, falls, and a policy that acts the same after it's saved."""

import numpy as np
import pytest

from second_look import go2, rooms

torch = pytest.importorskip("torch")
if not rooms.FOLDER.exists():
    pytest.skip("needs the rooms, see jobs/get_rooms.sh", allow_module_level=True)

from second_look import check_walk, train_walk  # noqa: E402

torch.set_num_threads(1)  # quicker for networks this small

STAND_STILL = np.zeros((8, 12))


@pytest.fixture
def robots():
    robots = train_walk.Robots(8)
    robots.order[:] = 0
    for _ in range(50):  # one second to settle
        robots.move(STAND_STILL, strict=0)
        robots.order[:] = 0
    return robots


def test_standing_still_pays_when_told_to_stand(robots):
    told_to_stand, _ = robots.move(STAND_STILL, strict=0)
    robots.order[:] = [1.0, 0]
    told_to_walk, _ = robots.move(STAND_STILL, strict=0)
    robots.order[:] = [0, 1.0]
    told_to_turn, _ = robots.move(STAND_STILL, strict=0)
    assert told_to_stand.min() > told_to_walk.max() + 1
    assert told_to_stand.min() > told_to_turn.max() + 0.5


def test_a_robot_that_falls_loses_points_and_starts_over(robots):
    robots.position[3, 2] = 0.1
    reward, fell = robots.move(STAND_STILL, strict=0)
    assert fell.tolist() == [number == 3 for number in range(8)]
    assert reward[3] == -5
    assert robots.position[3, 2] > 0.3


class Calm:
    """Randomness that never shoves a robot or gives it a new order."""

    def __init__(self):
        self.real = np.random.default_rng(0)
        self.uniform, self.normal = self.real.uniform, self.real.normal

    def random(self, count):
        return np.ones(count)


def test_training_moves_the_same_robot_as_the_rooms():
    robots = train_walk.Robots(4)
    robots.random = Calm()
    robots.order[:] = [[0.8, 0], [0.5, 1], [0, 0], [-0.2, -0.7]]
    dogs = []
    for number in range(4):
        dog = go2.Go2(robots.model)
        dog.data.qpos[:], dog.data.qvel[:] = robots.position[number], robots.velocity[number]
        dog.clock = robots.clock[number]
        dogs.append(dog)
    for _ in range(40):
        seen, _ = robots.observe()
        actions = go2.act(dogs[0].net, seen)
        for dog, order in zip(dogs, robots.order, strict=True):
            dog.move(order)
        robots.move(actions, strict=False)
        assert np.array([dog.action for dog in dogs]) == pytest.approx(actions, abs=1e-4)
        assert np.array([dog.data.qpos for dog in dogs]) == pytest.approx(robots.position, abs=1e-4)


def test_the_walk_in_models_earns_nearly_all_the_points():
    robots = train_walk.Robots(8)
    robots.random = Calm()
    robots.order[:] = [[0.8, 0], [0.5, 1], [0, 0], [0.3, -1]] * 2
    net = dict(np.load(go2.POLICY))
    points = []
    for _ in range(150):
        seen, _ = robots.observe()
        earned, fell = robots.move(go2.act(net, seen), strict=False)
        assert not fell.any()
        points.append(earned)
    # 4 would be perfect: 1.5 for speed, 1 for turning, 1.2 for its feet and 0.3 for not falling.
    # With two feet mixed up it earns 3.
    assert np.mean(points[50:], 0).min() > 3.3


class Scripted:
    """Robots with made-up points and falls, so the right answer can be worked out by hand."""

    def __init__(self, count):
        random = np.random.default_rng(0)
        size = (train_walk.DECISIONS + 1, count)
        self.seen, self.truth = random.normal(size=(*size, 46)), random.normal(size=(*size, 50))
        self.points, self.fell = random.normal(0, 50, size), random.random(size) < 0.15
        self.now = 0

    def observe(self):
        return self.seen[self.now], self.truth[self.now]

    def move(self, action, strict):
        self.now += 1
        return self.points[self.now - 1], self.fell[self.now - 1]


def test_a_move_is_judged_by_what_comes_after_it_until_a_fall():
    robots, moves = Scripted(5), train_walk.DECISIONS
    actor, critic = train_walk.network(46, 12), train_walk.network(50, 1)
    with torch.no_grad():
        played = train_walk.practice(robots, actor, critic, torch.zeros(12), strict=False)
        guess = critic(torch.as_tensor(np.float32(robots.truth)))[..., 0].numpy()

    # The long way: add up every later surprise, each one counting a bit less.
    better = np.zeros((moves, 5))
    for move, robot in np.ndindex(moves, 5):
        for later in range(move, moves):
            fell = robots.fell[later, robot]
            next_guess = 0 if fell else 0.99 * guess[later + 1, robot]
            surprise = 0.02 * robots.points[later, robot] + next_guess - guess[later, robot]
            better[move, robot] += (0.99 * 0.95) ** (later - move) * surprise
            if fell:
                break
    assert played["better"].numpy() == pytest.approx(better.ravel(), abs=1e-4)
    assert played["result"].numpy() == pytest.approx((better + guess[:moves]).ravel(), abs=1e-4)


class Toy:
    """Robots that see a number, and earn more the closer their actions are to it."""

    def __init__(self):
        self.random = np.random.default_rng(0)
        self.number = self.random.uniform(-1, 1, (64, 1))

    def observe(self):
        return np.repeat(self.number, 46, 1), np.repeat(self.number, 50, 1)

    def move(self, action, strict):
        points = 50 * np.exp(-((action - self.number) ** 2).mean(1))
        self.number = self.random.uniform(-1, 1, (64, 1))
        return points, np.zeros(64, bool)


def test_learning_brings_the_actions_closer_to_what_earns_points():
    torch.manual_seed(0)
    actor, critic = train_walk.network(46, 12), train_walk.network(50, 1)
    spread = torch.nn.Parameter(torch.full((12,), -0.4))
    optimizer = torch.optim.Adam([*actor.parameters(), *critic.parameters(), spread])
    numbers = torch.linspace(-1, 1, 9)[:, None]

    def distance():
        with torch.no_grad():
            return (actor(numbers.repeat(1, 46)) - numbers).abs().mean().item()

    robots, before = Toy(), distance()
    for _ in range(25):
        with torch.no_grad():
            played = train_walk.practice(robots, actor, critic, spread, strict=False)
        train_walk.learn(played, actor, critic, spread, optimizer)
    assert distance() < 0.8 * before


def test_the_saved_policy_acts_like_the_trained_one(tmp_path, monkeypatch):
    actor = train_walk.network(46, 12)
    monkeypatch.chdir(tmp_path)
    train_walk.save(actor)
    dog = go2.Go2(rooms.empty_ground().compile(), policy=train_walk.OUTPUT)
    order = np.array([0.7, -0.4])
    data = dog.data
    seen = go2.observe(
        data.qpos[3:7],
        data.qvel[3:6],
        order,
        data.qpos[dog.angle_spots],
        data.qvel[dog.speed_spots],
        dog.action,
        dog.clock,
    )
    with torch.no_grad():
        expected = actor(torch.as_tensor(np.float32(seen))).numpy()
    dog.move(order)
    assert dog.action == pytest.approx(expected, abs=1e-5)


def test_trains_and_checks_from_start_to_finish(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.argv", ["train_walk", "--robots", "8", "--rounds", "2"])
    train_walk.main()
    monkeypatch.setattr(check_walk, "SPEEDS", [0.5])
    monkeypatch.setattr(check_walk, "TURNS", [30])
    monkeypatch.setattr("sys.argv", ["check_walk", str(train_walk.OUTPUT)])
    check_walk.main()
    assert "0.5 m/s,  30 deg/s" in capsys.readouterr().out
    assert (tmp_path / "outputs/check_walk.png").stat().st_size > 10_000
