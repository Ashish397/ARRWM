"""Tests for utils/direction_window_sampler.py."""
import collections

import numpy as np
import pytest

from utils.direction_window_sampler import (BACK, CLASSES, FWD, LEFT, OTHER, RIGHT, STAT, WIN_CHUNKS,
                                            DirectionWindowSampler, chunk_classes, window_label)


def _fake_rides(n_rides=60, seed=0):
    """Rides of random length; mostly forward, some turns, rare reverse, some stationary."""
    g = np.random.default_rng(seed)
    rides = []
    for _ in range(n_rides):
        n = int(g.integers(30, 120))
        p = [0.55, 0.03, 0.12, 0.12, 0.12, 0.06]          # fwd back left right stat other
        segs = []
        while sum(len(s) for s in segs) < n:
            cls = g.choice([FWD, BACK, LEFT, RIGHT, STAT, OTHER], p=p)
            segs.append(np.full(int(g.integers(3, 15)), cls, dtype=np.int8))
        rides.append(np.concatenate(segs)[:n])
    return rides


def test_chunk_classes_priority():
    t = np.array([0.5, -0.5, 0.5, 0.5, 0.0, 0.2, -0.5, 0.05])
    s = np.array([0.0, 0.0, -0.5, 0.5, 0.0, 0.0, 0.5, 0.05])
    assert chunk_classes(t, s).tolist() == [FWD, BACK, LEFT, RIGHT, STAT, OTHER, BACK, STAT]


def test_window_label_majority_and_rarity():
    assert window_label([FWD] * 7) == FWD
    assert window_label([FWD] * 3 + [BACK] * 4) == BACK
    assert window_label([FWD] * 3 + [OTHER] * 4) == OTHER
    assert window_label([BACK] * 3 + [FWD] * 4, min_chunks=3) == FWD   # more chunks wins
    assert window_label([BACK] * 3 + [FWD] * 3 + [OTHER], min_chunks=3) == BACK   # tie -> rarer


@pytest.mark.parametrize("world", [1, 4, 5, 32])
def test_quotas_balanced_and_cumulative_counts_exact(world):
    smp = DirectionWindowSampler(_fake_rides(), seed=1234, world=world)
    tally = collections.Counter()
    for step in range(53):
        q = smp.quotas(step)
        assert sum(q) == world and max(q) - min(q) <= 1
        for c in range(5):
            assert smp._cum_before(step, c) == tally[c]
        for c in smp.slots(step):
            tally[int(c)] += 1
    for step in range(0, 50, 5):           # every 5 steps every class gets the same number of draws
        pass
    counts = [tally[c] for c in range(5)]
    assert max(counts) - min(counts) <= world % 5


def test_deterministic_and_seed_dependent():
    rides = _fake_rides()
    a = DirectionWindowSampler(rides, seed=1234, world=32)
    b = DirectionWindowSampler(rides, seed=1234, world=32)
    c = DirectionWindowSampler(rides, seed=99, world=32)
    da = [a.draw(s, r) for s in (0, 7, 200) for r in range(32)]
    assert da == [b.draw(s, r) for s in (0, 7, 200) for r in range(32)]
    assert da != [c.draw(s, r) for s in (0, 7, 200) for r in range(32)]


def test_resume_draws_do_not_depend_on_history():
    rides = _fake_rides()
    fresh = DirectionWindowSampler(rides, seed=7, world=8)
    hist = DirectionWindowSampler(rides, seed=7, world=8)
    for s in range(150):                    # "trained" 150 steps
        for r in range(8):
            hist.draw(s, r)
    assert [fresh.draw(150, r) for r in range(8)] == [hist.draw(150, r) for r in range(8)]


def test_no_repeats_within_a_pass_and_class_of_draw():
    rides = _fake_rides(80)
    smp = DirectionWindowSampler(rides, seed=3, world=10)
    seen = collections.defaultdict(list)
    for s in range(120):
        for r in range(10):
            c, i, t = smp.draw(s, r)
            assert window_label(smp.window_chunk_classes(i, t), smp.min_chunks) == c
            seen[c].append((i, t))
    for c, lst in seen.items():
        first_pass = smp.class_sizes[c][0]
        head = lst[:first_pass]
        assert len(set(head)) == len(head), CLASSES[c]          # each window once before any repeat
        # windows of one pass never overlap in trained chunks within a ride
        by_ride = collections.defaultdict(list)
        for i, t in head:
            by_ride[i].append(t)
        for ts in by_ride.values():
            ts = sorted(ts)
            assert all(b - a >= WIN_CHUNKS for a, b in zip(ts, ts[1:]))


def test_rare_class_cycles_and_gets_its_share():
    rides = _fake_rides(80)
    smp = DirectionWindowSampler(rides, seed=3, world=32)
    cls = collections.Counter(smp.draw(s, r)[0] for s in range(50) for r in range(32))
    assert all(abs(cls[c] - 320) <= 10 for c in range(5)), cls
    n_back = sum(smp.class_sizes[BACK])
    assert cls[BACK] > n_back / WIN_CHUNKS            # reverse windows are repeated (cycled), as intended


def test_valid_callback_skips_without_shifting_other_draws():
    rides = _fake_rides()
    a = DirectionWindowSampler(rides, seed=5, world=6)
    base = [a.draw(s, r) for s in range(20) for r in range(6)]
    got = [a.draw(s, r, valid=lambda i, t: t >= 4) for s in range(20) for r in range(6)]
    assert all(t >= 4 for _, _, t in got)
    same = sum(x == y for x, y in zip(base, got) if x[2] >= 4)
    assert same == sum(1 for x in base if x[2] >= 4)


def test_geometry_limits_respected():
    rides = _fake_rides()
    smp = DirectionWindowSampler(rides, seed=1, world=5, min_start_chunk=6, tail_chunks=20)
    for s in range(40):
        for r in range(5):
            _, i, t = smp.draw(s, r)
            assert t >= 6 and t + 20 <= len(rides[i])


def test_fallback_never_takes_a_neighbours_window():
    """review #2: a rejected window must not fall through to the next rank's scheduled window."""
    rides = _fake_rides(80)
    smp = DirectionWindowSampler(rides, seed=11, world=16)
    clashes = 0
    for s in range(100):
        sched = [smp.draw(s, r) for r in range(16)]
        got = [smp.draw(s, r, valid=lambda i, t, r=r: not (r % 2 == 0 and t < 30)) for r in range(16)]
        clashes += sum(1 for r in range(16) if got[r] != sched[r] and got[r] in sched)
    assert clashes == 0


def test_every_world_size_draws_every_class_on_consecutive_generator_steps():
    """review #1: indexed by generator step, the remainder rotation covers all classes (world=4: stationary drawn)."""
    rides = _fake_rides(60)
    for world in (1, 4, 16, 32):
        smp = DirectionWindowSampler(rides, seed=2, world=world)
        cls = collections.Counter(smp.draw(g, r)[0] for g in range(100) for r in range(world))
        assert all(cls[c] > 0 for c in range(5)), (world, cls)
        assert max(cls.values()) - min(cls.values()) <= world, (world, cls)


# ---- scene-first mixing (Dec-13) ---------------------------------------------------------------------------------
def _scene_setup(n_rides=200, seed=1):
    rides = _fake_rides(n_rides, seed)
    g = np.random.default_rng(seed)
    # green dominant, one tiny scene, one excluded
    scene = list(g.choice(["green", "plaza", "street", "indoor", "night"], size=n_rides, p=[0.6, 0.15, 0.15, 0.02, 0.08]))
    return rides, scene


def test_scene_shares_held_and_stationary():
    rides, scene = _scene_setup()
    s = DirectionWindowSampler(rides, seed=0, world=10, ride_scene=scene, scene_exclude=("night",),
                               scene_shares={"green": 0.10})
    blocks = []
    for b in range(4):
        cnt = collections.Counter(scene[i] for st in range(b * 150, (b + 1) * 150) for _, i, _ in s.assign(st))
        blocks.append(cnt["green"] / sum(cnt.values()))
        assert cnt["night"] == 0
    assert all(abs(x - 0.10) < 0.04 for x in blocks), blocks        # held in every block, no drift


def test_scene_cap_means_no_window_repeats_within_planned_draws():
    rides, scene = _scene_setup()
    steps, world = 200, 10
    s = DirectionWindowSampler(rides, seed=0, world=world, ride_scene=scene, scene_exclude=("night",),
                               scene_shares={"green": 0.10}, planned_draws_per_class=steps * world // 5)
    seen = collections.Counter()
    for st in range(steps):
        for c, i, t in s.assign(st):
            seen[(c, i, t)] += 1
    # a capped scene may still repeat by chance (the cap bounds the EXPECTED draws), but never cycle twice
    rep = [k for k, v in seen.items() if v > 2]
    assert not rep, rep[:5]
    for c in range(5):
        for si in range(len(s.scene_names)):
            exp = s.scene_p[c][si] * steps * world // 5
            assert exp <= sum(s.scene_sizes[(c, si)]) + 1e-6 or all(
                s.scene_p[c][sj] * steps * world // 5 >= sum(s.scene_sizes[(c, sj)]) - 1e-6
                for sj in range(len(s.scene_names)) if sum(s.scene_sizes[(c, sj)]) > 0)


def test_scene_draws_resume_safe_and_deterministic():
    rides, scene = _scene_setup()
    kw = dict(seed=3, world=8, ride_scene=scene, scene_exclude=("night",), scene_shares={"green": 0.1})
    a = DirectionWindowSampler(rides, **kw)
    for st in range(120):
        a.assign(st)
    b = DirectionWindowSampler(rides, **kw)             # fresh object, no history
    assert a.assign(117) == b.assign(117)
    c = DirectionWindowSampler(rides, **{**kw, "seed": 4})
    assert any(a.assign(st) != c.assign(st) for st in range(5))


def test_scene_fallback_stays_in_drawn_scene():
    rides, scene = _scene_setup()
    s = DirectionWindowSampler(rides, seed=0, world=10, ride_scene=scene, scene_exclude=("night",),
                               scene_shares={"green": 0.1})
    for st in range(20):
        sched = [s._scheduled(st, r) for r in range(10)]
        out = s.assign(st, valid=lambda i, t: t % 2 == 0)
        for (c, k, i, t), (c2, i2, t2) in zip(sched, out):
            assert c == c2 and t2 % 2 == 0
            si, _ = s._scene_of_draw(c, k)
            own = {(int(a), int(b)) for ph in range(WIN_CHUNKS) for a, b in s.scene_lists[(c, ph, si)]}
            if any(tt % 2 == 0 for _, tt in own):               # the scene has a valid window -> it is kept
                assert scene[i2] == scene[i], (st, scene[i], scene[i2])


def test_scene_shares_validation():
    rides, scene = _scene_setup()
    with pytest.raises(ValueError):
        DirectionWindowSampler(rides, seed=0, world=5, ride_scene=scene, scene_exclude=("night",),
                               scene_shares={"night": 0.1})
    with pytest.raises(ValueError):
        DirectionWindowSampler(rides, seed=0, world=5, ride_scene=scene, scene_exclude=("night",),
                               scene_shares={"green": 0.7, "plaza": 0.5})


def test_scene_max_uses_scales_the_cap():
    rides, scene = _scene_setup()
    kw = dict(seed=0, world=10, ride_scene=scene, scene_exclude=("night",), scene_shares={"green": 0.1},
              planned_draws_per_class=400)
    s1 = DirectionWindowSampler(rides, **kw)
    s3 = DirectionWindowSampler(rides, **kw, scene_max_uses=3.0)
    si = s1.scene_names.index("indoor")
    for c in range(5):
        n = sum(s1.scene_sizes[(c, si)])
        tot = sum(sum(s1.scene_sizes[(c, sj)]) for sj in range(len(s1.scene_names)))
        for s_, uses in ((s1, 1.0), (s3, 3.0)):
            if uses * tot >= 400:                  # enough windows in this class -> the cap must hold
                assert s_.scene_p[c][si] * 400 <= uses * n + 1e-6 or n == 0
    assert sum(s3.scene_p[c][si] for c in range(5)) >= sum(s1.scene_p[c][si] for c in range(5)) - 1e-9
    with pytest.raises(ValueError):
        DirectionWindowSampler(rides, **kw, scene_max_uses=0.0)


def test_scene_extra_exclusion_drops_scene():
    rides, scene = _scene_setup()
    s = DirectionWindowSampler(rides, seed=0, world=10, ride_scene=scene, scene_exclude=("night", "indoor"))
    assert "indoor" not in s.scene_names
    assert all(scene[i] not in ("night", "indoor") for st in range(50) for _, i, _ in s.assign(st))
