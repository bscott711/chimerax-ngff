"""schedule: which time points to keep ready, and the direction of travel."""

import pytest
from cxngff import schedule


def test_offset_goes_the_short_way_round():
    assert schedule.offset(3, 1, 10) == 2
    assert schedule.offset(1, 3, 10) == -2
    assert schedule.offset(9, 1, 10) == -2  # wraps backwards
    assert schedule.offset(1, 9, 10) == 2  # wraps forwards


def test_ahead_is_needed_before_behind():
    nt, cur = 100, 50
    assert schedule.score(cur, cur, 1, nt) == 0
    assert schedule.score(51, cur, 1, nt) < schedule.score(49, cur, 1, nt)
    # Travelling backwards the roles swap.
    assert schedule.score(49, cur, -1, nt) < schedule.score(51, cur, -1, nt)


def test_wanted_starts_with_current_then_ahead_two_to_one():
    w = schedule.wanted(50, 1, 100, 9)
    assert w[0] == 50
    assert len(w) == 9 and len(set(w)) == 9
    ahead = sorted(t for t in w if t > 50)
    behind = sorted(t for t in w if t < 50)
    assert ahead == [51, 52, 53, 54, 55, 56] and behind == [48, 49]


def test_wanted_wraps_round_the_series():
    w = schedule.wanted(98, 1, 100, 6)
    assert w[:3] == [98, 99, 0]
    assert set(w) == {98, 99, 0, 1, 97, 2} or set(w) == {98, 99, 0, 1, 2, 97}


def test_wanted_is_capped_by_series_and_capacity():
    assert sorted(schedule.wanted(2, 1, 5, 100)) == [0, 1, 2, 3, 4]
    assert schedule.wanted(2, 1, 5, 0) == []
    assert schedule.wanted(0, 1, 0, 3) == []
    assert schedule.wanted(3, 1, 5, 1) == [3]


def test_direction_follows_small_steps_and_ignores_jumps():
    d = schedule.Direction(100)
    assert d.update(10) == 1
    assert d.update(9) == -1
    assert d.update(8) == -1
    assert d.update(70) == -1  # a drag of the slider: keep the direction
    assert d.update(71) == 1


def test_playing_needs_a_streak():
    d = schedule.Direction(100)
    for t in (1, 2, 3):
        d.update(t)
    assert not d.playing  # two moves
    d.update(4)
    assert d.playing
    d.update(50)  # jump
    assert not d.playing
    d.update(51)
    d.update(50)  # reverses: streak restarts
    assert not d.playing


@pytest.mark.parametrize("nt", [1, 2, 3])
def test_tiny_series(nt):
    d = schedule.Direction(nt)
    for t in range(nt):
        d.update(t)
    assert sorted(schedule.wanted(0, d.direction, nt, 10)) == list(range(nt))


def test_resident_plan_is_none_when_the_loop_fits():
    assert schedule.resident_plan(5, 1, 100, 100) is None
    assert schedule.resident_plan(5, 1, 100, 120) is None
    assert (
        schedule.resident_plan(20, 1, 100, 50, loop=(10, 59)) is None
    )  # 50 time points, room for 50
    assert schedule.resident_plan(5, 1, 100, 81, loop=(10, 59)) is None
    assert schedule.resident_plan(90, 1, 100, 81, loop=(10, 59)) is None  # cur outside the loop


def test_resident_plan_keeps_the_start_of_the_loop_and_streams_the_rest():
    plan = schedule.resident_plan(50, 1, 100, 81)
    assert len(plan) == 80 and len(set(plan)) == 80
    assert plan[0] == 50
    assert plan[1:9] == list(range(72, 80))  # the stream window ahead, not resident
    assert plan[9:] == list(range(51, 72)) + list(range(0, 50))  # the resident ones, steps ahead
    plan = schedule.resident_plan(72, 1, 100, 81)
    assert plan == [72] + list(range(73, 81)) + list(range(0, 72))
    assert len(plan) == 81


def test_resident_plan_streams_round_the_loop():
    plan = schedule.resident_plan(95, 1, 100, 81)
    assert plan[:9] == [95, 96, 97, 98, 99, 72, 73, 74, 75]


def test_resident_plan_holds_the_resident_set_and_the_capacity_for_every_cur():
    for cur in range(100):
        plan = schedule.resident_plan(cur, 1, 100, 81)
        assert len(plan) <= 81 and len(set(plan)) == len(plan)
        assert plan[0] == cur
        assert set(range(72)) <= set(plan)
        assert len(set(plan) - set(range(72))) <= 9  # the shown one and the stream window


def test_resident_plan_mirrors_going_backwards():
    plan = schedule.resident_plan(50, -1, 100, 81)
    assert set(range(28, 100)) <= set(plan)  # the resident set counts from the end
    assert plan[:9] == [50] + list(range(27, 19, -1))
    for cur in range(100):
        plan = schedule.resident_plan(cur, -1, 100, 81)
        assert len(plan) <= 81 and set(range(28, 100)) <= set(plan)


def test_resident_plan_of_a_loop_in_the_series():
    plan = schedule.resident_plan(30, 1, 100, 40, loop=(10, 59))
    assert set(plan) <= set(range(10, 60))
    assert set(range(10, 10 + 40 - 8 - 1)) <= set(plan)  # 10-40 resident
    assert plan[0] == 30 and len(plan) <= 40
    plan = schedule.resident_plan(30, -1, 100, 40, loop=(10, 59))
    assert set(range(59 - 31 + 1, 60)) <= set(plan)


def test_resident_plan_stream_is_a_quarter_of_a_small_capacity_at_most():
    plan = schedule.resident_plan(0, 1, 100, 12)
    assert len(plan) <= 12
    assert plan[:4] == [0, 8, 9, 10]  # stream = 12 // 4 = 3, resident = 8


def test_wanted_forward_first_goes_ahead_all_the_way_round():
    assert schedule.wanted(0, 1, 100, 100, forward_first=True) == list(range(100))
    assert schedule.wanted(30, 1, 100, 100, forward_first=True) == list(range(30, 100)) + list(
        range(30)
    )
    assert schedule.wanted(30, -1, 100, 100, forward_first=True) == list(range(30, -1, -1)) + list(
        range(99, 30, -1)
    )
    # default unchanged: behind costs double
    assert schedule.wanted(30, 1, 100, 100)[:3] == [30, 31, 32]
    assert schedule.wanted(30, 1, 100, 100) != schedule.wanted(30, 1, 100, 100, forward_first=True)


def test_resident_set_survives_three_passes_through_a_cache_of_the_capacity():
    nt, cap = 100, 81
    cache = set()
    evicted_late = []
    for step in range(3 * nt):
        cur = step % nt
        plan = schedule.resident_plan(cur, 1, nt, cap)
        rank = {t: i for i, t in enumerate(plan)}
        cache.add(cur)
        cache.update(plan)
        while len(cache) > cap:
            worst = max(
                cache, key=lambda t: rank.get(t, nt + schedule.score(t, cur, 1, nt, (0, nt - 1)))
            )
            cache.discard(worst)
            if step >= nt and worst < 72:
                evicted_late.append((step, worst))
    assert evicted_late == []
    assert set(range(72)) <= cache
