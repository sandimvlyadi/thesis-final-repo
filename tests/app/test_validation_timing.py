"""Active and idle time from the event log."""

from __future__ import annotations

import pytest

from validation.timing import joint_times, phase_time


def _ev(t, kind='heartbeat', joint=None, phase=1, hand=1, session='s1'):
    return {'server_ts': float(t), 'kind': kind, 'joint': joint, 'phase': phase, 'hand_id': hand, 'session': session}


def test_gaps_over_threshold_are_idle_whole():
    ev = [_ev(0, 'open_hand'), _ev(15), _ev(30), _ev(330), _ev(345)]  # one 300 s pause
    t = phase_time(ev, 1, 1, threshold=120)
    assert (t.total, t.active, t.idle, t.idle_episodes) == (345, 45, 300, 1)
    t = phase_time(ev, 1, 1, threshold=300)  # sensitivity: the pause now counts as work
    assert (t.active, t.idle, t.idle_episodes) == (345, 0, 0)


def test_hidden_tab_is_always_idle():
    ev = [_ev(0, 'open_hand'), _ev(10, 'hidden'), _ev(20, 'shown'), _ev(35)]
    t = phase_time(ev, 1, 1)
    assert (t.active, t.idle, t.idle_episodes) == (25, 10, 1)


def test_other_hands_phases_and_sessions():
    ev = [_ev(0, 'open_hand'), _ev(10, session='s2'), _ev(20, phase=2), _ev(5, hand=2), _ev(30)]
    t = phase_time(ev, 1, 1)
    assert (t.total, t.n_signals, t.sessions) == (30, 3, 2)
    assert phase_time(ev, 1, 2).total == 0
    assert phase_time([], 1, 1).n_signals == 0


def test_joint_time_runs_from_opening_to_last_answer():
    ev = [
        _ev(0, 'open_hand'),
        _ev(10, 'open_joint', 'A'),
        _ev(25, 'heartbeat', 'A'),
        _ev(30, 'score', 'A'),  # A: 10 -> 30 = 20 s
        _ev(40, 'heartbeat', 'A'),  # looking at A after its last answer: not counted
        _ev(50, 'open_joint', 'B'),
        _ev(500, 'score', 'B'),  # 450 s gap: idle, not counted
        _ev(510, 'score', 'B'),  # B: 500 -> 510 = 10 s
        _ev(520, 'open_joint', 'A'),
        _ev(526, 'score', 'A'),  # A again: +6 s
    ]
    assert joint_times(ev, 1, 1) == pytest.approx({'A': 26.0, 'B': 10.0})


def test_phase2_answers_are_reviews():
    ev = [_ev(0, 'open_joint', 'A', phase=2), _ev(8, 'review', 'A', phase=2), _ev(12, 'score', 'A', phase=2)]
    assert joint_times(ev, 1, 2) == {'A': 8.0}


def test_guide_time_is_counted_apart():
    ev = [
        _ev(0, 'open_hand'),
        _ev(5, 'tour_start'),
        _ev(20, 'heartbeat'),
        _ev(40, 'tour_end'),
        _ev(50, 'open_joint', 'IP'),
        _ev(60, 'score', 'IP'),
    ]
    t = phase_time(ev, 1, 1)
    assert (t.active, t.guide, t.idle) == (25.0, 35.0, 0.0)
    assert joint_times(ev, 1, 1) == {'IP': 10.0}


def test_guide_without_end_stops_at_the_next_answer():
    ev = [_ev(0, 'tour_start'), _ev(30, 'heartbeat'), _ev(50, 'open_joint', 'IP'), _ev(70, 'score', 'IP')]
    t = phase_time(ev, 1, 1)
    assert (t.guide, t.active) == (50.0, 20.0)
