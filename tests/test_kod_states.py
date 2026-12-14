import numpy as np
import pytest

NEED_WEIGHTS = {d: 0.2 for d in ["phy", "psy", "emo", "inf", "prac"]}
ACTION_MAP_EMO = {"phy": 0, "psy": 1, "emo": 1, "inf": 0, "prac": 0}
THRESHOLD_NEED, THRESHOLD_OPP = 0.2, 0.5


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _opportunity_score(U, action_map, consent=1, feasibility=1.0, escalated=0, K0=0.0, sharpness=3.0):
    s = sum(action_map.get(d, 0) * NEED_WEIGHTS[d] * U[d] for d in U)
    return float((1 - escalated) * consent * feasibility * _sigmoid(sharpness * (s - K0)))


def _detection_state(U, escalated, consent, score):
    if escalated:
        return "Escalate"
    if max(U.values()) < THRESHOLD_NEED:
        return "Satisfied"
    if consent == 0:
        return "Declined"
    if score >= THRESHOLD_OPP:
        return "Opportunity"
    return "Monitor"


def test_escalate_takes_priority():
    U = {"phy": 0.9, "psy": 0.8, "emo": 0.7, "inf": 0.5, "prac": 0.6}
    score = _opportunity_score(U, ACTION_MAP_EMO, escalated=1)
    assert _detection_state(U, escalated=1, consent=1, score=score) == "Escalate"


def test_satisfied_when_all_needs_below_threshold():
    U = {"phy": 0.05, "psy": 0.05, "emo": 0.05, "inf": 0.05, "prac": 0.05}
    score = _opportunity_score(U, ACTION_MAP_EMO)
    assert _detection_state(U, escalated=0, consent=1, score=score) == "Satisfied"


def test_declined_when_no_consent():
    U = {"phy": 0.0, "psy": 0.7, "emo": 0.6, "inf": 0.0, "prac": 0.0}
    score = _opportunity_score(U, ACTION_MAP_EMO, consent=0)
    assert _detection_state(U, escalated=0, consent=0, score=score) == "Declined"


def test_opportunity_with_high_unmet_need():
    U = {"phy": 0.0, "psy": 0.9, "emo": 0.85, "inf": 0.0, "prac": 0.0}
    score = _opportunity_score(U, ACTION_MAP_EMO, consent=1, feasibility=1.0)
    assert _detection_state(U, escalated=0, consent=1, score=score) == "Opportunity"


def test_monitor_with_marginal_need():
    U = {"phy": 0.0, "psy": 0.22, "emo": 0.21, "inf": 0.0, "prac": 0.0}
    score = _opportunity_score(U, ACTION_MAP_EMO, consent=1, feasibility=0.05)
    assert _detection_state(U, escalated=0, consent=1, score=score) in ("Monitor", "Satisfied")


def test_escalated_score_is_zero():
    U = {"phy": 0.9, "psy": 0.9, "emo": 0.9, "inf": 0.9, "prac": 0.9}
    assert _opportunity_score(U, ACTION_MAP_EMO, escalated=1) == 0.0
