import numpy as np
import pytest


def _greedy_match(weights, cap, consent, escalated):
    n, m, A = weights.shape
    z = np.zeros((n, m, A), dtype=int)
    cap = cap.copy()
    for i in range(n):
        if escalated[i]:
            continue
        for a in range(A):
            if not consent[i, a]:
                continue
            best_j, best_w = -1, -1.0
            for j in range(m):
                if cap[j] > 0 and weights[i, j, a] > best_w:
                    best_j, best_w = j, weights[i, j, a]
            if best_j >= 0 and best_w > 0:
                z[i, best_j, a] = 1
                cap[best_j] -= 1
    return z


def test_one_helper_per_receiver_action():
    rng = np.random.default_rng(0)
    n, m, A = 10, 5, 4
    W = rng.uniform(0, 1, (n, m, A))
    cap = np.ones(m, dtype=int) * 3
    consent = np.ones((n, A), dtype=int)
    escalated = np.zeros(n, dtype=int)
    z = _greedy_match(W, cap, consent, escalated)
    for i in range(n):
        for a in range(A):
            assert z[i, :, a].sum() <= 1


def test_capacity_not_exceeded():
    rng = np.random.default_rng(1)
    n, m, A = 20, 4, 3
    W = rng.uniform(0, 1, (n, m, A))
    cap = np.array([2, 2, 2, 2])
    consent = np.ones((n, A), dtype=int)
    escalated = np.zeros(n, dtype=int)
    z = _greedy_match(W, cap, consent, escalated)
    for j in range(m):
        assert z[:, j, :].sum() <= cap[j]


def test_escalated_receiver_never_matched():
    rng = np.random.default_rng(2)
    n, m, A = 8, 3, 2
    W = rng.uniform(0, 1, (n, m, A))
    cap = np.ones(m, dtype=int) * 5
    consent = np.ones((n, A), dtype=int)
    escalated = np.array([1, 0, 1, 0, 0, 1, 0, 0])
    z = _greedy_match(W, cap, consent, escalated)
    for i in np.where(escalated)[0]:
        assert z[i].sum() == 0


def test_opportunity_tuple_fits_48_bytes():
    import struct
    packed = struct.pack("!I B f f 4s I", 12345, 2, 0.75, 0.82, b"1234", 1700000000)
    assert len(packed) <= 48
