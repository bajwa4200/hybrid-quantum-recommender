import numpy as np
from hqrecommender.core import recommend, classical_scores, quantum_phase_boost

def test_classical():
    u = np.array([1.0, 0])
    items = np.eye(2)
    assert classical_scores(u, items)[0] == 1

def test_recommend_k():
    u = np.array([1.0, 0.5])
    items = np.array([[1,0],[0,1],[1,1]])
    assert len(recommend(u, items, 2)) == 2

def test_boost_changes():
    s = np.array([1.0, 1.0])
    p = np.array([0.0, np.pi])
    assert not np.allclose(quantum_phase_boost(s, p), s)

def test_top_item():
    u = np.array([1.0, 0])
    items = np.array([[2,0],[0,1]])
    assert recommend(u, items, 1)[0] == 0

def test_order_length():
    assert len(recommend(np.ones(2), np.eye(3), 3)) == 3
