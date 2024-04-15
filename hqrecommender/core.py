import numpy as np

def classical_scores(user: np.ndarray, items: np.ndarray) -> np.ndarray:
    user = np.asarray(user, dtype=float)
    items = np.atleast_2d(np.asarray(items, dtype=float))
    if items.shape[1] != len(user):
        items = items[:, : len(user)]
    return items @ user

def quantum_phase_boost(scores: np.ndarray, phases: np.ndarray) -> np.ndarray:
    return scores * (1 + 0.2 * np.cos(phases))

def recommend(user, items, top_k: int = 3) -> list[int]:
    user = np.asarray(user, dtype=float)
    items = np.atleast_2d(np.asarray(items, dtype=float))
    base = classical_scores(user, items)
    phases = np.linspace(0, np.pi, num=len(base))
    hybrid = quantum_phase_boost(base, phases)
    order = np.argsort(-hybrid)
    return order[:top_k].tolist()
