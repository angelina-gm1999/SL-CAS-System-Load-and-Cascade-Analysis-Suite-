import numpy as np

from slcascore.detection.risk_clusters import find_risk_clusters


def test_no_clusters_when_scores_below_threshold():
    W = np.array([
        [0, 1],
        [1, 0],
    ])
    scores = np.array([0.1, 0.2])

    clusters = find_risk_clusters(W, scores, score_threshold=0.5)
    assert clusters == []


def test_single_cluster_all_connected():
    W = np.array([
        [0, 1, 0],
        [1, 0, 1],
        [0, 1, 0],
    ])
    scores = np.array([0.8, 0.9, 0.85])

    clusters = find_risk_clusters(W, scores, score_threshold=0.7, min_size=2)
    assert len(clusters) == 1
    c = clusters[0]
    assert set(c["nodes"]) == {0, 1, 2}
    assert 0.8 <= c["mean_score"] <= 0.9
    assert abs(c["max_score"] - 0.9) < 1e-9


def test_two_separate_clusters():
    # Two disconnected components: (0-1) and (2-3)
    W = np.array([
        [0, 1, 0, 0],
        [1, 0, 0, 0],
        [0, 0, 0, 1],
        [0, 0, 1, 0],
    ])
    scores = np.array([0.9, 0.8, 0.95, 0.7])

    clusters = find_risk_clusters(W, scores, score_threshold=0.75, min_size=2)
    assert len(clusters) == 2

    cluster_nodes = [set(c["nodes"]) for c in clusters]
    assert {0, 1} in cluster_nodes
    assert {2, 3} in cluster_nodes
