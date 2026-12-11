from swarmtrack.metrics.tracking_metrics import continuity, id_switches


def test_continuity_and_switches():
    alive = [{0, 1}, {0, 1}, {0, 1}, {0}]
    matches = [{0: 7, 1: 8}, {0: 7}, {0: 9, 1: 8}, {0: 9}]
    c = continuity(alive, matches)
    assert c[0] == 1.0
    assert abs(c[1] - 2 / 3) < 1e-9
    assert id_switches(matches) == 1
