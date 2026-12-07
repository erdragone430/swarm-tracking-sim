from swarmtrack.tracking.track import Track


def test_confirmation_and_deletion():
    t = Track(0, kf=None)
    assert t.status == "tentative"

    t.register_hit(n_confirm=3)
    assert t.status == "tentative"
    t.register_hit(n_confirm=3)
    assert t.status == "confirmed"

    for _ in range(4):
        t.register_miss()
    assert not t.is_dead(2, 5)
    t.register_miss()
    assert t.is_dead(2, 5)


def test_tentative_dies_faster():
    t = Track(1, kf=None)
    t.register_miss()
    assert not t.is_dead(2, 5)
    t.register_miss()
    assert t.is_dead(2, 5)
