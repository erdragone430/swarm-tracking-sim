import numpy as np

from swarmtrack.association.gating import gate
from swarmtrack.association.gnn import associate
from swarmtrack.tracking.track import Track


class Tracker:
    def __init__(
        self,
        sensor,
        F,
        Q,
        filter_cls,
        gamma,
        P0,
        n_confirm=3,
        max_miss_tentative=2,
        max_miss_confirmed=5,
    ):

        self.sensor, self.F, self.Q = sensor, F, Q
        self.filter_cls, self.gamma, self.P0 = filter_cls, gamma, P0
        self.n_confirm = n_confirm
        self.max_miss_t, self.max_miss_c = max_miss_tentative, max_miss_confirmed
        self.tracks = []
        self.next_id = 0

    def step(self, Z):

        for t in self.tracks:
            t.kf.predict(self.F, self.Q)

        T, M = len(self.tracks), len(Z)
        d2 = np.zeros((T, M))
        mask = np.zeros((T, M), dtype=bool)
        for i, t in enumerate(self.tracks):
            z_pred, S = t.kf.predict_measurement(self.sensor)
            d2[i], mask[i] = gate(Z, z_pred, S, self.gamma)

        pairs, free_tracks, free_meas = associate(d2, mask)

        for i, j in pairs:
            self.tracks[i].kf.update(Z[j], self.sensor)
            self.tracks[i].register_hit(self.n_confirm)

        for i in free_tracks:
            self.tracks[i].register_miss()

        self.tracks = [t for t in self.tracks if not t.is_dead(self.max_miss_t, self.max_miss_c)]

        for j in free_meas:
            x0 = np.concatenate([self.sensor.to_cartesian(Z[j]), np.zeros(3)])
            self.tracks.append(Track(self.next_id, self.filter_cls(x0, self.P0.copy())))
            self.next_id += 1

    def confirmed(self):
        return [t for t in self.tracks if t.status == "confirmed"]
