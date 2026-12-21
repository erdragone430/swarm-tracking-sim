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
        initiator=None,
        gnn_cost="d2",
    ):
        """filter_cls: a class or any callable (x0, P0) -> filter, e.g. an IMM factory.
        initiator: None starts a track from every unassociated measurement at its
        position with zero velocity and covariance P0 (single-point init); otherwise an
        object whose ``step(Z_free)`` returns new (x0, P0) pairs, e.g. TwoPointInitiator.
        gnn_cost: "d2" assigns on the squared Mahalanobis distance; "nll" on the Gaussian
        negative log-likelihood d2 + ln|2 pi S| (penalizes uncertain tracks).
        """
        if gnn_cost not in ("d2", "nll"):
            raise ValueError(f"unknown gnn_cost {gnn_cost!r}; expected 'd2' or 'nll'")

        self.sensor, self.F, self.Q = sensor, F, Q
        self.filter_cls, self.gamma, self.P0 = filter_cls, gamma, P0
        self.n_confirm = n_confirm
        self.max_miss_t, self.max_miss_c = max_miss_tentative, max_miss_confirmed
        self.initiator = initiator
        self.gnn_cost = gnn_cost
        self.tracks = []
        self.next_id = 0

    def step(self, Z):

        for t in self.tracks:
            t.kf.predict(self.F, self.Q)

        T, M = len(self.tracks), len(Z)
        d2 = np.zeros((T, M))
        mask = np.zeros((T, M), dtype=bool)
        log_det = np.zeros(T)
        for i, t in enumerate(self.tracks):
            z_pred, S = t.kf.predict_measurement(self.sensor)
            d2[i], mask[i] = gate(Z, z_pred, S, self.gamma, self.sensor.angle_idx)
            log_det[i] = np.linalg.slogdet(2 * np.pi * S)[1]

        cost = d2 + log_det[:, None] if self.gnn_cost == "nll" else d2
        pairs, free_tracks, free_meas = associate(cost, mask)

        for i, j in pairs:
            self.tracks[i].kf.update(Z[j], self.sensor)
            self.tracks[i].register_hit(self.n_confirm)

        for i in free_tracks:
            self.tracks[i].register_miss()

        self.tracks = [t for t in self.tracks if not t.is_dead(self.max_miss_t, self.max_miss_c)]

        if self.initiator is None:
            for j in free_meas:
                x0 = np.concatenate([self.sensor.to_cartesian(Z[j]), np.zeros(3)])
                self._add_track(x0, self.P0.copy(), hits=1)
        else:
            for x0, P0 in self.initiator.step(Z[free_meas]):
                self._add_track(x0, P0, hits=2)

    def _add_track(self, x0, P0, hits):
        track = Track(self.next_id, self.filter_cls(x0, P0), hits=hits)
        # Only two-point tracks (hits=2) can confirm at birth (n_confirm <= 2). Single-point
        # tracks keep the original rule: they confirm on a later hit, even with n_confirm=1.
        if hits > 1 and track.hits >= self.n_confirm:
            track.status = "confirmed"
        self.tracks.append(track)
        self.next_id += 1

    def confirmed(self):
        return [t for t in self.tracks if t.status == "confirmed"]
