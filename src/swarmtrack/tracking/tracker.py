import numpy as np
from scipy.stats import chi2

from swarmtrack.association import kernels
from swarmtrack.association.fast import KDTreePregate, batch_gate, component_assignment
from swarmtrack.association.gating import gate
from swarmtrack.association.gnn import associate, associate_with_miss
from swarmtrack.association.jpda import jpda_betas, pda_update
from swarmtrack.estimation.imm import IMMFilter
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
        motion=None,
        association="gnn",
        jpda_cap=10_000,
        fast=False,
        gate_kernel=None,
    ):
        """filter_cls: a class or any callable (x0, P0) -> filter, e.g. an IMM factory.
        gamma: gate threshold on d2; None uses chi2(0.99, dim_z) of each scan's sensor.
        initiator: None starts a track from every unassociated measurement at its
        position with zero velocity and covariance P0 (single-point init); otherwise an
        object whose ``step(Z_free)`` returns new (x0, P0) pairs, e.g. TwoPointInitiator.
        A dict {sensor id: initiator} gives each sensor its own (multi-sensor); a sensor
        missing from the dict falls back to single-point births if it has to_cartesian.
        gnn_cost: "d2" assigns on the squared Mahalanobis distance; "nll" on the Gaussian
        negative log-likelihood d2 + ln|2 pi S| (penalizes uncertain tracks); "lr" on
        the log-likelihood ratio against "track missed + measurement is clutter", using
        the sensor's pd and clutter_density() (pairs are only made when they beat that).
        association: "gnn" (one measurement per track) or "jpda" (exact per gate cluster;
        clusters with more than jpda_cap joint events fall back to GNN, counted in
        ``stats``). JPDA needs filters with ``gain`` (EKF/UKF, not the IMM).
        fast: KD-tree pre-gate (sensors with to_cartesian), vectorized gating and
        per-component assignment (``association/fast.py``); the loops are the reference.
        gate_kernel: None (per-track gating as above) or a batched kernel from
        ``association/kernels.py`` ("auto", "numpy", "cpp", "python") that gates all
        tracks against all measurements in one call.
        motion: callable dt -> (F, Q) for timestamped scans (``step(..., t=...)``); without
        it only the fixed F, Q are available.
        """
        if gnn_cost not in ("d2", "nll", "lr"):
            raise ValueError(f"unknown gnn_cost {gnn_cost!r}; expected 'd2', 'nll' or 'lr'")
        if association not in ("gnn", "jpda"):
            raise ValueError(f"unknown association {association!r}; expected 'gnn' or 'jpda'")

        self.sensor, self.F, self.Q = sensor, F, Q
        self.filter_cls, self.gamma, self.P0 = filter_cls, gamma, P0
        self.n_confirm = n_confirm
        self.max_miss_t, self.max_miss_c = max_miss_tentative, max_miss_confirmed
        self.initiator = initiator
        self.gnn_cost = gnn_cost
        self.motion = motion
        self.association, self.jpda_cap, self.fast = association, jpda_cap, fast
        self.gate_kernel = None if gate_kernel is None else kernels.resolve(gate_kernel)
        self.stats = {"clusters": 0, "fallbacks": 0}  # JPDA clusters with measurements
        self.tracks = []
        self.next_id = 0
        self.t = None  # time of the last processed scan (timestamped mode)

    def _predict_all(self, dt):
        if dt is None:
            F, Q = self.F, self.Q
        elif dt == 0:
            return  # a second scan at the same time: nothing to predict
        else:
            F, Q = self.motion(dt)
        for t in self.tracks:
            if isinstance(t.kf, IMMFilter):
                t.kf.predict(dt=dt)
            else:
                t.kf.predict(F, Q)

    def advance(self, t):
        """Predict every track to time t without a scan."""
        if self.t is not None:
            self._predict_all(t - self.t)
        self.t = t

    def step(self, Z, sensor=None, t=None):
        """Process one scan Z of ``sensor`` (default: the tracker's sensor).

        t: scan time. None keeps the fixed-step mode (predict with F, Q every call);
        with t, tracks are predicted by motion(t - previous scan time), so scans of
        several sensors are processed in time order. Misses count only for tracks in
        the sensor's field of view; only sensors with ``to_cartesian`` start tracks.
        """
        sensor = self.sensor if sensor is None else sensor
        if t is None:
            self._predict_all(None)
        else:
            self.advance(t)

        gamma = chi2.ppf(0.99, sensor.dim_z) if self.gamma is None else self.gamma
        T, M = len(self.tracks), len(Z)
        d2 = np.zeros((T, M))
        mask = np.zeros((T, M), dtype=bool)
        log_det = np.zeros(T)
        pre = None
        if self.gate_kernel is not None and T:
            preds = [t.kf.predict_measurement(sensor) for t in self.tracks]
            d2, log_det = self.gate_kernel(
                Z,
                np.array([p[0] for p in preds]),
                np.array([p[1] for p in preds]),
                sensor.angle_idx,
            )
            mask = d2 < gamma
        elif self.fast and hasattr(sensor, "to_cartesian"):
            pre = KDTreePregate(sensor, Z)
        for i, t in enumerate(self.tracks if self.gate_kernel is None else []):
            z_pred, S = t.kf.predict_measurement(sensor)
            if self.fast:
                cand = None if pre is None else pre.candidates(z_pred, S, gamma)
                d2[i], mask[i] = batch_gate(Z, z_pred, S, gamma, sensor.angle_idx, cand)
            else:
                d2[i], mask[i] = gate(Z, z_pred, S, gamma, sensor.angle_idx)
            log_det[i] = np.linalg.slogdet(2 * np.pi * S)[1]

        cost = d2 + log_det[:, None] if self.gnn_cost == "nll" else d2
        if self.gnn_cost == "lr" or self.association == "jpda":
            log_g = -0.5 * d2 - 0.5 * log_det[:, None]  # log N(y; 0, S)
        if self.association == "jpda":
            beta, n_c, n_f = jpda_betas(
                log_g,
                mask,
                sensor.pd,
                sensor.clutter_density(),
                cap=self.jpda_cap,
                fallback_cost=cost,
            )
            self.stats["clusters"] += n_c
            self.stats["fallbacks"] += n_f
            # hard decisions for track management and initiation
            for i, t in enumerate(self.tracks):
                pda_update(t.kf, sensor, Z, beta[i])
                if beta[i, 0] < 0.5:
                    t.register_hit(self.n_confirm)
                elif sensor.in_fov(t.kf.x):
                    t.register_miss()
            free_meas = [j for j in range(M) if beta[:, 1 + j].sum() < 0.5]
        else:
            if self.gnn_cost == "lr":
                log_lr = (
                    np.log(sensor.pd)
                    + log_g
                    - np.log(max(sensor.clutter_density(), 1e-300))
                    - np.log(max(1.0 - sensor.pd * 0.99, 1e-300))
                )
                pairs, free_tracks, free_meas = associate_with_miss(-log_lr, mask)
            elif self.fast:
                pairs, free_tracks, free_meas = component_assignment(cost, mask)
            else:
                pairs, free_tracks, free_meas = associate(cost, mask)

            for i, j in pairs:
                self.tracks[i].kf.update(Z[j], sensor)
                self.tracks[i].register_hit(self.n_confirm)

            for i in free_tracks:
                if sensor.in_fov(self.tracks[i].kf.x):
                    self.tracks[i].register_miss()

        self.tracks = [t for t in self.tracks if not t.is_dead(self.max_miss_t, self.max_miss_c)]

        initiator = self.initiator
        if isinstance(initiator, dict):
            initiator = initiator.get(sensor.id)
        if initiator is not None:
            for x0, P0 in initiator.step(Z[free_meas], sensor=sensor):
                self._add_track(x0, P0, hits=2)
        elif hasattr(sensor, "to_cartesian"):  # bearing-only sensors cannot start alone
            for j in free_meas:
                x0 = np.concatenate([sensor.to_cartesian(Z[j]), np.zeros(3)])
                self._add_track(x0, self.P0.copy(), hits=1)

    def _add_track(self, x0, P0, hits):
        track = Track(self.next_id, self.filter_cls(x0, P0), hits=hits)
        # Only two-point tracks (hits=2) can confirm at birth (n_confirm <= 2). Single-point
        # tracks keep the original rule: they confirm on a later hit, even with n_confirm=1.
        if hits > 1 and track.hits >= self.n_confirm:
            track.status = "confirmed"
        self.tracks.append(track)
        self.next_id += 1

    def import_track(self, x, P):
        """Add a confirmed track received from another node (decentralized tracking)."""
        self._add_track(x, P, hits=self.n_confirm)
        track = self.tracks[-1]
        track.status, track.imported = "confirmed", True
        return track

    def confirmed(self):
        return [t for t in self.tracks if t.status == "confirmed"]
