class Track:
    def __init__(self, track_id, kf, hits=1):
        """hits: measurements already used to create the track (2 for two-point init)."""
        self.id = track_id
        self.kf = kf
        self.status = "tentative"
        self.hits = hits
        self.misses = 0
        self.imported = False  # received from another node (decentralized tracking)
        # evidence sharing (swarm/evidence.py): remote looks already counted, own looks that
        # hit the track while unconfirmed, and the neighbours' tracks it was matched with
        self.counted, self.own_hits, self.sources = set(), set(), set()

    def register_hit(self, n_confirm):
        self.hits += 1
        self.misses = 0
        if self.status == "tentative" and self.hits >= n_confirm:
            self.status = "confirmed"

    def register_miss(self):
        self.misses += 1

    def is_dead(self, max_miss_tentative, max_miss_confirmed):
        limit = max_miss_confirmed if self.status == "confirmed" else max_miss_tentative
        return self.misses >= limit
