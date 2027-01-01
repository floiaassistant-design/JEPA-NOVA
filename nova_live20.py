"""Experimental single-exit tracker. No labels or serialized traces at inference."""
from nova_border20 import Forecast
from nova_motion20 import coordinate, costs
from nova_return20 import inward, match, patch


class ReturnSearch:
    """Track first hits separately, retaining only the preceding frame."""
    def __init__(self, initial, anchor, side, tangent):
        self.template = patch(initial, anchor, 24, 4)
        self.side = side
        self.tangent = tangent
        self.prev_frame = self.prev = None
        self.hits = {}

    def step(self, t, rgb):
        point = match(rgb, self.template, self.side, self.tangent)
        xy = coordinate(point, self.side) if point is not None else None
        if xy is not None:
            self.hits.setdefault('first', (t, xy))
        if inward(self.prev, point):
            self.hits.setdefault('inward', (t, xy))
            stationary, moved = costs(self.prev_frame, rgb, self.prev, point, self.side)
            if moved < stationary:
                self.hits.setdefault('verified', (t, xy))
        self.prev_frame, self.prev = rgb, point
        return xy


class LiveExit:
    """Contiguous RGB frames at 640x360. Caller keeps supplied arrays immutable."""
    def __init__(self, t, initial, anchor):
        self.forecast = Forecast(t, initial, anchor)
        self.t = t
        self.search = None

    @property
    def hits(self):
        return {} if self.search is None else self.search.hits.copy()

    def step(self, t, rgb):
        if t != self.t+1 or rgb.shape != (360,640,3):
            raise ValueError('Expected consecutive 640x360 RGB frames')
        self.t = t
        f = self.forecast
        active = f.step(t, rgb)
        candidate = None
        alarm = False
        if active:
            if self.search is None:
                side = f.border.side
                tangent = f.border.xy[1 if side < 2 else 0]
                self.search = ReturnSearch(f.initial, f.anchor, side, tangent)
            candidate = self.search.step(t, rgb)
            alarm = f.border.support(rgb)[2] < .10
        flags = {name:alarm and name not in self.hits for name in ('first','inward','verified')}
        return dict(persistent=active, joint=alarm, **flags), candidate
