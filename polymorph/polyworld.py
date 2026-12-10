"""Seeded lattice and portal worlds with fixed-size local observations."""
from collections import deque
from dataclasses import asdict, dataclass
from math import hypot
from random import Random

GEOMETRIES = ("rectangle", "ellipse", "island", "ring", "hex", "torus", "portal")
ACTIONS = ("north", "east", "south", "west", "northeast", "southwest", "portal")
OFFSETS = ((0, -1), (1, 0), (0, 1), (-1, 0), (1, -1), (-1, 1))
FEATURES = 2 * len(ACTIONS) + 25


@dataclass(frozen=True)
class Spec:
    width: int = 8
    height: int = 8
    geometry: str = "rectangle"
    density: float = .15
    switch_at: int | None = None
    noise: float = 0

    def __post_init__(self):
        if not (4 <= self.width <= 256 and 4 <= self.height <= 256):
            raise ValueError("dimensions must be in [4, 256]")
        if self.geometry not in GEOMETRIES:
            raise ValueError("unknown geometry")
        if not (0 <= self.density <= .65 and 0 <= self.noise <= 1):
            raise ValueError("invalid density or noise")
        if self.switch_at is not None and self.switch_at < 1:
            raise ValueError("switch_at must be positive")


class World:
    def __init__(self, spec, seed):
        self.spec, self.seed = spec, seed
        rng = Random(seed)
        self.phase = rng.uniform(0, 6.28)
        cells = [(x, y) for y in range(spec.height) for x in range(spec.width)
                 if self.contains((x, y))]
        self.portals = {}
        self.walls = set()
        self.gate = None
        left = min(x for x, _ in cells)
        right = max(x for x, _ in cells)
        self.start = rng.choice([p for p in cells if p[0] <= left + (right-left)//4])
        self.goal = rng.choice([p for p in cells if p[0] >= right - (right-left)//4])
        if self.start == self.goal:
            self.goal = next(p for p in cells if p != self.start)
        self.pos = self.start
        self.time = 0
        distances = self._distances(closed=False)
        if self.start not in distances:
            reachable = [p for p in cells if p != self.goal and p in distances]
            self.start = self.pos = rng.choice(reachable)
        protected = {self.start}
        point = self.start
        while point != self.goal:
            point = next(p for p in self.edges(point) if p is not None
                         and distances.get(p) == distances[point] - 1)
            protected.add(point)
        self.walls = {p for p in cells if p not in protected and rng.random() < spec.density}
        if spec.geometry == "portal":
            candidates = [p for p in cells if p not in self.walls]
            a, b = rng.sample(candidates, 2)
            self.portals = {a: b, b: a}
        if spec.switch_at is not None:
            candidates = [p for p in cells if p not in protected and p not in self.walls
                          and p not in self.portals]
            if candidates:
                self.gate = rng.choice(candidates)
            else:
                # Open an off-route cell initially so the scheduled closure still occurs.
                candidates = sorted(self.walls)
                if candidates:
                    self.gate = rng.choice(candidates)
                    self.walls.remove(self.gate)
        self.limit = max(20, 3 * len(protected), 3 * (spec.switch_at or 0))
        self.success = False
        self._maps = {}

    def contains(self, point):
        from math import atan2, sin
        x, y = point
        w, h = self.spec.width, self.spec.height
        if not (0 <= x < w and 0 <= y < h):
            return False
        shape = self.spec.geometry
        nx, ny = (2*x + 1-w)/w, (2*y + 1-h)/h
        radius = hypot(nx, ny)
        if shape == "ellipse":
            return radius <= 1
        if shape == "island":
            angle = atan2(ny, nx)
            return radius < .90 + .12 * sin(3 * angle + self.phase)
        if shape == "ring":
            return .25 <= radius <= 1
        if shape == "hex":
            return abs(nx + ny) <= 1.25
        return True

    @property
    def closed(self):
        return self.spec.switch_at is not None and self.time >= self.spec.switch_at

    @property
    def done(self):
        return self.success or self.time >= self.limit

    def edges(self, point, *, closed=None):
        closed = self.closed if closed is None else closed
        x, y = point
        found = []
        for dx, dy in OFFSETS[:6 if self.spec.geometry == "hex" else 4]:
            p = (x + dx, y + dy)
            if self.spec.geometry == "torus":
                p = (p[0] % self.spec.width, p[1] % self.spec.height)
            found.append(p if self.contains(p) and p not in self.walls
                         and (not closed or p != self.gate) else None)
        return tuple(found + [None] * (6-len(found)) + [self.portals.get(point)])

    def _distances(self, closed):
        distances = {self.goal: 0}
        queue = deque([self.goal])
        while queue:
            point = queue.popleft()
            for neighbour in self.edges(point, closed=closed):
                if neighbour is not None and neighbour not in distances:
                    distances[neighbour] = distances[point] + 1
                    queue.append(neighbour)
        return distances

    def route(self):
        if self.closed not in self._maps:
            self._maps[self.closed] = self._distances(self.closed)
        distances = self._maps[self.closed]
        path, point = [], self.pos
        for _ in range(self.spec.width * self.spec.height):
            if point == self.goal:
                return path
            options = [(distances[p], i, p) for i, p in enumerate(self.edges(point))
                       if p in distances]
            if not options or min(options)[0] >= distances.get(point, float("inf")):
                return []
            _, action, point = min(options)
            path.append(action)
        raise RuntimeError("planner exceeded finite world size")

    def _distance_to_goal(self, point):
        dx, dy = abs(point[0] - self.goal[0]), abs(point[1] - self.goal[1])
        if self.spec.geometry == "torus":
            dx, dy = min(dx, self.spec.width-dx), min(dy, self.spec.height-dy)
        return hypot(dx, dy)

    def observe(self):
        return self.observation(2)

    def observation(self, radius):
        if radius not in {1, 2, 3, 5}:
            raise ValueError("supported full fields are 3, 5, 7 and 11 cells")
        edges = self.edges(self.pos)
        distance = self._distance_to_goal(self.pos)
        progress = [0 if p is None else max(-1, min(1, distance-self._distance_to_goal(p)))
                    for p in edges]
        field = []
        x, y = self.pos
        for dy in range(-radius, radius+1):
            for dx in range(-radius, radius+1):
                p = (x+dx, y+dy)
                if self.spec.geometry == "torus":
                    p = (p[0] % self.spec.width, p[1] % self.spec.height)
                cell = (1 if p == self.goal else -1 if p in self.walls or not self.contains(p)
                        or (self.closed and p == self.gate) else 0)
                field.append(cell)
        features = [float(p is not None) for p in edges] + progress + field
        if self.spec.noise:
            rng = Random((self.seed << 20) + self.time)
            features = [value if rng.random() >= self.spec.noise else 0 for value in features]
        return features

    def step(self, action):
        if self.done:
            raise RuntimeError("reset before stepping a completed episode")
        if not 0 <= action < len(ACTIONS):
            raise ValueError("invalid action")
        dest = self.edges(self.pos)[action]
        if dest is not None:
            self.pos = dest
        self.time += 1
        self.success = self.pos == self.goal
        return float(self.success), self.success, self.time >= self.limit and not self.success

    def snapshot(self):
        return {"spec": asdict(self.spec), "seed": self.seed, "start": self.start,
                "position": self.pos, "goal": self.goal, "wall": sorted(self.walls),
                "gate": self.gate, "closed": self.closed, "tick": self.time,
                "limit": self.limit, "portal": list(self.portals),
                "done": self.done, "success": self.success}

