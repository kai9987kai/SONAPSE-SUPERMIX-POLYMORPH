"""Bandit-style task bucket sampling from training observations only."""
from math import sqrt
from statistics import mean


class Curriculum:
    def __init__(self, names, mode):
        if not names or len(set(names)) != len(names) or mode not in {"fixed", "uniform", "adaptive"}:
            raise ValueError("invalid curriculum")
        self.names = tuple(names)
        self.mode = mode
        self.history = {name: [] for name in names}
        self.visits = dict.fromkeys(names, 0)

    def record(self, name, competence):
        if not 0 <= competence <= 1:
            raise ValueError("competence must be in [0, 1]")
        scores = self.history[name]
        scores.append(competence)
        del scores[:-24]
        self.visits[name] += 1

    def probabilities(self):
        count = len(self.names)
        if self.mode == "fixed":
            return {name: float(i == 0) for i, name in enumerate(self.names)}
        if self.mode == "uniform":
            return dict.fromkeys(self.names, 1/count)
        scores = {}
        for name, values in self.history.items():
            middle = len(values)//2
            recent = mean(values[middle:]) if values else .5
            previous = mean(values[:middle]) if middle else recent
            progress = abs(recent-previous)
            forgetting = max(0, previous-recent)
            scores[name] = .1 + progress + forgetting + .20*(1-recent) + .3/sqrt(1+self.visits[name])
        total = sum(scores.values())
        return {name: .35/count + .65*score/total for name, score in scores.items()}

    def draw(self, rng):
        return rng.choices(self.names, weights=list(self.probabilities().values()))[0]

    def state(self):
        return {"mode": self.mode, "visits": self.visits.copy(),
                "history": {key: value.copy() for key, value in self.history.items()}}

    def restore(self, state):
        if state["mode"] != self.mode or tuple(state["history"]) != self.names:
            raise ValueError("incompatible curriculum state")
        self.visits = state["visits"].copy()
        self.history = {key: value.copy() for key, value in state["history"].items()}

