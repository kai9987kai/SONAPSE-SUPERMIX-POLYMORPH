"""Locate stalled or cycling policies by replaying the published action traces."""
import argparse
from collections import Counter
import json
from pathlib import Path

from polymorph.polyworld import World, Spec


def classify(spec, case):
    world = World(spec, case["seed"])
    states = [world.pos]
    rejected = 0
    for action in case["actions"]:
        previous = world.pos
        world.step(action)
        rejected += previous == world.pos
        states.append(world.pos)
    if world.success:
        return "success"
    tail = states[-12:]
    if len(set(tail)) == 1:
        return "stationary_tail"
    for period in range(2, 5):
        if tail[-period:] == tail[-2*period:-period] == tail[-3*period:-2*period]:
            return "cycle_tail"
    return "mostly_rejected" if rejected > len(case["actions"]) / 2 else "other_timeout"


def diagnose(receipt):
    results = {}
    for run in receipt["runs"]:
        if run["kind"] != "world":
            continue
        for profile, cases in run["cases"].items():
            if profile == "clean":
                continue
            spec = Spec(**receipt["profiles"]["world"][profile])
            counts = results.setdefault(run["mode"], Counter())
            counts.update(classify(spec, case) for case in cases)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    payload = json.loads(parser.parse_args().receipt.read_text(encoding="utf8"))
    print(json.dumps(diagnose(payload), indent=2))
