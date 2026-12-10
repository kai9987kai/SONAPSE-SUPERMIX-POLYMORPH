"""Replay frozen navigation policies with validity and bounded history ablations."""
import argparse
from collections import deque
from hashlib import sha256
from pathlib import Path
from statistics import mean
import json

import torch

from .pilot import (WORLD_TEST, atomic_json, choose, configure_cpu, file_hash, load_model,
                    revision, source_hash)
from .polyworld import ACTIONS, World

TEST_START = 2_200_000_000
COUNT = 48
HISTORY = 12
ARMS = ("greedy", "mask", "mask_history")


@torch.inference_mode()
def roll(spec, seed, mode, model):
    env = World(spec, seed)
    history = deque(maxlen=HISTORY)
    actions = []
    while not env.done:
        if mode == "reactive":
            action = choose(env, "reactive", None)
        else:
            observation = env.observe()
            logits = model(torch.tensor(observation))
            if mode != "greedy":
                valid = torch.tensor(observation[:len(ACTIONS)], dtype=torch.bool)
                if valid.any():
                    logits = logits.masked_fill(~valid, -torch.inf)
            if mode == "mask_history":
                for position, used in history:
                    if position == env.pos:
                        logits[used] -= 1.
                action = int(logits.argmax())
                history.append((env.pos, action))
            else:
                action = int(logits.argmax())
        actions.append(action)
        env.step(action)
    return {"seed": seed, "success": env.success, "actions": actions}


def profiles(mode, model=None):
    return {name: [roll(spec, TEST_START+i*50_000+j, mode, model)
                   for j in range(COUNT)] for i, (name, spec) in enumerate(WORLD_TEST.items())}


def digest():
    return sha256((source_hash() + file_hash(__file__)).encode()).hexdigest()


def run(pilot_path, output):
    configure_cpu()
    pilot = json.loads(pilot_path.read_text(encoding="utf-8"))
    if pilot["source_sha256"] != source_hash():
        raise ValueError("pilot source digest mismatch")
    runs = []
    for record in pilot["runs"]:
        if record["kind"] != "world" or record["mode"] != "adaptive":
            continue
        checkpoint = pilot_path.parent / record["checkpoint"]
        if file_hash(checkpoint) != record["sha256"]:
            raise ValueError("pilot checkpoint hash mismatch")
        network, _ = load_model(checkpoint)
        for mode in ARMS:
            cases = profiles(mode, network)
            scores = {name: mean(x["success"] for x in rows) for name, rows in cases.items()}
            runs.append({"seed": record["seed"], "mode": mode, "checkpoint": record["checkpoint"],
                         "checkpoint_sha256": record["sha256"], "scores": scores, "cases": cases})
    baseline = profiles("reactive")
    lookup = {(run["seed"], run["mode"]): run["scores"] for run in runs}
    seeds = sorted({run["seed"] for run in runs})
    delta = [mean(lookup[seed, "mask_history"][p] - lookup[seed, "mask"][p]
                  for p in tuple(WORLD_TEST)[1:]) for seed in seeds]
    clean = [lookup[seed, "mask_history"]["clean"] - lookup[seed, "mask"]["clean"] for seed in seeds]
    payload = {"protocol": "navigation-repair-v1", "pilot_sha256": file_hash(pilot_path),
               "source_sha256": digest(), "source": revision(), "test_start": TEST_START,
               "cases_per_profile": COUNT, "history_capacity_pairs": HISTORY,
               "primary_paired_effect": delta, "primary_mean_effect": mean(delta),
               "clean_paired_effect": clean, "runs": runs,
               "reactive_scores": {p: mean(x["success"] for x in cases) for p, cases in baseline.items()},
               "reactive_cases": baseline}
    if output.exists():
        raise FileExistsError("select a fresh output file")
    atomic_json(output, payload)
    return {k: payload[k] for k in ("primary_mean_effect", "clean_paired_effect", "reactive_scores")}


def verify(pilot_path, evidence):
    configure_cpu()
    payload = json.loads(evidence.read_text(encoding="utf-8"))
    if payload["source_sha256"] != digest() or payload["pilot_sha256"] != file_hash(pilot_path):
        raise ValueError("repair or pilot digest mismatch")
    for record in payload["runs"]:
        checkpoint = pilot_path.parent / record["checkpoint"]
        if file_hash(checkpoint) != record["checkpoint_sha256"]:
            raise ValueError("checkpoint hash mismatch")
        model, _ = load_model(checkpoint)
        if profiles(record["mode"], model) != record["cases"]:
            raise ValueError("navigation repair replay mismatch")
    if profiles("reactive") != payload["reactive_cases"]:
        raise ValueError("reactive repair baseline replay mismatch")
    return {"replayed_cases": (len(payload["runs"])+1) * COUNT * len(WORLD_TEST)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilot", type=Path)
    dest = parser.add_mutually_exclusive_group(required=True)
    dest.add_argument("--output", type=Path)
    dest.add_argument("--verify", type=Path)
    args = parser.parse_args()
    result = verify(args.pilot, args.verify) if args.verify else run(args.pilot, args.output)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

