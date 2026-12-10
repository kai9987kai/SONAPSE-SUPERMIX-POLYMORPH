"""Matched CPU training, frozen evaluation, and checkpoint replay."""
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from random import Random
from statistics import mean
from time import perf_counter, process_time
import json
import platform
import subprocess

import torch
import torch.nn.functional as F

from . import __version__
from .polycore import Navigation, RegistryReader
from .polycurriculum import Curriculum
from .polytext import ANSWERS, LANGUAGES, SPLIT_START, batch, sample, TOKEN
from .polyworld import ACTIONS, World, Spec

WORLD_TRAIN = {
    "small": Spec(8, 8, density=.12),
    "asymmetric": Spec(12, 6, density=.22),
    "irregular": Spec(12, 12, "island", .18),
    "dynamic": Spec(10, 9, "ellipse", .24, 4, .10),
}
WORLD_TEST = {
    "clean": Spec(8, 8, density=.12),
    "large": Spec(24, 14, density=.18),
    "ring": Spec(16, 14, "ring", .22),
    "hex": Spec(14, 13, "hex", .20),
    "changing_portal": Spec(18, 12, "portal", .23, 4, .12),
}
TEXT_TRAIN = {"short": 24, "mixed": 48, "long": 96}
TEXT_TEST = {"short": 24, "extended": 128, "long": 256}
MODELS = {"world": Navigation, "text": RegistryReader}


def file_hash(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def source_hash():
    digest = sha256()
    modules = ("__init__", "pilot", "polycore", "polycurriculum", "polytext", "polyworld")
    for name in sorted(modules):
        path = Path(__file__).with_name(name + ".py")
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def revision():
    path = Path(__file__).resolve().parent.parent
    try:
        commit = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"],
                                         stderr=subprocess.DEVNULL, text=True).strip()
        status = subprocess.check_output(["git", "-C", str(path), "status", "--porcelain",
                                          "--", "polymorph", "configs"], text=True)
        return {"commit": commit, "tracked_scope_dirty": bool(status)}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "tracked_scope_dirty": None}


def atomic_json(path, payload):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8")
    temp.replace(path)


def atomic_save(path, payload):
    temp = path.with_suffix(".tmp")
    torch.save(payload, temp)
    temp.replace(path)


def world_bank(seed, count):
    banks = {}
    transitions = {}
    for i, (name, spec) in enumerate(WORLD_TRAIN.items()):
        rng = Random(seed*1291 + i)
        data, labels = [], []
        for _ in range(count):
            world = World(spec, rng.randrange(SPLIT_START["validation"]))
            while not world.done:
                route = world.route()
                if not route:
                    raise RuntimeError("teacher lost the goal")
                data.append(world.observe())
                labels.append(route[0])
                world.step(route[0])
            if not world.success:
                raise RuntimeError("teacher timed out")
        transitions[name] = len(labels)
        banks[name] = (torch.tensor(data), torch.tensor(labels))
    return banks, transitions


def text_task(seed, split, length):
    return sample(seed, split, list(LANGUAGES)[seed % len(LANGUAGES)], length,
                  "dialogue" if seed % 2 else "ledger")


def all_text_contexts(size):
    return {name: [text_task(SPLIT_START["test"] + 50_000*(i+1) + j, "test", length)
                   for j in range(size)] for i, (name, length) in enumerate(TEXT_TEST.items())}


def configure_cpu():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def train(kind, mode, seed, config, out, bank=None, resume=False, stop_after=None):
    configure_cpu()
    torch.manual_seed(seed)
    model = MODELS[kind]()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"])
    names = tuple(WORLD_TRAIN if kind == "world" else TEXT_TRAIN)
    curriculum = Curriculum(names, mode)
    draws, examples = Random(seed + 11), Random(seed + 29)
    bank_data, bank_counts = bank if bank else ({}, {})
    history, tokens, completed = [], 0, 0
    elapsed, cpu = 0., 0.
    path = out / f"{kind}-{mode}-{seed}.pt"
    signature = {"kind": kind, "mode": mode, "seed": seed,
                 "config": config, "source_sha256": source_hash()}
    if path.exists():
        if not resume:
            raise FileExistsError(f"{path} exists; use --resume or a new output directory")
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["signature"] != signature:
            raise ValueError("checkpoint does not match source or run configuration")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        curriculum.restore(state["curriculum"])
        draws.setstate(state["draw_rng"])
        examples.setstate(state["example_rng"])
        history, tokens, completed = state["history"], state["tokens"], state["step"]
        elapsed, cpu = state["wall_seconds"], state["cpu_seconds"]
    start, start_cpu = perf_counter(), process_time()
    steps = config["steps"]
    stop = steps if stop_after is None else min(stop_after, steps)
    n = config["batch_size"]
    for step in range(completed, stop):
        task = curriculum.draw(draws)
        if kind == "world":
            data, targets = bank_data[task]
            index = examples.choices(range(len(targets)), k=n)
            labels = targets[index]
            logits = model(data[index])
        else:
            task_items = [text_task(examples.randrange(SPLIT_START["validation"]),
                                    "train", TEXT_TRAIN[task]) for _ in range(n)]
            inputs, lengths, labels = batch(task_items)
            logits = model(inputs, lengths)
            tokens += sum(len(item.tokens) for item in task_items)
        loss = F.cross_entropy(logits, labels)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss in {path.name} at step {step}")
        accuracy = float((logits.detach().argmax(dim=-1) == labels).float().mean())
        curriculum.record(task, accuracy)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        history.append({"task": task, "loss": float(loss.detach()), "accuracy": accuracy})
        if (step+1) % 60 == 0 or step+1 == stop:
            atomic_save(path, {
                "signature": signature, "model": model.state_dict(),
                "optimizer": optimizer.state_dict(), "curriculum": curriculum.state(),
                "draw_rng": draws.getstate(), "example_rng": examples.getstate(),
                "step": step+1, "tokens": tokens, "history": history,
                "wall_seconds": elapsed + perf_counter()-start,
                "cpu_seconds": cpu + process_time()-start_cpu,
            })
    return path


def load_model(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = MODELS[state["signature"]["kind"]]()
    model.load_state_dict(state["model"])
    return model.eval(), state


def choose(world, policy, rng):
    if policy == "oracle":
        route = world.route()
        return route[0] if route else 0
    if policy == "random":
        return rng.randrange(len(ACTIONS))
    x = world.observe()
    if policy == "reactive":
        return max(range(len(ACTIONS)), key=lambda a: (x[a], x[a+len(ACTIONS)], -a))
    return int(policy(torch.tensor(x)).argmax())


@torch.inference_mode()
def rollout(spec, seed, policy, keep_frames=False):
    world, rng = World(spec, seed), Random(seed ^ 3901)
    frames, actions, latency = [], [], []
    while not world.done:
        start = perf_counter()
        action = choose(world, policy, rng)
        latency.append((perf_counter()-start)*1e6)
        if keep_frames:
            frames.append({"p": world.pos, "closed": world.closed,
                           "action": ACTIONS[action], "observation": world.observe()})
        actions.append(action)
        world.step(action)
    if keep_frames:
        frames.append({"p": world.pos, "closed": world.closed, "action": None,
                       "observation": world.observe()})
    return {"seed": seed, "success": world.success, "steps": world.time,
            "actions": actions, "mean_decision_us": mean(latency), "frames": frames}


def world_eval(policy, count):
    result = {}
    for i, (name, spec) in enumerate(WORLD_TEST.items()):
        result[name] = [rollout(spec, SPLIT_START["test"] + i*50_000 + j, policy)
                        for j in range(count)]
    return result


def lexical_predictions(item, control):
    values = [ANSWERS.index(w) for w in TOKEN.findall(item.text) if w in ANSWERS[:4]]
    if control == "last":
        return values[-1]
    return Counter(values).most_common(1)[0][0]


@torch.inference_mode()
def text_eval(policy, count):
    groups = {}
    for name, tasks in all_text_contexts(count).items():
        if policy == "random":
            guesses = [Random(item.seed ^ 710).randrange(len(ANSWERS)) for item in tasks]
        elif policy == "oracle":
            guesses = [next((v for k, v in reversed(item.records) if k == item.query), 4)
                       for item in tasks]
        elif isinstance(policy, str):
            guesses = [lexical_predictions(item, policy) for item in tasks]
        else:
            data, lengths, _ = batch(tasks)
            guesses = policy(data, lengths).argmax(dim=1).tolist()
        groups[name] = [{"seed": t.seed, "success": guess == t.answer, "answer": t.answer,
                         "prediction": guess, "tokens": len(t.tokens), "language": t.language}
                        for guess, t in zip(guesses, tasks)]
    return groups


def scores(cases):
    return {name: mean(episode["success"] for episode in items) for name, items in cases.items()}


def paired_delta(results, kind, profiles):
    runs = {(r["mode"], r["seed"]): r["scores"] for r in results if r["kind"] == kind}
    seeds = sorted(seed for mode, seed in runs if mode == "adaptive" and ("uniform", seed) in runs)
    deltas = [mean(runs["adaptive", seed][p] - runs["uniform", seed][p] for p in profiles)
              for seed in seeds]
    if not deltas:
        return None
    rng = Random(8191)
    estimates = sorted(mean(rng.choices(deltas, k=len(deltas))) for _ in range(4000))
    return {"profiles": list(profiles), "seeds": seeds, "paired_effects": deltas,
            "mean": mean(deltas), "bootstrap_95": [estimates[100], estimates[3899]]}


def validate(config):
    if config["schema"] != "polymorph-pilot-v1":
        raise ValueError("unsupported campaign")
    if not all(1 <= config[key] for key in ["steps", "batch_size", "bank_worlds", "eval_cases"]):
        raise ValueError("steps, batch size, bank size and case count must be positive")
    if not 0 < config["learning_rate"] <= 1:
        raise ValueError("invalid learning rate")
    for key in ("arms", "seeds"):
        if not config[key] or len(set(config[key])) != len(config[key]):
            raise ValueError("arms and seeds must be nonempty and unique")


def campaign(config, out, resume=False):
    validate(config)
    configure_cpu()
    out.mkdir(parents=True, exist_ok=True)
    start, cpu = perf_counter(), process_time()
    n = config["eval_cases"]
    runs = []
    for seed in config["seeds"]:
        bank = world_bank(seed, config["bank_worlds"])
        for mode in config["arms"]:
            for kind, evaluate in (("world", world_eval), ("text", text_eval)):
                path = train(kind, mode, seed, config, out, bank=bank, resume=resume)
                model, state = load_model(path)
                episodes = evaluate(model, n)
                visits = state["curriculum"]["visits"]
                steps = state["step"]
                runs.append({"kind": kind, "mode": mode, "seed": seed,
                             "checkpoint": path.name, "sha256": file_hash(path),
                             "checkpoint_bytes": path.stat().st_size,
                             "parameters": sum(p.numel() for p in model.parameters()),
                             "weight_bytes": sum(p.numel()*p.element_size() for p in model.parameters()),
                             "wall_seconds": state["wall_seconds"], "cpu_seconds": state["cpu_seconds"],
                             "optimizer_steps": steps, "samples": steps*config["batch_size"],
                             "tokens": state["tokens"], "visits": visits,
                             "curriculum": state["curriculum"],
                             "teacher_bank_transitions": {k: v for k, v in bank[1].items()
                                                          if visits.get(k, 0) and kind == "world"},
                             "first_loss": state["history"][0]["loss"],
                             "final_20_mean_loss": mean(x["loss"] for x in state["history"][-20:]),
                             "scores": scores(episodes), "cases": episodes})
                print(f"{kind:5} {mode:8} {seed:4} {scores(episodes)}", flush=True)
    baselines = {"world": {p: world_eval(p, n) for p in ("oracle", "random", "reactive")},
                 "text": {p: text_eval(p, n) for p in ("oracle", "random", "last", "bag")}}
    payload = {"protocol": config, "source": revision(), "source_sha256": source_hash(),
               "runtime": {"polymorph": __version__, "torch": str(torch.__version__),
                           "python": platform.python_version(), "machine": platform.machine(),
                           "processor": platform.processor(), "os": platform.system(), "torch_threads": 1},
               "profiles": {"world": {k: asdict(v) for k, v in WORLD_TEST.items()},
                            "text": TEXT_TEST, "test_seed_start": SPLIT_START["test"]},
               "elapsed_seconds": perf_counter()-start, "cpu_seconds": process_time()-cpu,
               "runs": runs, "baselines": baselines,
               "comparisons": {"world_ood": paired_delta(runs, "world", tuple(WORLD_TEST)[1:]),
                               "world_clean": paired_delta(runs, "world", ("clean",)),
                               "text_ood": paired_delta(runs, "text", ("extended", "long"))}}
    atomic_json(out / "receipt.json", payload)
    return payload


def verify(receipt_path):
    configure_cpu()
    payload = json.loads(receipt_path.read_text(encoding="utf-8"))
    if payload["source_sha256"] != source_hash():
        raise ValueError("source digest mismatch")
    rows = 0
    count = payload["protocol"]["eval_cases"]
    checks = [(run["kind"], run["cases"], run) for run in payload["runs"]]
    checks += [(kind, cases, policy) for kind, policies in payload["baselines"].items()
               for policy, cases in policies.items()]
    for kind, cases, run in checks:
        if isinstance(run, str):
            policy = run
        else:
            path = receipt_path.parent / run["checkpoint"]
            if file_hash(path) != run["sha256"]:
                raise ValueError(f"checksum mismatch for {path.name}")
            policy, _ = load_model(path)
        fresh = world_eval(policy, count) if kind == "world" else text_eval(policy, count)
        fields = ("seed", "success", "steps", "actions") if kind == "world" else (
            "seed", "success", "answer", "prediction", "tokens", "language")
        for profile, episodes in fresh.items():
            expected = cases[profile]
            if len(episodes) != len(expected):
                raise ValueError(f"case count mismatch in {profile}")
            for new, old in zip(episodes, expected):
                if any(new[field] != old[field] for field in fields):
                    raise ValueError(f"replay mismatch in {profile}, seed {new['seed']}")
                rows += 1
    return {"checkpoints": len(payload["runs"]), "replayed_cases": rows}

