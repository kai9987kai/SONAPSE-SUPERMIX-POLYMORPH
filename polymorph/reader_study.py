"""Follow-up ablation for compact query-conditioned reading."""
import argparse
from hashlib import sha256
from pathlib import Path
from random import Random
from statistics import mean
import json

import torch
from torch import nn
import torch.nn.functional as F

from .pilot import (atomic_json, atomic_save, configure_cpu, file_hash,
                    lexical_predictions, revision, source_hash)
from .polycore import RegistryReader
from .polytext import ANSWERS, LANGUAGES, VOCAB, batch, sample

SEEDS = (101, 202, 303)
TRAIN_LENGTHS = (24, 48, 96)
TEST_LENGTHS = (24, 128, 256)
TEST_START = 2_100_000_000
ARMS = ("gru", "attention", "query_mask")


class QueryReader(nn.Module):
    def __init__(self, matched):
        super().__init__()
        self.matched = matched
        self.embedding = nn.Embedding(VOCAB, 16, padding_idx=0)
        self.context = nn.Conv1d(16, 32, kernel_size=5, padding=2)
        self.query = nn.Linear(16, 32)
        self.null = nn.Parameter(torch.zeros(32))
        self.null_score = nn.Parameter(torch.tensor(0.))
        self.answer = nn.Linear(32, len(ANSWERS))

    def forward(self, tokens, lengths):
        positions = torch.arange(tokens.shape[1], device=tokens.device)[None, :]
        rows = torch.arange(tokens.shape[0], device=tokens.device)
        embeddings = self.embedding(tokens.masked_fill(positions >= lengths[:, None], 0))
        query_tokens = tokens[rows, lengths-2]
        query = self.query(embeddings[rows, lengths-2])
        contexts = self.context(embeddings.transpose(1, 2)).transpose(1, 2).tanh()
        recent = 8 * positions / lengths[:, None]
        attention = (contexts * query[:, None]).sum(2) / contexts.shape[2]**.5 + recent
        valid = positions < lengths[:, None]-3
        if self.matched:
            valid = valid & (tokens == query_tokens[:, None])
            null_score = self.null_score.expand(len(tokens)).masked_fill(valid.any(1), -torch.inf)
        else:
            null_score = self.null_score.expand(len(tokens))
        scores = torch.cat((attention.masked_fill(~valid, -torch.inf), null_score[:, None]), dim=1)
        contexts = torch.cat((contexts, self.null.expand(len(tokens), 1, -1)), dim=1)
        return self.answer((scores.softmax(1).unsqueeze(2) * contexts).sum(1))


def model_for(arm):
    return RegistryReader() if arm == "gru" else QueryReader(arm == "query_mask")


def example(seed, split, length):
    return sample(seed, split, list(LANGUAGES)[seed % 6], length,
                  "dialogue" if (seed//6) % 2 else "ledger")


def fixed_tasks(count):
    return {length: [example(TEST_START + length*1000 + i, "test", length)
                     for i in range(count)] for length in TEST_LENGTHS}


@torch.inference_mode()
def evaluate(model, count):
    result = {}
    for length, tasks in fixed_tasks(count).items():
        if callable(model):
            data, sizes, _ = batch(tasks)
            predictions = model(data, sizes).argmax(1).tolist()
        else:
            predictions = [lexical_predictions(x, model) for x in tasks]
        result[str(length)] = [{"seed": task.seed, "target": task.answer, "prediction": guess,
                                "language": task.language, "genre": task.genre}
                               for task, guess in zip(tasks, predictions)]
    return result


def accuracy(rows):
    return mean(row["target"] == row["prediction"] for row in rows)


def digest():
    return sha256((source_hash() + file_hash(__file__)).encode()).hexdigest()


def run(out, steps, count):
    configure_cpu()
    out.mkdir(parents=True, exist_ok=False)
    runs = []
    batch_size = 24
    for seed in SEEDS:
        for arm in ARMS:
            torch.manual_seed(seed)
            model = model_for(arm)
            optimizer = torch.optim.AdamW(model.parameters(), lr=.003)
            rng = Random(seed)
            processed = 0
            for _ in range(steps):
                length = rng.choice(TRAIN_LENGTHS)
                tasks = [example(rng.randrange(10**9), "train", length) for _ in range(batch_size)]
                inputs, sizes, targets = batch(tasks)
                loss = F.cross_entropy(model(inputs, sizes), targets)
                if not torch.isfinite(loss):
                    raise FloatingPointError("unexpected nonfinite training loss")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
                processed += int(sizes.sum())
            model.eval()
            path = out / f"{arm}-{seed}.pt"
            atomic_save(path, model.state_dict())
            rows = evaluate(model, count)
            scores = {length: accuracy(cases) for length, cases in rows.items()}
            long_cases = rows["128"] + rows["256"]
            runs.append({"arm": arm, "seed": seed, "scores": scores, "examples": steps*batch_size,
                         "tokens": processed, "parameters": sum(p.numel() for p in model.parameters()),
                         "file": path.name, "sha256": file_hash(path), "cases": rows,
                         "long_known": accuracy([r for r in long_cases if r["target"] != 4]),
                         "long_absent": accuracy([r for r in long_cases if r["target"] == 4])})
            print(seed, arm, scores, flush=True)
    by_arm = {(r["arm"], r["seed"]): mean([r["scores"]["128"], r["scores"]["256"]]) for r in runs}
    delta = [by_arm["query_mask", s] - by_arm["attention", s] for s in SEEDS]
    baselines = {arm: {length: accuracy(rows) for length, rows in evaluate(arm, count).items()}
                 for arm in ("bag", "last")}
    baselines["structured_verifier"] = dict.fromkeys(map(str, TEST_LENGTHS), 1)
    atomic_json(out / "receipt.json", {"config": {"steps": steps, "examples_per_length": count,
                "test_start": TEST_START, "batch_size": batch_size}, "source": revision(),
                "source_sha256": digest(), "torch": str(torch.__version__), "runs": runs,
                "baselines": baselines, "paired_long_effect": delta, "mean_long_effect": mean(delta)})


def verify(path):
    configure_cpu()
    receipt = json.loads(path.read_text(encoding="utf-8"))
    if receipt["source_sha256"] != digest():
        raise ValueError("reader study source digest mismatch")
    count = receipt["config"]["examples_per_length"]
    total = 0
    for run in receipt["runs"]:
        checkpoint = path.parent / run["file"]
        if file_hash(checkpoint) != run["sha256"]:
            raise ValueError("reader checkpoint hash mismatch")
        model = model_for(run["arm"])
        model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu"))
        if evaluate(model.eval(), count) != run["cases"]:
            raise ValueError("reader prediction replay mismatch")
        total += count * len(TEST_LENGTHS)
    return {"checkpoints": len(receipt["runs"]), "replayed_cases": total}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/query-reader"))
    parser.add_argument("--verify", type=Path)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--cases", type=int, default=96)
    args = parser.parse_args()
    if args.verify:
        print(json.dumps(verify(args.verify)))
    elif args.steps > 0 and args.cases >= 5:
        run(args.out, args.steps, args.cases)
    else:
        parser.error("positive steps and at least five cases per profile required")


if __name__ == "__main__":
    main()

