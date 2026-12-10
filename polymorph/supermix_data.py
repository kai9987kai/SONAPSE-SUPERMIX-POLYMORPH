"""Read pinned SUPERMIX grid-planning data without merging benchmark splits."""
from dataclasses import dataclass
from hashlib import file_digest
from pathlib import Path
import argparse
import gzip
import json

REVISION = "950ad8ee3dc1b824007f10dd25bfd606d364cbe1"
SOURCE = "https://github.com/kai9987kai/supermix-dataproject"
SHARDS = {
    "train": ("7d4892c18a8b623bbc8210f806ee576a52607c7435e4665cf6c7e6abe0f0410a", 7200),
    "validation": ("6dde18e7d2fbb82326ef89f4ac586266eeaabd9bd3c41b942c4c4a0a8e1cfec0", 1800),
    "test": ("53732e6eb47e335272e16b2c310f695a208ad086b6f14eaeb61a507ee44f17c5", 1800),
}


@dataclass(frozen=True)
class Case:
    sample_id: str
    group: str
    split: str
    layout_family: str
    observation: dict
    target: dict
    source: str = SOURCE
    source_revision: str = REVISION
    license: str = "CC0-1.0"


def cases(shard_dir, split):
    expected, count = SHARDS[split]
    path = Path(shard_dir) / f"{split}.jsonl.gz"
    with path.open("rb") as raw:
        if file_digest(raw, "sha256").hexdigest() != expected:
            raise ValueError(f"pinned shard checksum mismatch: {split}")
        raw.seek(0)
        with gzip.open(raw, "rt", encoding="utf-8") as lines:
            observed = 0
            for line in lines:
                row = json.loads(line)
                if (row["split"] != split or row["source"]["license"] != "CC0-1.0"
                        or row["schema"] != 1 or row["task"] != "shortest_route"):
                    raise ValueError(f"incompatible grid case: {row['id']}")
                observed += 1
                yield Case(row["id"], row["group"], split, row["source"]["layout_family"],
                           row["input"], row["target"])
            if observed != count:
                raise ValueError(f"pinned shard record count mismatch: {split}")


def audit(shard_dir):
    groups, identifiers = {}, set()
    splits = {}
    for split in SHARDS:
        rows, reachable, local = 0, 0, set()
        for case in cases(shard_dir, split):
            if case.sample_id in identifiers or groups.setdefault(case.group, split) != split:
                raise ValueError(f"duplicate case or layout crosses splits: {case.sample_id}")
            identifiers.add(case.sample_id)
            local.add(case.group)
            rows += 1
            reachable += case.target["reachable"]
        splits[split] = {"cases": rows, "groups": len(local), "reachable": reachable,
                         "sha256": SHARDS[split][0]}
    return {"source": SOURCE, "source_revision": REVISION, "license": "CC0-1.0",
            "splits": splits}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shard_directory", type=Path)
    print(json.dumps(audit(parser.parse_args().shard_directory), indent=2))
