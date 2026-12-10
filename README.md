# SONAPSE-SUPERMIX-POLYMORPH

POLYMORPH is a CPU research platform for measuring how compact neural models
generalise across procedural physical and informational environments. The first
release includes a seeded simulator, two training campaigns, a frozen-policy
repair study, 27 trained checkpoints and an interactive browser laboratory.

The model release includes the trained checkpoints and exact benchmark
receipts. [Hugging Face model repository](https://huggingface.co/Kai9987kai/SONAPSE-SUPERMIX-POLYMORPH)

## Run locally

Requires Python 3.12 and PyTorch. Choose a CPU PyTorch build for your platform.
The pilot ran on Windows ARM64 with one PyTorch thread, Python 3.12.10 and
PyTorch 2.11.0+cpu.

```powershell
python -m pip install -e ".[test,gym]"
python -m pytest -q
python -m polymorph.cli lab
```

Open [the local laboratory](http://127.0.0.1:8768). Change geometry, dimensions,
seed, wall density or gate timing. Replay trained or control policies, or use
manual mode to step the simulator. The Text tab generates multilingual
registry tasks and runs available checkpoints. Evidence shows frozen results,
curriculum exposure and downloadable receipts. The lab binds to loopback.

## Generate and reproduce

```powershell
python -m polymorph.cli world --geometry portal --width 32 --height 16 --switch-at 6 --language fr
python -m polymorph.cli text --split test --length 256 --language es --genre dialogue
python -m polymorph.cli verify evidence/pilot-v1/receipt.json
python -m polymorph.reader_study --verify evidence/reader-v1/receipt.json
python -m polymorph.navigation_repair evidence/pilot-v1/receipt.json --verify evidence/navigation-repair.json
python -m polymorph.cli train --config configs/pilot.json --out runs/fresh-pilot
python -m polymorph.cli train --config configs/pilot.json --out runs/fresh-pilot --resume
python -m polymorph.reader_study --out runs/fresh-reader
```

The first campaign uses one checkpoint per seed, modality and sampling arm,
written atomically every 60 optimizer steps and at completion. Resume checks
the source checksum and experiment configuration. Use one writer per output
directory. The reader ablation writes a fresh output directory. Replay uses
the saved models and compares deterministic task outcomes. Timing measurements
are specific to the recorded run.

## Results

| Evaluation | Control | Experimental arm |
| --- | ---: | ---: |
| Navigation OOD, fixed vs uniform procedural sampling | 48.3% | 70.8% |
| Navigation OOD, uniform vs adaptive sampling | 70.8% | 71.2% |
| Navigation OOD, adaptive vs reactive heuristic | 85.4% reactive | 71.2% adaptive |
| Fresh navigation OOD, action mask vs mask plus bounded history | 75.9% | 85.2% |
| Registry QA at 128 and 256 tokens, unrestricted vs exact-query attention | 89.2% | 99.0% |

Navigation uses a 1,511-parameter MLP and 96 OOD episodes per training seed.
The adaptive uplift over uniform was 0.35 percentage points with identical
mean clean success. The query study used 192 long cases per training seed,
identical exposures for its three readers and a 100% structured verifier.
Its exact-query mask uses a known query slot and token equality. See
the [technical report](research/results.md) for scope and negative findings.

The optional SUPERMIX audit accepts a checkout's grid-planning shard path.
The source revision and all three compressed shard digests are pinned.

```powershell
python -m polymorph.supermix_data path/to/supermix-dataproject/data/grid-planning
```

## Interfaces

- **PolyWorld** has rectangular, elliptical, island, annular, hexagonal,
  toroidal and portal geometries. It supports dimensions from 4 to 256
  cells per side, procedural walls, a target resource, scheduled gate
  closure, deterministic sensor dropout and an optional Gymnasium wrapper.
- **PolyText** generates multilingual, variable-length registry lookup tasks with
  corrections, absent keys, distractors and original evaluation templates.
- **PolyCore** contains the navigation baseline, the GRU text baseline and a
  query-conditioned reader study with a matched architectural control.
- **PolyGround** links an observation, graph neighbourhood and translated
  route to simulator-derived action labels.
- **PolyCurriculum** compares fixed, uniform and training-progress-driven
  sampling, with checkpointed history and an exploration floor.
- **SUPERMIX data adapter** streams pinned grid-planning shards from an
  upstream checkout after checksum validation. The audit checks split groups.

See the [architecture and compatibility notes](docs/architecture.md),
[capability inventory](research/capability-inventory.json),
[literature review](research/literature.md), and
[dataset and model cards](docs/cards.md).
