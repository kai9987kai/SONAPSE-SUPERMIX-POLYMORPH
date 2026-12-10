# Dataset and model cards

## PolyWorld and PolyGround

The source is the original POLYMORPH simulator. Benchmark cases are generated
on demand by source revision and integer seed. Assignments use separate seed
ranges. The published receipts pin held-out specs, seeds and per-case outcomes.
Targets come from a breadth-first path planner, which is evaluated as a
privileged control. PolyGround emits multilingual directions, sensor features,
next-cell labels and current local graph edges. Its route follows the topology
at that tick and may change after a scheduled rule transition. A reserved path
protects reachability across the gate event. This distribution favours left-to-right
start/goal placements and exposes goal progress. It tests compact navigation
under that observation contract.

## PolyText registry

Original procedural text uses invented key and value names with English,
Spanish, French, German, Italian and Portuguese wrappers. Ledger and dialogue
recipes render ordered assignments with distractors, updates and missing keys.
Query answers are derived from the latest matching record or an explicit
unknown class. Seeds are grouped before applying surface form variants.
The pilot's language and genre are correlated through index parity. The reader
follow-up crosses all six wrappers with both genres. The benchmark tests
generalisation of a synthetic relation under unseen document syntax and
lengths. Key and value symbols are shared across partitions.

The generator accepts 16–8,192 tokens. Primary benchmarks used up to 256
tokens. At long lengths filler is prepended once the record-count cap is
reached. The primary suites exclude external text. The separate SUPERMIX
grid-planning adapter covers 10,800 CC0 rows at a pinned commit. It reports
split membership and verification metadata, and is excluded from the pilot
training receipts.

## Models

| Model | Parameters | FP32 tensor bytes | Training |
| --- | ---: | ---: | --- |
| Navigation MLP | 1,511 | 6,044 | Supervised action imitation |
| Registry GRU | 13,157 | 52,628 | Supervised five-way classification |
| Query attentional reader | 11,526 | 46,104 | Same supervised labels, matching mask ablation |

Pilot .pt files contain model tensors, optimizer tensors, training progress,
sampler history, RNG state and configuration. Reader-study .pt files contain
model tensors only. PyTorch is the deployment runtime and its footprint is
additional to the tensor bytes. Checkpoint SHA-256 values and exact on-disk
sizes are recorded for the navigation/text pilot. Loading uses CPU mapping
and restricted PyTorch weight loading. Checkpoint file sizes are distinct from
raw FP32 weight storage. Receipt field `cases` supplies deterministic
outcomes for replay, including discrete action sequences or text predictions.

Use these models to inspect task behaviour and reproduce the documented
comparisons. The navigation policy is local, memoryless and susceptible to
cycling. The query-conditioned reader depends on language wrappers and a
known query placement with repeated key symbols. There is no open-domain
generation or tested cross-modal parameter transfer.
