# Pilot results

The [registered pilot](protocol.md) used three paired seeds, 240 optimizer
steps and 5,760 examples for each of 18 trained runs. The receipt records
wall-clock, CPU time, parameter counts, text token exposures, exact
checkpoints and per-episode actions. Total elapsed time for the campaign was
123.3 seconds and process CPU time was 112.4 seconds on the recorded host.

## Navigation

| Policy | Clean 8 × 8 | Large | Ring | Hex | Changing portal | OOD mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed | 95.8% | 41.7% | 54.2% | 48.6% | 48.6% | 48.3% |
| Uniform | 98.6% | 70.8% | 83.3% | 59.7% | 69.4% | 70.8% |
| Adaptive | 98.6% | 70.8% | 81.9% | 61.1% | 70.8% | 71.2% |
| Reactive | 95.8% | 75.0% | 75.0% | 100.0% | 91.7% | 85.4% |
| Random | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| Shortest-path oracle | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |

Adaptive minus uniform produced +0.35 percentage points on the primary OOD
endpoint. The per-seed differences were 0.00, +1.04 and 0.00 points and the
descriptive seed-bootstrap interval was [0.00, +1.04] points. Mean clean
performance was identical. The adaptive arm missed the +10-point target.
Uniform procedural coverage exceeded fixed training by 22.57 points. The
reactive control beat every neural arm on the OOD aggregate.

These four profiles confound several variables, particularly the portal,
gate and observation-loss condition. The pilot supports an aggregate diversity
comparison on these fixed cases. It does not estimate isolated effects of each
change. The reserved route and goal-progress oracle features constrain
difficulty. Training-batch imitation accuracy is the curriculum's progress
signal, and only tightly bounded shifts in sampling were observed in this run.
The three-seed interval is descriptive and conditions on the frozen test cases.

## Text pilot and negative findings

The average 128/256-token accuracy was 21.5% fixed, 20.1% uniform and 19.4%
adaptive. Adaptive minus uniform was −0.69 points, with per-seed effects of
−2.08, −2.08 and +2.08 points. The most-common-symbol control averaged 29.2%
across these two lengths. The shortest profile's last-symbol control scored
79.2%. Placement of the last relevant record makes last-symbol recency a
particularly strong shortcut in short documents. The synthetic test uses
shared keys and values with held-out wrappers and symbol syntax.

## Query-reader follow-up

A [separate registered study](reader-protocol.md) used three paired training seeds
and 7,200 training examples per model. Its independent test slice used 96
examples at each length.

| Model | 24 tokens | 128 tokens | 256 tokens | Long mean |
| --- | ---: | ---: | ---: | ---: |
| GRU | 57.6% | 20.5% | 19.8% | 20.1% |
| Unrestricted attention | 92.0% | 91.7% | 86.8% | 89.2% |
| Exact-query mask | 100.0% | 99.3% | 98.6% | 99.0% |
| Most common symbol | 35.4% | 26.0% | 27.1% | 26.6% |
| Last symbol | 79.2% | 19.8% | 17.7% | 18.8% |
| Structured verifier | 100.0% | 100.0% | 100.0% | 100.0% |

The same-capacity attention comparison gave +9.72 points at longer lengths.
The paired gains were +12.50, +10.94 and +5.73 points. The masked reader
correctly handled 98.7% of known long-context targets and 100% of absent
targets. The mask deliberately encodes an exact matching prior and gates
the null slot when a key is present. This small result measures the usefulness
of the prior on a single synthetic task family.

## Navigation repair follow-up

In the original adaptive pilot, the 288 OOD rollouts included 83 timeouts.
Sixty-two finished stationary for their final diagnostic window and 13 showed
a repeated short cycle. The [trace diagnostic](../evidence/navigation-diagnostics.json)
uses the recorded actions and simulator.

A [frozen-weight follow-up](navigation-repair-protocol.md) evaluated 48 fresh
cases per profile for each of three trained seeds.

| Policy | Clean | Large | Ring | Hex | Changing portal | OOD mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen greedy | 93.1% | 66.7% | 71.5% | 66.7% | 66.7% | 67.9% |
| Action mask | 98.6% | 75.0% | 79.9% | 75.7% | 72.9% | 75.9% |
| Mask + history | 100.0% | 82.6% | 91.0% | 88.9% | 78.5% | 85.2% |
| Reactive control | 97.9% | 79.2% | 75.0% | 93.8% | 85.4% | 83.3% |

History added +9.38 points relative to masking alone. Per-seed OOD gains
were +5.21, +11.98 and +10.94 points. Mean clean performance rose 1.39
points. The history arm exceeded the reactive mean by 1.91 points and
trailed it on hex and changing-portal profiles. The controller stores at most
12 position/action pairs outside the model and assumes exact proprioception.
It targets repeated actions, and its changing-portal outcome combines several
environmental shifts. The result measures fixed policy repair through an
external action rule.

## Reproduction status

The local package, evidence and raw checkpoints are available. The original
PICO reproduction was run independently using pinned GEOMETRIA source,
and the SUPERMIX adapter audit validates bytes and grouping of its source
corpus. These legacy results have their own receipts. New pilot model
weights and protocol data are local artifacts.
