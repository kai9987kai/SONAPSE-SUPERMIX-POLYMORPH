---
license: mit
tags:
  - pytorch
  - research
  - procedural-generation
  - cpu
---

# SONAPSE-SUPERMIX-POLYMORPH v0.1.0

This release contains 27 CPU-trained checkpoints and reproducibility receipts
for procedural navigation and synthetic multilingual registry retrieval.

| Model | Parameters | Released checkpoints |
| --- | ---: | ---: |
| Navigation MLP | 1,511 | 9 |
| Recurrent registry reader | 13,157 | 12 |
| Query-conditioned registry reader | 11,526 | 6 |

The main pilot compares fixed, uniform and adaptive training mixtures over
three seeds for navigation and registry reading. The follow-up compares the
recurrent reference, unrestricted attention and query-masked attention over
three seeds. The navigation repair receipt uses the frozen adaptive weights
with action masking and a 12-entry external action history.

## Held-out results

| Comparison | Accuracy or success rate |
| --- | ---: |
| Fixed to uniform procedural navigation | 48.3% to 70.8% |
| Uniform to adaptive navigation | 70.8% to 71.2% |
| Fresh navigation, action mask to mask with history | 75.9% to 85.2% |
| Registry QA, unrestricted to exact-query attention at 128 and 256 tokens | 89.2% to 99.0% |

The adaptive curriculum missed its 10-point target, and the reactive baseline
beat the trained policies in the original pilot. The reader study assumes a
known query position and repeated key symbols. The model classifies answers
in a synthetic registry and has no free-form generation interface. The
navigation and text weights were trained independently.

## Reproduce

Clone the source repository at the revision listed in this release. The
source checkout already contains the same evidence directory. Hugging Face
provides another distribution channel for those exact files. The pilot
checkpoints include optimizer and sampler state. The follow-up reader
checkpoints contain model weights. Use the project's loaders for these
PyTorch state dictionaries.

```powershell
python -m pip install -e .
python -m polymorph.cli verify evidence/pilot-v1/receipt.json
python -m polymorph.reader_study --verify evidence/reader-v1/receipt.json
python -m polymorph.navigation_repair evidence/pilot-v1/receipt.json --verify evidence/navigation-repair.json
python -m polymorph.cli lab
```

Read the [source repository](https://github.com/kai9987kai/SONAPSE-SUPERMIX-POLYMORPH)
for architecture, data provenance, licensing, experiment protocols and the complete
technical report.
