# Architecture and compatibility

```mermaid
flowchart LR
    W[Seeded PolyWorld] --> O[Shortest-path teacher]
    W --> G[PolyGround pairs]
    O --> N[Navigation MLP]
    T[Seeded PolyText] --> R[GRU or query-conditioned reader]
    C[PolyCurriculum] --> N
    C --> R
    N --> E[Frozen episode receipts]
    R --> E
    E --> L[Local browser lab]
    W --> L
    T --> L
```

The primary simulator state is integral grid coordinates, a geometry
predicate, a finite set of blocked cells, optional portal edges and a tick
counter. Generation reserves one path that remains open after gate closure.
Route guidance computes shortest paths through the current topology. It can
replan as the transition rules change. A portal is a one-action undirected
edge. Entering a closed gate is forbidden. An agent already standing on a
gate may exit. Sensor corruption applies after physical observation.

Native observations contain seven local edge flags, seven destination
goal-progress values and a centred 5 × 5 cell view. Sensor fields of 3, 5,
7 and 11 cells are available through the native API. Released policy weights
expect the 39-element default. World axes remain fixed and signed goal progress
is supplied to agents, including the reactive baseline. The neural pilot uses
the rollout reward only as an evaluation success signal. Training uses imitation.

Text tasks produce one label in a five-class vocabulary. Hash-tokenised Unicode
lexical units are padded dynamically. The GRU predicts from the final valid
state and the attention reader masks padding. No task label or structured
target is fed to the reader. The query-conditioned architecture is intentionally
specific to a repeated symbol query at a known position. World and text
models train separately.

## Compatibility matrix

| Interface | Status |
| --- | --- |
| Python simulator and CLI | Implemented and exercised |
| Gymnasium reset, step and space conventions | Gymnasium environment checker passed |
| Browser laboratory | Chromium, Python-backed inference |
| Historical PICO-1 and ASCENT | Reproduced with GEOMETRIA's pinned legacy runner |
| Native PICO weights inside PolyWorld | Requires observation and action adapters plus compatibility experiments |
| SUPERMIX grid-planning | Read-only adapter for three pinned CC0 shards, verified separately |
| POLYMORPH checkpoints | PyTorch state dictionaries and versioned protocol receipts |
| C99, WASM and .pico export | Upstream runtime located, POLYMORPH export pending |

PICO-1 has a 55-element, two-plane local input with prior-action and pickup
signals, four moves, and resource collection on a 13 × 13 map. POLYMORPH
has seven action channels and different observation/reward semantics. The
GitLab PICO loader is for .pico v1 GRU and connectome model containers. The
browser operates through the same Python simulator and checkpoints as the CLI.

## Next evidence milestones

1. Use independently matched curricula with identical scenario budgets and
   test against a stronger heuristic, a memoryless learned baseline and a
   recurrent physical policy. Add shifted starts, occluded goals and revisit
   diagnostics so reward navigation tests more than local goal following.
2. Introduce held-out, compositionally novel worlds with independent
   intervention labels. Compare a shared encoder with size- and exposure-matched
   separate encoders and both transfer directions. Include PICO alignment where
   an adapter passes historical fixtures.
3. Extend graph perception, task mutation, ecosystems and continued adaptation.
   Include random topology controls for any connectome or plasticity claims.
4. Add matched compression, distillation, checkpoint containers and native
   parity. Report weights, complete package size, memory and throughput.
5. Expand beyond registry QA with licensed verified corpora, grouped semantic
   transfer tests, multi-hop tasks and genuinely long-context protocols.

Generation and planner preprocessing use finite search over the bounded world.
Unbounded chunked worlds, continuous physics, full ecological dynamics,
POET-style co-evolution, online learning, structural plasticity, model grafts,
full A–H campaigns and multilingual general-purpose language modelling remain
research phases.
