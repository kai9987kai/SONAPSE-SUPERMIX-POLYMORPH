# Research foundations

The pilot adapts three ideas. Freeze held-out procedural levels, control the
training mixture, and compute grounded targets from known task dynamics.
The table records the mechanism, a bounded test and the degree of adoption.

| Primary work | Mechanism and bounded use in POLYMORPH |
| --- | --- |
| [Procgen, Cobbe et al.](https://arxiv.org/abs/1912.01588) and [domain randomisation, Tobin et al.](https://arxiv.org/abs/1703.06907) | Vary instances to study generalisation. The pilot adapts seed isolation and procedural coverage. Its training objective is imitation, and its transfer target is simulation. |
| [Curriculum Learning, Bengio et al.](https://icml.cc/2009/papers/119.pdf) and [Teacher-Student Curriculum Learning, Matiisen et al.](https://arxiv.org/abs/1707.00183) | Order examples by training challenge or progress. The trained adaptive sampler responds to recent competence changes. Compare with uniform and fixed budgets, and subsequently use held-out competence probes. |
| [Prioritized Level Replay, Jiang et al.](https://arxiv.org/abs/2010.03934) | Replay levels according to estimated learning potential. The current adaptation prioritises training buckets. A future test would prioritise individual levels from prediction error and compare with uniform replay over the same bank. |
| [POET](https://arxiv.org/abs/1901.01753), [Enhanced POET](https://arxiv.org/abs/2003.08536) and [ACCEL](https://arxiv.org/abs/2203.01302) | Grow environment populations, transfer solutions, or mutate high-regret curricula. Feasible after task diversity is parameterised and reward verification is independent. Compare mutations and transfers against a fixed generator under equal simulation budgets. |
| [BabyAI](https://arxiv.org/abs/1810.08272) and [Minigrid/Miniworld](https://arxiv.org/abs/2306.13831) | Use grounded instructions and procedurally structured tasks. PolyGround adapts simulator-derived labels. Compare learned commands on held-out object, action and language combinations before making transfer claims. |
| [Deep Sets](https://arxiv.org/abs/1703.06114), [Graph Convolutional Networks](https://arxiv.org/abs/1609.02907) and [Graph Attention Networks](https://arxiv.org/abs/1710.10903) | Set aggregation and graph message passing support variable relation sets. Compare fixed sensors, mean-pooled entities and attention on the same worlds at matched bytes. The initial observation uses a fixed local frame. |
| [Growing Neural Cellular Automata](https://distill.pub/2020/growing-ca/) | Repeated local learned updates create or repair simulated structure. A feasible later study compares local ecology rules against learned visual state updates at matched compute and checks conservation through intervention. |
| [MAP-Elites](https://arxiv.org/abs/1504.04909) and [Novelty Search](https://doi.org/10.1162/EVCO_a_00025) | Preserve diverse solutions through behavioural descriptors. Score task coverage and downstream held-out success under equal mutation budgets. The pilot bank is static. |
| [Elastic Weight Consolidation](https://arxiv.org/abs/1612.00796) and [Experience Replay for Continual Learning](https://arxiv.org/abs/1811.11682) | Protect acquired behaviour via parameter penalties or retained samples. Measure performance after scheduled changes and revisits with matched memory and updates. Current evaluation freezes weights. |
| [Echo state networks, Jaeger](https://www.ai.rug.nl/minds/uploads/EchoStatesTechRep.pdf) and [Free Energy Principle, Friston](https://doi.org/10.1038/nrn2787) | Explore fixed recurrent reservoirs and predictive state or action models as separate hypotheses. Compare frozen reservoir and learned GRU with matched readouts. Measure held-out predictive gain over persistence before using predictions for control. |
| [Sparsely-Gated MoE](https://arxiv.org/abs/1701.06538) and [Universal Transformers](https://arxiv.org/abs/1807.03819) | Activate specialists or vary recurrent refinement depth. Feasible once task types show distinct errors. Compare latency and accuracy at measured CPU compute and equal train exposures. |
| [DoReMi](https://arxiv.org/abs/2305.10429) and [XLM-R](https://arxiv.org/abs/1911.02116) | Adjust domain mixture and share representations across languages. The pilot uses simple training-statistics reweighting; its language wrappers share symbols. Compare on concept-disjoint, low-overlap cross-language tasks before interpreting data balancing as language transfer. |
| [Knowledge Distillation](https://arxiv.org/abs/1503.02531) and [Integer-Arithmetic-Only Inference](https://arxiv.org/abs/1712.05877) | Transfer teacher distributions into smaller students and account for weight and arithmetic precision. Measure size, latency and rollouts with identical checkpoints or paired training across quantisation arms. |
| [Song, Miller and Abbott, competitive Hebbian learning](https://doi.org/10.1038/78829) and [Oja's simplified neuron rule](https://doi.org/10.1007/BF00275687) | Compare timing-based and correlation-based local updates with matched gradient and shuffled-topology controls. Requires an explicit spiking or rate model and experiments that hold budget and adaptation opportunities fixed. |

The query-mask study is a controlled architectural test of an explicit key
selection prior. Its comparison uses a same-size unrestricted attention
model and a separate GRU reference. The result is about one synthetic
registry family. It leaves geometry-independent learned reasoning,
cross-modal transfer and co-evolution open.
