# POLYMORPH pilot v1 protocol

Register this protocol and its machine-readable configuration before training. The
first question is whether an adaptive bucket sampler improves navigation success
over uniform sampling on larger and altered-topology worlds. Compare fixed,
uniform and adaptive sampling with paired initialisations and matched optimizer
steps and examples. The fixed arm uses the first training bucket. The uniform
and adaptive arms receive the same procedural bank and the adaptive arm uses
only a rolling window of training-batch accuracy to reweight its buckets.

The primary endpoint is the macro-average binary success across the four
out-of-distribution navigation profiles, compared as adaptive minus uniform
within each training seed. Smaller clean worlds form a separate regression
check. Targets are +10 and no worse than −2 percentage points respectively.
Report all paired seed effects and a descriptive seed-bootstrap interval.
Three independent seeds provide a pilot signal with limited sensitivity.

The secondary endpoint is five-way answer accuracy on registry tasks, with
non-overlapping seed namespaces and held-out document syntax. Compare identical
arms, and report both smaller and larger contexts. Each text example uses an
ordered ledger of invented assignments with one query. Models see tokenised text.
The verifier receives the structured event log. Report random, most common
answer symbol and last answer symbol controls.

The navigation oracle replans from the current topology after every transition.
It sees the complete map, so it is a privileged reference. Random and reactive
agents are evaluated on the same worlds. World learners use teacher action
classification on independently sampled states from oracle trajectories.
They do not update on held-out rollouts. Training sample count and unique
teacher data generation transitions are reported separately. Variable-context
arms are matched for examples, with actual token exposures reported.

The pilot evaluates a memoryless physical policy, a recurrent text classifier
and verified grounding data. A separate intervention with matched modality
exposure is required to test cross-modal learning. The text benchmark uses
shared invented symbols and language-specific wrappers, so the results apply
to synthetic retrieval under these templates.

