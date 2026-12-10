# Navigation failure-repair study

The pilot's released action traces identify short cycles and rejected moves as
common failure modes. This follow-up freezes 48 fresh cases per existing
profile, starting at seed 2,200,000,000. Use the three frozen adaptive
checkpoints, with their original observations and weights.

Compare the unchanged greedy policy, a policy that masks actions whose edge
flags are unavailable, and the same mask plus a bounded state-action history.
The history arm receives exact previous positions and its own issued action,
with the same physics and observation loss as controls. At each step,
subtract 1.0 logit for each occurrence within the last 12 state-action
pairs. If all local edge flags are zero the mask abstains and all seven
actions remain eligible. This externally programmed control does not learn
weights or constitute learned spatial memory.

Primary measure: paired OOD macro success for mask plus history versus mask.
Compare clean performance and report the reactive baseline on the same new
worlds. The post-pilot design uses new evaluation seeds. It does not estimate
isolated causal effects of the gate because the changing-portal profile
changes topology and corrupts sensors.

