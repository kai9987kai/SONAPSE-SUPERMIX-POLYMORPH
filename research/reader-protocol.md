# Query-conditioned registry reader follow-up

The first pilot exposed poor extrapolation on longer registries. Compare three
readers under a fresh held-out slice starting at seed 2,100,000,000, with no
reuse of pilot evaluation cases. Each arm receives the same training examples,
in order, for three independent seeds. Sample training lengths of 24, 48 and
96. Evaluate on 24, 128 and 256 tokens in the held-out syntax, with 96 examples
per length. Cross all six language wrappers with both genres.

The primary endpoint is average accuracy on 128 and 256 token contexts.
The original GRU is an architectural reference. The primary controlled
comparison is exact-query masking versus unrestricted attention with identical
parameters, query extraction, local convolution, recency bias and training
schedule. The attention reader is given the position of the query symbol.
The mask uses token equality, an explicit inductive bias for this synthetic
task. The network learns to read neighbouring values. Its null slot handles
an empty selection. The result does not establish open-domain question
answering, multi-hop reasoning or physical-to-language transfer.

Report the raw seed-paired effect, majority and last-symbol controls, and a
structured verifier ceiling. Also report updated versus absent-target cases.

