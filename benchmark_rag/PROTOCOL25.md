# Confirmation of the frozen secondary chain rule

The primary title heuristic missed the +5 pp MuSiQue target on the third-cycle data. The chain alternative looked stronger, so this is a NEW confirmation on the NEXT three pools. Keep gate24.TitleGate.variants(...)[1] exactly as released at 5c1db716855226bb4d1a1cf9f2415c84512de1f9. Both underlying model weights, training sets, scoring, 5-passage prefix and 1,024-token limit stay unchanged. Both rankings are computed, and relative to a single run the chain gate may require substantial extra work. No reader generation for these questions.

Use data25.py to advance one deterministic pool beyond data24.py on all three sets. Reuse 1,411 MuSiQue questions (D), 1,600 2Wiki questions and 1,600 HotpotQA questions. No repeats of earlier question identities or normalized questions within each benchmark. Repeated support articles and templates are possible. Show a separate MuSiQue D slice with no supporting passage or elementary question shared with A/B/C.

The primary metric is all supports in the packed prefix. Joint criteria for confirmation are

1. On MuSiQue, at least +5 pp observed over old with a positive lower bound.
2. On each external benchmark, lower bound above -2 pp against old.
3. Equal-weight macro average with positive lower bounds against both always-old and always-new, and against the expected random mixture preserving the observed old/new frequency within each corpus.

In a stronger mechanistic control, compare to the exact expected outcome of shuffling chain choices within each corpus, first normalized question word and count of distinct exact qualifying title matches (0, 1, or 2+). A positive lower bound for the macro gain over this control is required to claim that chain predicts relative success beyond those features. This is a separate claim. Report per-corpus outcomes regardless of sign. A direct ablation keeps the explicit-two-names condition and drops only the text-link test. It is exploratory.

Use the same 5,000 paired component bootstrap samples per corpus as in PROTOCOL24. Recalculate switch rates for each replicate including within strata. Compute the exact expectation over shuffles rather than drawing a finite collection of random permutations. Do not assign a permutation p-value, as shared articles can make individual questions nonexchangeable. Report marginal two-sided 95% intervals. Use equal weight per benchmark with independent streams. These claims are conditional on fixed public evaluation indexes and do not establish population effects on new domains.
