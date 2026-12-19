# Protocol: main run of the exception / counterexample / boundary test

Draft, 19.12.2026. Frozen (sha256 recorded in out/) only after Anton approves it. Nothing in the main set has been run yet.

## Question
Given a rule and a true objection, does an LLM classify the outcome (И exception, К counterexample, Г boundary) more accurately if it first marks up the rule (strength, conditions, does the case fall under them) than if it reasons freely?

## Definitions (changed after the pilot, agreed with Anton 19.12)
Rule strength is read literally. Words promising every case ("все", "любой", "каждый", "всегда", "никогда", "невозможно", "не существует", "без исключений") make the rule "always" in any domain. Without such words the kind of knowledge decides: mathematics and logic are "always"; regularities of language, nature and everyday life, norms and procedures, advice and rough estimates are "usually". The text is in DEF in run.py and is shown in every condition.

## Data
items.json, set "main": 40 triples × 3 = 120 items, 4 domains × 10 triples, half with explicit strength words (E), half without (I). Gold = position in the triple. Triples 14, 19, 29 were rewritten after the blind labelling (flawed items). Pilot triples are not counted.
Human check: Anton's blind labels of 40 items agree with gold on 35/40 after his two acknowledged slips and the three rewritten items; remaining disagreements: water, put, Irina (he read by meaning, not literally), fast, rooms (rooms item rewritten, not relabelled).

## Run
Model: claude-haiku-5-5 (Sonnet 5.5 was at ceiling in the pilot). Conditions: direct, reason, markup (prompts in run.py). One isolated call per item and condition: 120 × 3 = 360 calls. Hidden thinking cannot be switched off from the CLI; its token count is logged. Unparsed answers count as wrong.

## Primary criterion
Accuracy of markup minus accuracy of reason on the implicit half (60 items, 20 triples): success if the difference is at least 5 pp and the 95% bootstrap interval (10 000 resamples over triples, seed 0) lies above zero.

## Secondary, descriptive only
Accuracy on the explicit half and overall; share of fully correct triples; markup vs direct; confusion counts (И→К expected to dominate); accuracy on the 5 items where Anton disagreed with gold.

## What the test cannot show
Any benefit of cores, nebulae or training. Items were written by Claude and are answered by Claude models; the blind human labelling is the only outside check.
