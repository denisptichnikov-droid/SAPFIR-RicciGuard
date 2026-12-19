# Results of the main run (19.12.2026)

Protocol: PROTOCOL.md, frozen before the run (out/protocol.sha256). The analysis script analyse_main.py was written after the freeze and before any results were seen. Output: out/analysis_main.txt. 360 of 360 calls answered, all parsed.

Model claude-haiku-5-5, accuracy in %:

| | direct | reason | markup |
|---|---|---|---|
| all 120 | 93.3 | 96.7 | 95.0 |
| explicit 60 | 95.0 | 100 | 100 |
| implicit 60 | 91.7 | 93.3 | 90.0 |
| full triples / 40 | 32 | 36 | 35 |

Primary criterion: markup − reason on the implicit half = −3.3 pp, 95% CI [−8.3; 0.0]. **Not met.** Markup − direct: −1.7 pp [−6.7; +3.3].

Four items are wrong in all three conditions:
- 06К sheep: "no -s is a guarantee of one item". The word "гарантия" was not in the list of strength words; the answer was И.
- 37К larch: "a bare tree in winter is certainly not a conifer". Answer И.
- 38К guillemot: "nature did not create a bird that swims in the open sea". Answer И. This is the very case discussed with Anton.
- 17И harmonic series heuristic. Answer Г.

Most errors are К→И on implicit universal claims about nature and language.

Reading: the literal definition of strength, now shown in every condition, raised the direct condition on implicit items from 75% in the pilot (old definitions) to 92%. That leaves little room for any condition to help. The remaining errors are the same items in every condition, and self-markup does not fix them.
