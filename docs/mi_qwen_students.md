# Qwen students: inside RD and LKD

Scripts `scripts/mi_qwen_*` (shared code in `mi_qwen_students_common.py`), launcher `scripts/run_mi_qwen_students.sh`,
summaries `eval_outputs/mi_qwen_students/{patching,diffs,crosscoder}/analysis.txt`, dictionaries in
`checkpoints/mi_qwen_crosscoder/` (not in git). Run list: `docs/mi_qwen_students_tracker.md`.

## Models
anc = LKD stage 1 (the start of every run below), lkd = LKD-continue, rd_low / rd_mod / rd_high = RD with alpha
0.05 / 0.15 / 0.40. All see the same 12,032 rows. Contrasts: **rd_mod vs lkd**, and **rd_high vs rd_low** (the alpha
dose, same RD run settings).

## Metric
P_R = probability the model gives to starting a reflection step, at the step boundaries of fixed text: the
step-labelled MATH-500 traces of `docs/RUN_LOG.md` section 8 (one finished trace per question from LKD and from RD_mod,
426 questions), every model run on both trace sets. Reflection-onset tokens are fixed on the even-indexed questions
(first tokens of steps that are >= 50% self-reflection, >= 100 occurrences; `reflection_tokens.json`); odd-indexed
questions are the test set. Per-question means, bootstrap over questions.

## Exp 3 - P_R by model (`mi_qwen_patching.py gap`)
213 test questions x 2 trace sets: anc 0.0963, lkd 0.0969, rd_low 0.1080, rd_mod 0.1081, rd_high 0.1082.
rd_mod - lkd +0.0112 [+0.0105, +0.0119]; rd_high - rd_low +0.0002 [+0.0001, +0.0003] (p=0.003).

## Exp 3 - activation patching, RD_mod -> LKD-continue (`mi_qwen_patching.py patch`)
LKD-continue run with RD_mod's layer-L output at every position, 100 test questions x 2 trace sets (P_R LKD 0.0919,
RD_mod 0.1027, gap +0.0108). P_R gained by LKD (share of the gap):

| layer | 0-11 | 12 | 13 | 14 | 15 | 16 | 21 | 23 |
|---|---|---|---|---|---|---|---|---|
| gain | below +0.001 | +0.0015 | +0.0028 | +0.0044 | +0.0058 | +0.0069 | +0.0090 | +0.0119 |
| share | < 0.08 | 0.14 | 0.26 | 0.41 | 0.54 | 0.64 | 0.84 | 1.10 |

## Exp 4 - weight updates vs anc (`mi_qwen_diffs.py`)
The three RD runs' updates agree with each other (cosine 0.95-0.995 per layer) and partly with LKD-continue's
(0.64-0.75). The part that differs between rd_high and rd_low sits in layers 9-12, largest at layer 12, whose output is
what RD's head reads.

## Exp 1 - shared dictionaries (`mi_qwen_crosscoder.py`)
Crosscoder and pooled SAE at `hidden_states[13]`, 32,768 latents, BatchTopK k=64; held-out 1.54M tokens per model
(FVE crosscoder 0.755-0.765, pooled SAE 0.754-0.762, L0 ~68).
- Model-specific latents: none. All 32,768 crosscoder latents have relative decoder norm 0.3-0.7; decoder cosine lkd
  vs rd_mod median 0.997. On identical text, 29 of 29,594 live pooled-SAE latents change their firing rate by more
  than 2x between lkd and rd_mod.
- Reflection-enriched latents (top 512 by activation on reflection vs other tokens), mean activation on reflection
  tokens, paired over traces: rd_mod vs lkd +4.4% [+4.3, +4.6]; rd_low vs lkd +1.3%; rd_high vs rd_low +9.8%.
  Same comparison for random live latents: rd_mod vs lkd -1.5%, rd_high vs rd_low +4.2%; all latents +0.9% / +6.4%;
  the reflection latents on other tokens +0.6% / +6.3%.
- Enrichment of the reflection latents (reflection / other activation): lkd 17.5, rd_low 17.9, rd_mod 18.2,
  rd_high 18.5; 512 random latents 0.970, 0.969, 0.977, 0.994.
- All numbers in this section: `crosscoder/analysis.txt` (`mi_qwen_crosscoder.py analyze`, from
  `checkpoints/mi_qwen_crosscoder/label_stats.pt` for the reflection latents).

## Exp 5 - teacher-feature transfer (`mi_qwen_crosscoder.py transfer`)
291,912 tokens. Best correlation of each of the teacher's 196 RD features with a student latent: lkd 0.591,
rd_low 0.592, rd_mod 0.594, rd_high 0.598; rd_mod - lkd +0.0035 [+0.0026, +0.0045], rd_high - rd_low +0.0058
[+0.0046, +0.0071]. On 196 density-matched random teacher features both differences are ~0 (p 0.38, 0.69).
