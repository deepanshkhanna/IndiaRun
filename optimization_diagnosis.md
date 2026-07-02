# optimization_diagnosis.md

- Current weak-supervision Spearman (FinalScore vs proxy): **0.462458**
- Current stability Jaccard (mean over 25 weight-perturb runs vs base top-100): **0.793**
- Boundary margin at ranks 100 vs 101 (FinalScore difference): **0.000236**

## Ranking volatility analysis
- Average Jaccard over 25 runs: `0.793`
- Lowest Jaccard run: `0.770`

### Frequent top-100 leavers
Top 10 base-top candidates by (leaves count):
 | candidate_id | leaves |
 |---|---|
 | CAND_0078492 | 25 |
 | CAND_0044222 | 25 |
 | CAND_0013613 | 25 |
 | CAND_0015578 | 25 |
 | CAND_0030468 | 25 |
 | CAND_0057563 | 25 |
 | CAND_0070485 | 25 |
 | CAND_0093193 | 25 |
 | CAND_0011432 | 23 |
 | CAND_0051615 | 21 |

### Frequent top-100 entrants
Top entrants by (enter count across runs) among non-base candidates:
 | candidate_id | enters |
 |---|---|
 | CAND_0033861 | 25 |
 | CAND_0030953 | 25 |
 | CAND_0087364 | 25 |
 | CAND_0060072 | 25 |
 | CAND_0049538 | 25 |
 | CAND_0072660 | 25 |
 | CAND_0070398 | 25 |
 | CAND_0016163 | 24 |
 | CAND_0042100 | 21 |
 | CAND_0064904 | 17 |

## Feature sensitivity (component means)
- Mean components for the top 25 base-top leavers:
  - S: 0.9004
  - R: 0.9804
  - M: 0.8185
  - E: 0.9196
  - Ed: 0.9175
  - Qmix: 0.7054
  - A: 1.0822
  - B: 1.0354
  - G: 1.0000
- Mean components for top 20 entrants:
  - S: 0.9106
  - R: 0.9883
  - M: 0.8315
  - E: 0.9356
  - Ed: 0.8912
  - Qmix: 0.7113
  - A: 1.0760
  - B: 1.0289
  - G: 1.0000

## Root-cause hypothesis (actionable)
- Stability failure is consistent with **small score margins** near the top-100 boundary and **high reliance on moderately-correlated components** (notably `M` and `E/Ed/Qmix`) such that ±20% weight perturbations reshuffle many boundary candidates.
- Spearman failure is consistent with **low proxy alignment** of `E` (spearman ~0.168) and `Ed` (near-zero) and mediocre alignment of `M` (~0.402), meaning the model assigns too much weight to components that do not track the weak label proxy.
- Small, allowed fixes: (1) reduce fusion weights for `M/E/Ed/Qmix` and increase for `S/R`; (2) reweight the bounded multipliers `A/B` so `A` focuses more on `saved_by_recruiters_30d` and `search_appearance_30d` (proxy-aligned) and `B` is narrowed to reduce noise from response/interview.
