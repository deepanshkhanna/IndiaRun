# score_decomposition.md

- Current weak-supervision Spearman (FinalScore vs proxy): **0.462458**

## 1) Component alignment (Spearman)

| component | spearman(proxy) | spearman(final) | mean | p50 | p95 | top100_mean |
|---|---:|---:|---:|---:|---:|---:|
| Ed | 0.0457 | 0.1807 | 0.7086 | 0.7675 | 0.9250 | 0.8993 |
| Qmix | 0.1255 | 0.2203 | 0.5653 | 0.5595 | 0.7720 | 0.7403 |
| E | 0.1683 | 0.4843 | 0.5810 | 0.6065 | 0.9950 | 0.9342 |
| M | 0.4017 | 0.5738 | 0.2816 | 0.2490 | 0.4965 | 0.8470 |
| S | 0.5198 | 0.4068 | 0.0918 | 0.0382 | 0.3475 | 0.9116 |
| R | 0.5578 | 0.8087 | 0.1796 | 0.0000 | 0.5450 | 0.9815 |

## 2) Relative contribution to FinalScore (top100 vs all)

For each term X, we report E[ contrib_X / FinalScore ]

| term | rel_influence_all | rel_influence_top100 |
|---|---:|---:|
| contrib_S | 0.0742 | 0.2793 |
| contrib_R | 0.0943 | 0.2407 |
| contrib_M | 0.2032 | 0.1731 |
| contrib_E | 0.2476 | 0.1145 |
| contrib_Ed | 0.2304 | 0.0735 |
| contrib_Qmix | 0.1393 | 0.0454 |
| contrib_bonus_expert_core | 0.0001 | 0.0511 |
| contrib_bonus_rare_cert | 0.0001 | 0.0189 |
| contrib_bonus_phd_field | 0.0106 | 0.0064 |
| contrib_bonus_hidden_gem | 0.0000 | 0.0012 |

## 3) Diagnosis: overweighted vs noisy terms

- Lowest proxy alignment: `Ed` (near-zero spearman) then `E` and `Qmix`. These add variance that harms weak-supervision alignment.
- Semantic fit `M` has only moderate proxy alignment; it likely introduces churn under fusion-weight perturbations.
- Skill verification `S` and role identity `R` have the best proxy alignment among fusion terms.
- Multiplicative gate `G` and modifiers `B` are weakly aligned with the proxy; `A` aligns strongly (proxy spearman ~0.70), so strengthening `A` toward saved/search should improve Spearman without changing the anti-honeypot philosophy.

## 4) Minimal allowed fixes recommended

1. Reduce fusion weights for `M`, `E`, `Ed`, and `Qmix`; increase `S` and `R` while preserving the verified-skill-first philosophy.
2. Recalibrate activity multiplier `A` so it depends almost entirely on `saved_by_recruiters_30d` and `search_appearance_30d` (proxy-aligned), downweighting `profile_views_received_30d` and `github_norm`.
3. Narrow the reliability multiplier `B` to reduce proxy-irrelevant noise.
4. Keep honeypot gate `G` intact to maintain honeypot leakage=0.
