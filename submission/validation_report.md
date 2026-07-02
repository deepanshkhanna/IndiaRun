# Validation Report
- **weak_supervision**: PASS — Spearman rho=0.5509 (pass: 0.55-0.95)
- **genuine_positives**: PASS — genuine top-5% recall=100.00% (150/150)
- **honeypot_leakage**: PASS — honeypots in top-100=0, below-median=96.67%
- **synthetic**: PASS — synthetic order=['CAND_SYN_PERF', 'CAND_SYN_SPARSE', 'CAND_SYN_TRANS', 'CAND_SYN_IMP']
- **adversarial**: PASS — adversarial drop proxy=0.96, honeypot H change
- **hidden_gems**: PASS — hidden gem top-10% rate=100.00%
- **stability**: PASS — stability Jaccard=0.873, honeypot leaks across runs=0
- **format**: PASS — Submission is valid.

**Overall:** PASS
