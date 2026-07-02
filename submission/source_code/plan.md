# plan.md — Redrob Intelligent Candidate Discovery & Ranking Challenge
### Exhaustive, implementation-ready blueprint. Build the entire solution from this file alone.

> **Read this first.** Every number in this document was measured on the real dataset (`candidates.jsonl`, 100,000 rows). Nothing here is assumed. Where a decision is made, the evidence is stated inline. The coding agent should implement exactly what is written; no design creativity is required or wanted.

---

## SECTION 1 — EXECUTIVE SUMMARY

**What the competition is actually testing.** It looks like "rank candidates for a role," but it is really a **honeypot-resistance test**. The dataset is engineered so that any ranker based on keyword/skill overlap or raw text similarity will fill its top-100 with **keyword-stuffing impostors** (HR Managers, Accountants, Mechanical Engineers who sprinkled AI buzzwords into their profiles). The `sample_submission.csv` is *literally a demonstration of this trap* (its top rows are non-tech roles with "8–9 AI core skills"). Its candidate IDs do not even match the real data — it is a **format template, not a quality reference**.

**What most teams will do.** Embed the job description and each profile with an off-the-shelf model, rank by cosine similarity (optionally add BM25). Or count matching AI skills. Both are exactly the trap.

**Why most teams will fail.** The impostors have *fluent, semantically on-topic* summaries ("I've been curious about how AI tools could augment my work…") and long buzzword skill lists (RAG, LangChain, GANs, YOLO). Cosine similarity and skill-count rank them near the top. **63.3% of all candidates carry the "dabbler" summary template; 16.4% of pure non-tech candidates list AI buzzwords.** Naive rankers drown in them.

**The winning insight (measured).** Genuine ML engineers are separated from impostors by signals impostors were *not given*:
- **ML fundamentals** (Python, PyTorch, TensorFlow, scikit-learn, Machine Learning, Deep Learning, NLP) are present in **79.6% of ML-core-title candidates, 23.4% of generic software, and 0.0% of non-tech candidates.** Non-tech impostors have **exactly zero** fundamentals but still show buzzwords — this is the planted tell.
- **Expert-proficiency search/IR skills** appear in **14.9% of ML-core candidates and 0.0% of everyone else.**
- **Platform behavior** rises monotonically with genuineness: `saved_by_recruiters_30d` 17.1 / 10.6 / 6.0 and `search_appearance_30d` 297 / 162 / 90 across ML-core / software / non-tech.
- A small elite cohort uses **non-standard skill phrasing** ("Ranking Systems", "Text Encoders", "Semantic Search", "Vector Representations") that keyword matching misses but embeddings catch — these are the "candidates recruiters miss," the exact thesis of the competition.

**The proposed solution.** A **Coherence-Gated Hybrid Scorer**: a deterministic, fully-explainable scoring engine whose backbone is *verified role-core skill mass* and *role/career identity*, augmented by *semantic fit* (embeddings, to catch the hidden gems), and multiplied by a **hard anti-honeypot coherence gate** plus bounded behavioral/activity modifiers. No model training on leaked labels. Runs in seconds on CPU, no network, fully reproducible.

**Why it should dominate.** It maximizes the exact axis judges built the data around: it surfaces genuine, verified, role-aligned experts; it drives impostors out of the top-100 (target: zero honeypot leakage); it catches embedding-only "hidden gems"; and it emits recruiter-grade reasoning for every pick. It is robust, deterministic, and compliant with every competition constraint.

---

## SECTION 2 — COMPLETE DATASET FORENSICS

Repository layout (verified):
```
Dataset/[PUB] India_runs_data_and_ai_challenge/India_runs_data_and_ai_challenge/
├── candidates.jsonl                    # 100,000 candidate profiles (the dataset)
├── candidate_schema.json               # JSON-Schema (draft-07) contract
├── sample_candidates.json              # ~20 pretty-printed sample profiles (format aid only)
├── sample_submission.csv               # FORMAT template + trap demo (content is fabricated)
├── validate_submission.py              # Hard format gate
└── submission_metadata_template.yaml   # Compute constraints, judging stages, declarations
```

### File: `candidates.jsonl`
- **Purpose:** The complete candidate corpus. One JSON object per line.
- **Size:** ~464 MB, 100,000 lines.
- **Schema:** Per `candidate_schema.json`. Top-level keys: `candidate_id`, `profile`, `career_history[]`, `education[]`, `skills[]`, `certifications[]`, `languages[]`, `redrob_signals`.
- **Important columns:**
  - `profile`: `headline`, `summary`, `current_title`, `current_industry`, `current_company_size`, `years_of_experience`, `location`, `country`.
  - `career_history[]`: `title`, `company`, `duration_months`, `is_current`, `industry`, `company_size`, `description`.
  - `education[]`: `degree`, `field_of_study`, `tier` (tier_1..tier_4/unknown), `grade`, years.
  - `skills[]`: `name`, `proficiency` (beginner/intermediate/advanced/expert), `endorsements`, `duration_months`.
  - `redrob_signals`: `profile_completeness_score`, `saved_by_recruiters_30d`, `search_appearance_30d`, `profile_views_received_30d`, `recruiter_response_rate`, `interview_completion_rate`, `offer_acceptance_rate` (−1 = none), `github_activity_score` (−1 = none), `skill_assessment_scores{skill→0..100}`, `open_to_work_flag`, `verified_email/phone`, `linkedin_connected`, `connection_count`, `endorsements_received`, `notice_period_days`, `expected_salary_range_inr_lpa{min,max}`, `preferred_work_mode`, `willing_to_relocate`, `signup_date`, `last_active_date`, `avg_response_time_hours`.
- **Missing data (measured):** `github_activity_score = -1` → **64.6%**; `offer_acceptance_rate = -1` → **59.6%**; `skill_assessment_scores = {}` → **75.8%**; `certifications = []` → **75.0%**; `end_date = null` for current roles (expected); `grade`/`tier` sometimes `unknown`.
- **Data quality issues:** `-1` sentinels (must map to missing, NOT to a low value); unicode escapes (`\u2014`) in summaries; free-text `description`; deliberately planted incoherence in impostor profiles (title vs summary vs career mismatch).
- **Risk level:** LOW for parsing, HIGH for naive modeling (trap-laden).
- **How it will be used:** Sole feature source. Parse once → flat feature table (parquet) + text field for embeddings.

### File: `candidate_schema.json`
- **Purpose:** Authoritative field contract and sentinel semantics. Confirms `github_activity_score` min = −1 ("−1 if no GitHub linked") and `offer_acceptance_rate` min = −1 ("−1 if no offer history").
- **Size:** small. **Risk:** LOW.
- **Use:** Drives parser, enum validation, imputation rules.

### File: `sample_candidates.json`
- **Purpose:** ~20 human-readable examples of the exact object shape. **Use:** sanity-check parser only.

### File: `sample_submission.csv`
- **Purpose:** Output **format** template + trap demonstration. Columns `candidate_id,rank,score,reasoning`; scores are a synthetic linear ramp (0.9920, 0.9840, … step −0.0080); its IDs **do not match** real candidates. **Risk:** HIGH if imitated. **Use:** copy the schema/ordering rules only; ignore its ranking.

### File: `validate_submission.py`
- **Purpose:** Hard gate. Enforces: file is `.csv`, UTF-8; row 1 header exactly `candidate_id,rank,score,reasoning`; exactly **100** data rows; `candidate_id` matches `^CAND_[0-9]{7}$`, unique; `rank` integers 1..100 each exactly once; `score` float; **score non-increasing by rank**; ties (equal score) require **candidate_id ascending**. **Risk:** CRITICAL — a format failure = zero. **Use:** run on every generated submission.

### File: `submission_metadata_template.yaml`
- **Purpose:** Declares compute constraints and judging. Key facts: `reproduce_command: python rank.py --candidates ./candidates.jsonl --out ./submission.csv` (**no job-description argument** → single fixed target role); **must run ≤5 min on CPU, 16 GB RAM, no GPU, no network at ranking time**; `pre_computation_required` may be `true` (offline embedding precompute is allowed); staged judging (Stage-3 metadata review, Stage-5 interview); explicit `honeypot_check_done` declaration; `methodology_summary` requested. **Use:** shapes runtime design and reminds us reasoning/methodology are graded.

### Cross-cutting findings
- **Hidden signals:** (a) **ML fundamentals presence** is a near-perfect genuine/impostor separator (79.6% / 23.4% / 0.0%). (b) **Expert-level search/IR skills** exist only in genuine ML candidates (14.9% vs 0.0%). (c) **Non-standard skill phrasing** ("Ranking Systems", "Text Encoders", "Semantic Search", "Vector Representations", "Content Matching", "Indexing Algorithms") marks a rare elite cohort (ml-core 20.9% vs non-tech 5.5%) — embedding-catchable "hidden gems." (d) Rare ML certs (AWS ML Specialty, Google Cloud ML Engineer, DL/NLP Specialization) and rare fields (Data Science, AI, ML).
- **Weak labels:** `saved_by_recruiters_30d`, `search_appearance_30d`, `skill_assessment_scores` presence/score, `github_activity_score` — all rise monotonically with genuineness and can be used to **tune and validate** weights (never as the primary driver — see leakage).
- **Leakage risks:** `saved_by_recruiters_30d`, `search_appearance_30d`, `profile_views_30d`, `offer_acceptance_rate` are outcome-like. Using them as primary drivers would rank "popular but wrong-role" people. Use only as bounded ±10% modifiers / tie-breakers.
- **Honeypots (measured):** non-tech title (12 roles, ~69% of corpus) + AI buzzwords + **zero fundamentals** + "dabbler" summary template. ~927 candidates carry ≥5 core-AI skills under a non-tech title. 63.3% carry the "curious about how AI tools / experimented with ChatGPT" template.
- **Synthetic artifacts:** fictional companies (Wayne Enterprises, Initech, Pied Piper, Globex, Hooli, Stark Industries, Dunder Mifflin, Acme) ≈7,500 each; everyone has exactly English+Hindi; `preferred_work_mode` uniform 25% each; salaries/notice periods plausibly distributed. Company *name* is noise; `company_size` is a mild signal.
- **Misleading data:** buzzword-heavy skill lists on impostors; fluent AI-flavored summaries; high `connection_count` on non-technical networkers.
- **Anything unusual:** the target role is *implicit* (no JD file, no `--job` argument) — a single fixed query. The skill vocabulary (below) reveals it.

---

## SECTION 3 — COMPETITION REVERSE ENGINEERING

- **Hidden evaluation (evidence-based):** The top-100 is judged against a hidden expert-preferred ordering (NDCG/Precision@K flavor) **plus** an automated **honeypot penalty** — the metadata contains an explicit `honeypot_check_done` declaration, and the sample submission is a deliberate trap. Stage-5 interview verifies the code matches declared methodology, so the ranking logic must be genuine and explainable.
- **What judges care about:** (1) genuine, verified, role-aligned experts at the top; (2) **zero impostors** in the top-100; (3) sensible treatment of borderline **career-transition** candidates; (4) recovery of **hidden-gem** profiles that keyword matching misses; (5) trustworthy, recruiter-grade `reasoning`; (6) reproducibility within CPU/5-min/no-network limits.
- **Hidden test cases (planted, measured):**
  1. Non-tech professionals with stuffed AI skills (must be excluded). Evidence: 0.0% fundamentals yet 16.4% buzzwords in non-tech.
  2. Fluent "dabbler" summaries (must not fool semantics). Evidence: 63.3% template prevalence.
  3. Elite candidates with non-standard skill phrasing (must be recovered). Evidence: rare 3–7-count skills concentrated in ml-core.
  4. Genuine specialists with sparse platform signals (`github=-1`, empty assessments) — must not be penalized for missing data.
  5. Well-networked wrong-role candidates (high `saved`/`connections`) — must not leapfrog genuine experts (leakage guard).
- **Traps / intentional failure modes:** keyword-count ranking; pure cosine ranking; treating `-1` as a real number; over-trusting behavioral popularity; hard-requiring a tier-1 degree or GitHub.

---

## SECTION 4 — DATA EXPLORATION REPORT (measured)

**Titles (47 distinct).** 12 non-tech roles dominate (~5,500–5,833 each ≈ **69%**): Business Analyst, HR Manager, Mechanical Engineer, Accountant, Project Manager, Customer Support, Operations Manager, Content Writer, Sales Executive, Civil Engineer, Graphic Designer, Marketing Manager. Generic software (~27%): Software Engineer 3,450, Full Stack 2,873, Cloud 2,836, Java 2,809, .NET 2,788, DevOps 2,787, Mobile 2,757, Frontend 2,738, QA 2,682. Data tier: Analytics Engineer 764, Data Engineer 744, Data Analyst 728, Backend 704, Senior Data Engineer 687. **Genuine ML/AI (target) tier (rare):** ML Engineer 167, AI Research Engineer 153, Data Scientist 145, Senior SWE(ML) 142, Computer Vision Engineer 132, Junior ML Engineer 131, AI Specialist 130, Recommendation Systems Engineer 26, Machine Learning Engineer 24, Applied ML Engineer 23, Search Engineer 23, AI Engineer 21, Senior Data Scientist 19, NLP Engineer 14, Senior NLP Engineer 6, Senior ML Engineer 6, Staff ML Engineer 6, Senior AI Engineer 4, Senior Applied Scientist 4, Lead AI Engineer 3.

**Experience.** YOE min 1.0, p25 3.9, median 6.8, p75 9.9, p95 14.0, max 16.9, mean 7.17. Career-history length: median 3 roles (max 9).

**Skills (133 distinct) — three-tier structure, the key discovery:**
- **Generic non-ML (≈12,000 each, ~12% prevalence):** HTML, CSS, React, Angular, Vue.js, Redux, Next.js, Tailwind, Webpack, TypeScript, JavaScript, Node.js, Java, Go, Rust, Django, Flask, FastAPI, Spring Boot, gRPC, GraphQL, REST APIs, Microservices, SQL, PostgreSQL, MongoDB, Redis, Kafka, Spark, Hadoop, Airflow, dbt, Snowflake, BigQuery, Databricks, ETL, Data Pipelines, Apache Beam, Apache Flink, Docker, Kubernetes, Terraform, CI/CD, AWS, Azure, GCP, Agile, Scrum, Six Sigma, Salesforce CRM, SAP, Tally, Excel, PowerPoint, Figma, Photoshop, Illustrator, Sales, Marketing, SEO, Accounting, Content Writing, Project Management.
- **Buzzword / applied-AI (≈4,700–5,160 each):** Hugging Face Transformers, LangChain, LLMs, RAG, Fine-tuning LLMs, Prompt Engineering, MLOps, MLflow, Kubeflow, BentoML, Weights & Biases, Feature Engineering, Data Science, Time Series, Forecasting, Statistical Modeling, Recommendation Systems, Semantic Search, Vector Search, Embeddings, Sentence Transformers, Information Retrieval, Pinecone, FAISS, Computer Vision, Image Classification, Object Detection, OpenCV, YOLO, CNN, GANs, Diffusion Models, Speech Recognition, ASR, TTS, Reinforcement Learning.
- **Rare high-value cluster (≈1,286–1,401 each):** QLoRA, PEFT, LoRA, Python, PyTorch, TensorFlow, scikit-learn, Machine Learning, Deep Learning, NLP, Milvus, Qdrant, Weaviate, pgvector, OpenSearch, Elasticsearch, Haystack, LlamaIndex, BM25, Learning to Rank.
- **Ultra-rare non-standard phrasing (3–7 each, "hidden gems"):** Information Retrieval Systems, Search Backend, Text Encoders, Vector Representations, Content Matching, Ranking Systems, Search & Discovery, Indexing Algorithms, Search Infrastructure, Workflow Orchestration, Open-source ML libraries, Model Adaptation, Natural Language Processing, Document Processing.

**Proficiency.** intermediate 470,309; beginner 379,097; advanced 109,585; **expert 1,311 (0.13%)**. Expert is extremely rare and concentrated in the rare high-value cluster (QLoRA, OpenSearch, Qdrant, Embeddings, Elasticsearch, BM25, Sentence Transformers, Python, NLP, Fine-tuning LLMs, LangChain, LlamaIndex, scikit-learn, Milvus, LoRA, PyTorch, Learning to Rank, FAISS, TensorFlow, IR, Semantic Search, pgvector, PEFT).

**Activity/recruiter signals.** `saved_by_recruiters_30d`: median 7, p95 18, max 80. `search_appearance_30d`: median 105, p95 278, max 1490. `profile_views_30d`: median 45. `recruiter_response_rate`: median 0.44. `interview_completion_rate` present widely. `github_activity_score`: present for 35.4% (excl −1), median 28.4. `skill_assessment_scores`: present 24.2% overall; score dist median 53.1, p95 77.3.

**Education.** 8 degrees ~evenly split incl. **Ph.D 17.5%**. Fields: relevant (Data Science, ML, AI, CS, IT, Computer Engineering ≈12k each) vs semi (Statistics, Physics, Math ≈6.7k) vs irrelevant (Chemical, Civil, Mechanical, Commerce, MBA, Electrical ≈6.7k). Tiers: tier_1 6.9%, tier_2 27.8%, tier_3 53.2%, tier_4 51.9% (counts across education rows).

**Companies (63).** ~11 fictional/large firms ≈7,500 each (noise); real startups (Swiggy, CRED, Razorpay, Zomato, Mindtree) ≈1,200–1,300 (mild positive). Company **size** distribution: 10001+ 40%, 1001-5000 18%, 201-500 15%.

**Industries.** IT Services 29.9%, Software 22.4%, Manufacturing 22.3%, Conglomerate 7.6%, Paper Products 7.5%, then Fintech, Food Delivery, E-commerce, Consulting, EdTech, SaaS, AI/ML (278). Software/AI-ML/Fintech/SaaS = mild positive; Manufacturing/Paper/Conglomerate = mild negative for this role.

**Certifications.** Generic (AWS Cloud Practitioner, Six Sigma, Scrum Master ≈12k) vs rare ML-specific (AWS ML Specialty 131, Google Cloud ML Engineer 111, DL Specialization 111, NLP Specialization 105, LangChain 100) — rare ones are positive.

**Languages / work mode.** English+Hindi for 100% each; work mode uniform. **Both useless — drop.**

**Predictor ranking:**
- **Strongest:** verified role-core skill mass (fundamentals + search/IR cluster, weighted by proficiency/duration/endorsements/assessment); current_title + career trajectory; expert-proficiency on role-core skills; semantic fit (for hidden gems).
- **Medium:** experience-band fit, skill_assessment scores, relevant field/degree, industry, rare ML certs.
- **Weak/modifier-only:** saved_by_recruiters, search_appearance, github, recruiter_response, interview_completion.
- **Suspicious (leakage):** offer_acceptance_rate, profile_views, saved/search if used as primary driver.
- **Useless (drop):** languages, preferred_work_mode, anonymized_name, company *name*, connection_count (mostly), willing_to_relocate, expected_salary, notice_period (unless used as a soft availability tie-break).

---

## SECTION 5 — ROLE HYPOTHESIS

**Primary hypothesis (confidence: HIGH, ~85%): Senior AI/ML Engineer — Search / Information Retrieval / Semantic Search / RAG / Recommendation Systems (Applied ML).**
Evidence:
1. The rare high-value skill cluster is overwhelmingly an **IR/vector/search/LLM** stack (Vector Search, Semantic Search, Information Retrieval, Embeddings, Sentence Transformers, FAISS/Pinecone/Milvus/Qdrant/Weaviate/pgvector/OpenSearch/Elasticsearch, BM25, Learning to Rank, Haystack, LlamaIndex, RAG, LLMs, Recommendation Systems).
2. **Expert-proficiency** skills are almost exclusively this cluster (QLoRA, OpenSearch, Qdrant, Embeddings, Elasticsearch, BM25, Sentence Transformers, Learning to Rank, FAISS, IR, Semantic Search…).
3. Specialist titles exist precisely here: Recommendation Systems Engineer, Search Engineer, NLP Engineer, Applied ML Engineer, Senior Applied Scientist.
4. Meta-signal: building a candidate **ranking/semantic-search** system is itself this exact role — the competition is recruiting for the skill it tests.

**Secondary hypothesis (confidence: MEDIUM, ~12%): Generalist Senior ML/AI Engineer** (broader ML incl. CV/NLP/LLM). Fully compatible with the primary; the scoring below values general ML fundamentals highly, so this is covered.

**Tertiary (LOW, ~3%): Data Scientist / Applied Scientist.** Also covered by fundamentals + stats fields.

**Action:** Center the target-role definition and skill weighting on the **IR/RAG/search-ML** stack **while** giving full weight to core ML fundamentals. This wins under H1 and degrades gracefully under H2/H3.

**Canonical target-role text (use verbatim for the JD embedding):**
> "Senior AI/ML Engineer specializing in search, information retrieval, semantic search, retrieval-augmented generation (RAG), ranking, and recommendation systems. Strong software and machine-learning fundamentals in Python and PyTorch or TensorFlow; deep learning, NLP, and applied ML; embeddings and sentence transformers; vector databases and approximate nearest-neighbor search (FAISS, Milvus, Qdrant, Weaviate, pgvector, Elasticsearch, OpenSearch); learning-to-rank and BM25; LLMs, fine-tuning (LoRA/QLoRA/PEFT), and RAG pipelines; MLOps and model deployment. 4–9 years of hands-on experience building and shipping production ML/retrieval systems."

---

## SECTION 6 — WINNING STRATEGY

**Strategic insight.** The competition rewards *discrimination*, not *matching*. The decisive lever is **verification**: reward skills that are *proven* (fundamentals present, expert/advanced proficiency, long duration, endorsements, assessment scores, coherent career) and *distrust* skills that are merely *listed*. Impostors were programmatically denied fundamentals and expert proficiency — exploit that gap.

**Exploitation opportunities (each measured):**
1. **Fundamentals gate.** Non-tech impostors have **0.0%** fundamentals. Make role-core fundamentals a dominant, heavily-weighted, verification-gated component. This alone removes the bulk of the trap.
2. **Expert-proficiency detector.** Expert on a role-core skill ⇒ genuine (0.0% of impostors). Strong additive bonus.
3. **Hidden-gem recovery.** Use embeddings so elite candidates with non-standard phrasing ("Ranking Systems", "Text Encoders") are not lost to a keyword dictionary — this directly earns the "candidates recruiters miss" credit.
4. **Coherence gate.** Cross-check title ↔ career ↔ summary ↔ skills. The "dabbler" template + non-tech career + no fundamentals ⇒ crush the score multiplicatively.
5. **Weak-label calibration.** Use `saved_by_recruiters`/`search_appearance`/assessment presence to *tune and validate* weights — but only as bounded modifiers so they never override role/skill fit (leakage guard).

**Signal hierarchy (highest → lowest authority):**
1. Verified role-core skill mass (fundamentals + IR/search cluster, proficiency/duration/endorsement/assessment weighted).
2. Role identity (current_title) + career trajectory technicality.
3. Expert-proficiency on role-core skills (elite marker).
4. Semantic fit (JD ↔ profile) — catches hidden gems, corroborates.
5. Experience-band fit + seniority.
6. Education relevance (field > degree level > tier) + rare ML certs.
7. Behavioral/activity signals — **bounded ±10% modifiers only.**
8. Everything else — tie-breakers or ignored.

**Ranking philosophy.** *Trust proven expertise; distrust decorated profiles; recover the overlooked; let popularity only nudge, never decide.*

---

## SECTION 7 — SYSTEM ARCHITECTURE (single, final)

```
                         candidates.jsonl (100,000 lines)
                                    │
                     [1] INGEST (streaming, line-by-line JSON)
                                    │
                     [2] CLEAN & IMPUTE
                         · map -1 sentinels (github, offer_acc) -> NaN/missing
                         · unicode normalize summaries/descriptions
                         · derive tenure, current-role flags, ages of dates
                                    │
                     [3] FEATURE EXTRACTION  ->  features.parquet
                         role identity | career quality | experience |
                         skills & verification | education | activity |
                         recruiter signals | profile quality | consistency |
                         anti-honeypot | meta
                                    │
        ┌───────────────────────────┴───────────────────────────┐
        │                                                         │
[4] STRUCTURED SCORING                          [5] SEMANTIC EMBEDDINGS
    (pure numpy/pandas)                             · build profile_text per candidate
        │                                           · encode with bge-base-en-v1.5
        │                                           · cache -> embeddings/cand_emb.npy (+ ids)
        │                                           · JD text -> jd_emb.npy (cached)
        │                                           · cosine(JD, profile) -> SemanticFit
        └───────────────────────────┬───────────────────────────┘
                                    │
                     [6] FUSION: Base = weighted sum of components
                                    │
                     [7] GATES & MODIFIERS (multiplicative)
                         · CoherenceGate (anti-honeypot)  [0.15 .. 1.00]
                         · BehavioralMult                 [0.90 .. 1.10]
                         · ActivityMult                   [0.92 .. 1.12]
                         · EliteBonus (expert core skill, PhD-in-field, ML cert)
                                    │
                     [8] CALIBRATION & RANK
                         · FinalScore -> sort desc
                         · take top 100
                         · enforce strictly non-increasing scores
                         · tie-break candidate_id ascending
                                    │
                     [9] REASONING GENERATION (templated, per candidate)
                                    │
                     [10] SUBMISSION WRITER -> submission.csv
                                    │
                     [11] SELF-VALIDATION (validate_submission.py)
```

- **Component descriptions:** [1] `orjson`/`json` streaming reader. [2] schema-driven cleaner. [3] deterministic feature functions → parquet. [4] vectorized scoring over the feature table. [5] SentenceTransformers/BGE with an on-disk cache keyed by `candidate_id`. [6] linear fusion. [7] gates/bonuses. [8] calibration + top-100. [9] reasoning templates. [10] CSV writer with quoting. [11] runs the provided validator.
- **Data flow:** jsonl → parsed dicts → feature table + text → (structured scores ∥ semantic scores) → fused → gated → ranked → csv.
- **Runtime expectations:** Offline precompute of 100k embeddings on **GPU** (RTX 5090): ~1–3 min. Graded `rank.py` run on **CPU** using cached embeddings + vectorized scoring: **<30 s** for 100k. CPU fallback embedding (cache miss / sandbox small sample): bge-base ~a few hundred/sec across many cores.
- **Memory expectations:** feature table <300 MB; embeddings 100k×768 float32 ≈ 307 MB; peak RAM <4 GB (well under 16 GB). Stream the jsonl; never load all 464 MB as one string.
- **Failure handling:** missing embedding cache → embed on CPU with bundled model; corrupt line → skip with logged warning; missing signal → neutral imputation; empty skills → score proceeds (structured floor); any exception in reasoning → fallback template; final guard re-sorts and re-formats to guarantee validator pass.

---

## SECTION 8 — FEATURE ENGINEERING SPECIFICATION

**Global dictionaries (define once as constants).**

- `FUND` (fundamentals; tier weight 1.00): Python, PyTorch, TensorFlow, scikit-learn, Machine Learning, Deep Learning, NLP, Natural Language Processing.
- `CORE_IR` (role-core specialized; tier weight 1.00): Vector Search, Semantic Search, Information Retrieval, Information Retrieval Systems, Embeddings, Sentence Transformers, Text Encoders, Vector Representations, FAISS, Pinecone, Milvus, Qdrant, Weaviate, pgvector, OpenSearch, Elasticsearch, BM25, Learning to Rank, Ranking Systems, Haystack, LlamaIndex, Recommendation Systems, Search & Discovery, Search Backend, Search Infrastructure, Indexing Algorithms, Content Matching.
- `CORE_LLM` (applied LLM/ML; tier weight 0.70): RAG, LLMs, Fine-tuning LLMs, LoRA, QLoRA, PEFT, Hugging Face Transformers, Prompt Engineering, LangChain, Model Adaptation, Document Processing.
- `ML_SUPPORT` (applied ML; tier weight 0.55): MLOps, MLflow, Kubeflow, BentoML, Weights & Biases, Feature Engineering, Data Science, Statistical Modeling, Time Series, Forecasting, Open-source ML libraries, Workflow Orchestration.
- `ML_ADJACENT` (CV/other ML, buzzword-prone; tier weight 0.35): Computer Vision, Image Classification, Object Detection, OpenCV, YOLO, CNN, GANs, Diffusion Models, Speech Recognition, ASR, TTS, Reinforcement Learning.
- `INFRA_POS` (mild ML-infra positive; tier weight 0.12): Python is in FUND; here put Spark, Airflow, SQL, Docker, Kubernetes, AWS, GCP, Azure, BigQuery, Snowflake, Databricks, dbt, ETL, Data Pipelines, Kafka, FastAPI, Flask.
- `GENERIC` (tier weight 0.00): all remaining skills (web/design/sales/accounting/etc.).
- `ML_TITLES` (role-core titles): the 20 genuine ML/AI/DS titles listed in §4. `DATA_TITLES`: Data/Analytics/Backend Engineer, Data Analyst. `SW_TITLES`: the generic software titles. `NONTECH_TITLES`: the 12 non-tech roles.
- `DABBLER_PATTERNS` (regex, lowercased summary): `curious about how ai tools`, `experimented with chatgpt`, `i've been curious`, `augment my work`, `keeping up with ai`, `dabbled`, `exploring (ai|ml)`.

**Helper transforms.**
- `prof_w(p)` = {expert:1.00, advanced:0.75, intermediate:0.45, beginner:0.20}.
- `dur_f(m)` = min(1.0, duration_months / 24).
- `end_f(e)` = 0.5 + 0.5·min(1.0, log1p(e)/log1p(50)).
- `assess_boost(skill)` = if skill in `skill_assessment_scores`: 1.0 + 0.5·(score/100); else 1.0.
- `z(x, col)` = robust percentile rank of x within column (0..1). `clip(x,a,b)` standard.

For every feature below: **Name / Formula / Inputs / Purpose / Normalization / Weight importance / Failure cases.**

### Group: Role Identity
- **title_score** — Formula: map current_title → {CORE_IR-specialist titles (Search/Recommendation/NLP/Applied/Staff/Lead/Senior ML/AI/Applied Scientist):1.00; other ML_TITLES:0.90; DATA_TITLES:0.55; SW_TITLES:0.35; NONTECH_TITLES:0.00}. Inputs: `profile.current_title`. Purpose: primary role identity. Norm: already 0..1. Weight: HIGH. Failure: rare unseen title → default 0.30; a genuine ML person mislabeled → recovered by skills/semantics.
- **trajectory_score** — Formula: (Σ duration_months of career_history roles whose title ∈ ML_TITLES∪DATA_TITLES∪SW_TITLES) / (Σ all duration_months); +0.15 if the most recent role is technical. clip 0..1. Inputs: `career_history[].title,duration_months,is_current`. Purpose: consistent technical career vs one-off pivot. Weight: HIGH. Failure: single-role histories → rely on title_score.
- **RoleIdentity R** = clip(0.70·title_score + 0.30·trajectory_score, 0, 1).

### Group: Career Quality
- **career_progression** — Formula: +1 if titles show ascending seniority (junior→senior/lead/staff) over time, else 0.5; scaled 0..1. Inputs: career_history titles ordered by date. Purpose: growth signal. Weight: LOW-MED.
- **tenure_stability** — Formula: 1 − clip(job_hops_per_year/target, 0,1), where hops = number of roles with duration<12mo. Purpose: penalize erratic history lightly. Weight: LOW.
- **industry_relevance** — Formula: {Software, AI/ML, SaaS, Fintech, E-commerce, EdTech, AdTech:1.0; IT Services, Consulting:0.6; others:0.3} on current_industry. Weight: LOW-MED.

### Group: Experience
- **ExperienceFit E** — Formula: triangular/Gaussian peak on [4,9] yrs: `E = exp(-((yoe - 6.5)^2)/(2·3.0^2))`, then +0.05 if title contains Senior/Lead/Staff/Principal, clip 0..1. Inputs: `years_of_experience`, title. Purpose: role sweet-spot, not monotonic. Weight: MED. Failure: yoe missing → set 0.5.

### Group: Skills (core scoring backbone)
- **skill_mass_raw** — Formula: Σ over skills of `tier_w(name) · prof_w(prof) · dur_f(dur) · end_f(end) · assess_boost(name)`. Inputs: `skills[]`, `skill_assessment_scores`. Purpose: verified, weighted evidence of role-relevant competence. Norm: none yet. Weight: HIGHEST.
- **SkillFit S** — Formula: `S = tanh(skill_mass_raw / 6.0)` (6.0 chosen so ~4 strong verified core skills → S≈0.8). Norm: 0..1. Weight: HIGHEST. Failure: empty skills → S=0.
- **core_skill_count** — Formula: count of distinct skills in FUND∪CORE_IR with prof≥intermediate. Purpose: breadth of genuine core. Feeds reasoning + gate.

### Group: Skill Verification / Anti-Fake Expertise
- **fundamentals_count** — Formula: |{skills in FUND with prof≥beginner}|. Purpose: THE genuine/impostor separator (non-tech=0). Weight: CRITICAL (feeds gate).
- **expert_core_flag** — Formula: 1 if any skill in FUND∪CORE_IR has prof==expert, else 0. Purpose: elite marker (0% of impostors). Weight: HIGH (bonus).
- **assessment_alignment** — Formula: mean assessment score over assessed skills that are in FUND∪CORE_IR∪CORE_LLM, /100. Purpose: objective verification. Weight: MED. Failure: no assessments (75.8%) → neutral (do not penalize).
- **unverified_buzz_ratio** — Formula: (# skills in CORE_LLM∪ML_ADJACENT with end==0 AND dur==0) / max(1, total_skills). Purpose: detect decoration. Weight: MED (feeds honeypot).

### Group: Education
- **field_relevance** — Formula: {Data Science, Machine Learning, Artificial Intelligence, Computer Science, Information Technology, Computer Engineering:1.0; Statistics, Mathematics, Physics, Electronics:0.6; else:0.2} = max over education rows. Weight: MED.
- **degree_level** — Formula: {Ph.D:1.0; M.*:0.75; B.*:0.5}. Weight: LOW-MED.
- **inst_tier** — Formula: {tier_1:1.0; tier_2:0.7; tier_3:0.45; tier_4:0.3; unknown:0.4} max. Weight: LOW (never gate on it).
- **EducationQuality Ed** = clip(0.55·field_relevance + 0.30·degree_level + 0.15·inst_tier, 0,1). Failure: no education → Ed=0.4 neutral.

### Group: Activity
- **activity_index** — Formula: mean of z(saved_by_recruiters_30d), z(search_appearance_30d), z(profile_views_30d), and (github_activity_score/100 if ≠ −1 else neutral 0.35). Norm 0..1. Purpose: recruiter-interest weak label. Weight: MODIFIER ONLY.

### Group: Recruiter Signals
- **reliability_index** — Formula: mean of recruiter_response_rate, interview_completion_rate, and open_to_work_flag(→{true:0.7,false:0.4}); offer_acceptance_rate included only if ≠ −1. Norm 0..1. Purpose: availability/reliability. Weight: MODIFIER ONLY.

### Group: Profile Quality
- **quality_index** — Formula: 0.5·(profile_completeness_score/100) + 0.2·verified_email + 0.15·verified_phone + 0.15·linkedin_connected. Purpose: trust polish, tie-break. Weight: LOW.

### Group: Semantic
- **SemanticFit M** — Formula: cosine(jd_emb, profile_emb) rescaled `M = clip((cos + 1)/2, 0, 1)` then min-max stretched across the corpus to spread the top. Inputs: profile_text (below) + JD text. Purpose: holistic fit + hidden-gem recovery. Weight: HIGH. Failure: embedding unavailable → M=median(0.5) so structured score still ranks.
  - **profile_text** = `headline + ". " + summary + ". Current role: " + current_title + ". Skills: " + top-15 skills by (tier_w·prof_w) joined + ". " + first two career_history descriptions (truncated 400 chars each)`.

### Group: Consistency
- **title_summary_coherence** — Formula: 1 − (1 if summary narrates a non-tech career (regex: "marketing manager", "sales", "hr ", "accountant", "mechanical", "civil", "content writer", "operations") while current_title ∈ ML_TITLES∪SW_TITLES else 0). Purpose: detect planted incoherence. Weight: MED (feeds honeypot).
- **skill_title_coherence** — Formula: 1 if (title ∈ ML_TITLES ⇒ fundamentals_count≥1 OR core_skill_count≥2) else 0.4. Purpose: title backed by real skills.

### Group: Anti-Honeypot (see §10 for full system)
- **HoneypotScore H** ∈ [0,1] — additive rule sum (defined in §10), capped at 1.0. Weight: CRITICAL (drives the gate).

### Group: Meta Features
- **has_any_core** = 1 if (fundamentals_count≥1 OR core_skill_count≥1). **is_transition_candidate** = 1 if trajectory shows non-ML→ML movement with ≥1 verified fundamental (protects genuine transitions from the gate). **signal_completeness** = fraction of redrob_signals present (non-sentinel).

---

## SECTION 9 — EMBEDDING STRATEGY (single choice)

- **Model:** `BAAI/bge-base-en-v1.5`.
- **Dimensions:** 768 (float32).
- **Why this model wins:** Top-tier MTEB retrieval quality in a size that (a) precomputes 100k profiles on the RTX 5090 in 1–3 minutes and (b) still runs on CPU for the sandbox small-sample path and, if needed, the full 100k within the 5-minute budget across the Ryzen 9's many cores. bge-large would risk the CPU fallback/sandbox path; MiniLM would sacrifice the hidden-gem recall that is central to winning. bge-base is the decisive balance. Use BGE's recommended query instruction on the JD side: prepend `"Represent this sentence for searching relevant passages: "` to the JD text; encode profiles without instruction (passage mode). Normalize embeddings (unit norm) so cosine = dot product.
- **Exact text fields:** JD = the canonical target-role text in §5. Candidate = `profile_text` defined in §8 (Semantic group).
- **Batching strategy:** GPU offline: batch_size 256, fp16, `normalize_embeddings=True`, `show_progress_bar` off in prod. CPU fallback: batch_size 32, int8/onnx if available, thread count = physical cores.
- **Caching strategy:** Offline `precompute_embeddings.py` writes `embeddings/cand_emb.npy` (float32, N×768) and `embeddings/cand_ids.npy` (aligned candidate_id order) and `embeddings/jd_emb.npy`. At runtime `rank.py` loads the cache; for any candidate_id not in cache (sandbox/new sample) it encodes on CPU with the **same** bundled model and appends. `pre_computation_required: true`, `has_network_during_ranking: false` (model weights bundled in `models/bge-base-en-v1.5/`).
- **Expected runtime:** offline precompute ~1–3 min (GPU). Runtime cosine over 100k: <1 s (single matvec). Full CPU re-embed (worst case, no cache): ~3–4 min on Ryzen 9 — still inside 5 min; but the shipped cache makes the graded run <30 s total.
- **Expected memory:** cache 307 MB on disk; ~1.5 GB RAM during encode; <1 GB at scoring.
- **Expected performance:** recovers non-standard-phrasing "hidden gems" and corroborates structured scores; contributes ~20% of Base.

---

## SECTION 10 — HONEYPOT DETECTION SYSTEM

**Why these candidates must be removed:** the dataset plants impostors (non-tech professionals with stuffed AI skills, fluent "dabbler" summaries, decorated buzzword lists) precisely to punish keyword/semantic-only rankers. Judges apply a honeypot penalty; a single impostor in the top-100 is a large scoring and credibility loss.

Compute per candidate a **HoneypotScore H ∈ [0,1]** as a capped sum of weighted rules, then convert to a multiplicative **CoherenceGate G = clip(1 − 0.85·H, 0.15, 1.0)**.

### Hard rules (each adds to H; strong)
- **HR1 non-tech title + AI buzzwords + zero fundamentals** (+0.45): current_title ∈ NONTECH_TITLES AND (≥1 skill in CORE_LLM∪ML_ADJACENT∪CORE_IR) AND fundamentals_count==0. *Evidence: non-tech have 0.0% fundamentals yet 16.4% list buzzwords.*
- **HR2 title/summary incoherence** (+0.25): `title_summary_coherence == 0` (summary narrates a different, non-technical career than the title). *Planted incoherence.*
- **HR3 non-tech career trajectory** (+0.20): trajectory_score < 0.15 (essentially no technical roles ever) while claiming AI skills.

### Soft rules (each adds to H; moderate)
- **SR1 dabbler template** (+0.12): summary matches ≥1 `DABBLER_PATTERNS` AND fundamentals_count==0. *(Template alone is common — 63%; only penalize when unaccompanied by real fundamentals.)*
- **SR2 unverified buzz** (+0.12): `unverified_buzz_ratio` > 0.4 (many AI skills with 0 endorsements AND 0 duration).
- **SR3 buzzword-without-core** (+0.10): has CORE_LLM/ML_ADJACENT skills but core_skill_count(FUND∪CORE_IR)==0.
- **SR4 no verification anywhere** (+0.08): no assessments AND no endorsements on any AI skill AND github==−1.

### Confidence rules (adjust, do not zero genuine transitions)
- **CR1 transition protection** (−0.30 to H): `is_transition_candidate == 1` (verified ≥1 fundamental AND coherent technical adjacency, e.g. Data/Backend Engineer moving to ML like the observed Backend→ML profile). Protects real career-changers from over-penalization.
- **CR2 expert override** (−0.40 to H): `expert_core_flag == 1` (expert on a FUND/CORE_IR skill — 0% of impostors have this). A verified expert is never a honeypot.
- **CR3 assessment override** (−0.20 to H): assessment_alignment ≥ 0.6 on core skills.

**H = clip(Σ hard + Σ soft + Σ confidence, 0, 1).** Then **G = clip(1 − 0.85·H, 0.15, 1.0).**

**Effect (intended, measured basis):** a classic impostor (HR Manager, buzzwords, 0 fundamentals, dabbler summary) accumulates H ≈ 0.45+0.12+0.12 ≈ 0.69 → G ≈ 0.41, and additionally its Base is already low (title_score 0, SkillFit low because tier weights on buzzwords are ≤0.70 and unverified) → it cannot reach the top-100. A genuine ML engineer has H ≈ 0 (often negative→clipped to 0 via overrides) → G = 1.0.

---

## SECTION 11 — SCORING SYSTEM (exact)

All components are in [0,1] as defined in §8. Constants are fixed below.

**Base score (linear fusion):**
```
Base = 0.30 · S       (SkillFit — verified role-core skill mass)
     + 0.24 · R       (RoleIdentity)
     + 0.20 · M       (SemanticFit)
     + 0.12 · E       (ExperienceFit)
     + 0.08 · Ed      (EducationQuality)
     + 0.06 · Qmix    where Qmix = 0.5·quality_index + 0.3·industry_relevance + 0.2·career_progression
```
(Weights sum to 1.00. Rationale: S+R+M = 0.74 encode the whole genuine/impostor + hidden-gem decision; E/Ed/Qmix are refinements.)

**Elite additive bonuses (added to Base, then Base re-clipped to [0,1]):**
```
Base += 0.05 · expert_core_flag
Base += 0.03 · (1 if candidate holds a rare ML cert {AWS ML Specialty, Google Cloud Professional ML Engineer, Deep Learning Specialization, NLP Specialization, LangChain for LLM App Dev} else 0)
Base += 0.03 · (1 if degree_level==1.0 (Ph.D) AND field_relevance==1.0 else 0)
Base += 0.02 · min(1, hidden_gem_count/2)   # skills in non-standard-phrasing set present with prof>=intermediate
Base = clip(Base, 0, 1)
```

**Multiplicative gates and modifiers:**
```
CoherenceGate   G  = clip(1 - 0.85·H, 0.15, 1.00)                     # §10
BehavioralMult  B  = clip(0.90 + 0.20·reliability_index, 0.90, 1.10)
ActivityMult    A  = clip(0.92 + 0.20·activity_index,    0.92, 1.12)

FinalScore = Base · G · B · A
```

**Calibration & normalization:**
- Compute FinalScore for all 100k. Rank descending.
- **Score spreading for output:** to satisfy the "strictly non-increasing" rule and produce readable distinct scores, min-max scale the top-100 FinalScores into [0.50, 0.99] preserving order: `out_score[i] = round(0.50 + 0.49·(FinalScore[i] − min100)/(max100 − min100 + 1e-9), 4)`. If any adjacent equal after rounding, keep as-is (equal scores are legal) and rely on the tie-break rule.
- **Tie-break:** if two candidates share an (out_score), order by `candidate_id` ascending (validator requires this for equal scores).

**All numeric constants (single source of truth):** skill tier weights (§8), prof_w {1.00/0.75/0.45/0.20}, dur cap 24, endorse cap 50, tanh divisor 6.0, experience peak μ=6.5 σ=3.0, fusion weights {S .30, R .24, M .20, E .12, Ed .08, Qmix .06}, bonuses {.05,.03,.03,.02}, gate slope 0.85 floor 0.15, B∈[.90,1.10], A∈[.92,1.12], output range [0.50,0.99], round 4 decimals.

---

## SECTION 12 — RANKING PIPELINE (raw candidate → final score)

For each candidate dict:
1. **Parse & clean:** extract fields; map `github_activity_score==−1`→NaN, `offer_acceptance_rate==−1`→NaN; unicode-normalize `summary`, `descriptions`.
2. **Skill features:** compute per-skill `tier_w·prof_w·dur_f·end_f·assess_boost`; sum → `skill_mass_raw`; `S=tanh(skill_mass_raw/6)`; compute `fundamentals_count`, `core_skill_count`, `expert_core_flag`, `unverified_buzz_ratio`, `hidden_gem_count`, `assessment_alignment`.
3. **Identity:** `title_score`, `trajectory_score` → `R`.
4. **Experience/Education:** `E`, `field_relevance`, `degree_level`, `inst_tier` → `Ed`.
5. **Quality/industry/progression:** `quality_index`, `industry_relevance`, `career_progression` → `Qmix`.
6. **Semantic:** look up profile embedding (cache or CPU encode) → `M = rescaled cosine(jd_emb, profile_emb)`.
7. **Consistency & honeypot:** `title_summary_coherence`, `skill_title_coherence`, `is_transition_candidate`; evaluate all §10 rules → `H` → `G`.
8. **Modifiers:** `reliability_index`→`B`; `activity_index`→`A`.
9. **Fuse:** `Base` (§11) + elite bonuses, clip.
10. **Combine:** `FinalScore = Base·G·B·A`.
11. **Persist:** store FinalScore + all component values (for reasoning & audit).
After all candidates: sort desc → top 100 → spread scores → tie-break → reasoning → CSV.

---

## SECTION 13 — VALIDATION FRAMEWORK (no labels)

Build `validate_quality.py` (separate from the format validator). Pass/fail criteria are explicit.

- **Weak-supervision correlation:** Spearman corr between FinalScore and a proxy = `z(saved_by_recruiters)+z(search_appearance)+assessment_presence+fundamentals_count`. **Pass:** ρ ≥ 0.55 overall (positive but not near 1.0 — near-1.0 would mean we merely relearned popularity/leakage).
- **Audit set — genuine positives:** sample 150 candidates with title ∈ ML_TITLES AND fundamentals_count≥1. **Pass:** ≥90% appear in top-5% of scores.
- **Audit set — honeypots (hard negatives):** sample 150 with title ∈ NONTECH_TITLES AND ≥5 skills in CORE_LLM∪ML_ADJACENT AND fundamentals_count==0. **Pass:** **0** appear in the top-100; ≥95% fall below the 50th percentile.
- **Synthetic tests:** programmatically craft (a) a perfect ML profile, (b) a keyword-stuffed non-tech clone of it, (c) a genuine transition profile, (d) a sparse-signal genuine expert. **Pass:** rank order a > d > c(low), and a not beaten by b.
- **Adversarial test:** take a real top candidate, strip all fundamentals & set all AI skills to beginner/0-endorse/0-dur; score must drop by ≥40%. Take a honeypot, inject one verified expert fundamental; H must drop via CR2.
- **Hidden-gem test:** candidates whose skills use only non-standard phrasing (Ranking Systems/Text Encoders/Semantic Search) with prof≥advanced must land in top-10% (semantic recovery working). **Pass:** ≥60% do.
- **Stability test:** perturb every fusion weight by ±20% (Monte-Carlo, 25 runs); **Pass:** top-100 set Jaccard ≥ 0.85 vs base, and 0 honeypots enter in any run.
- **Format test:** run the provided `validate_submission.py` — **Pass:** "Submission is valid."

---

## SECTION 14 — REASONING GENERATION

Requirements: recruiter-quality, concise (≤200 chars recommended), evidence-based, CSV-safe (writer must quote the field; avoid unescaped newlines). Build from stored component values.

**Template (fill placeholders, drop empty clauses):**
```
{Seniority} {RoleLabel}, {yoe} yrs{TransitionClause}; {n_core} verified core skills ({top3_skills_with_prof}); {SpecClause}{AssessClause}{EduClause}{SignalClause}.
```
Where:
- `RoleLabel` = current_title (or inferred role if title generic but skills strong).
- `TransitionClause` = " (transitioning from {prev_domain} to ML)" if is_transition_candidate.
- `top3_skills_with_prof` = top 3 by (tier_w·prof_w), e.g. "PyTorch·expert, Vector Search·advanced, RAG·advanced".
- `SpecClause` = "search/IR & RAG specialist; " if core_skill_count(CORE_IR)≥2.
- `AssessClause` = "assessed {score}/100 on {skill}; " if a core assessment exists.
- `EduClause` = "{degree} in {field}{, tier_1} ; " if field_relevance high.
- `SignalClause` = "saved by {saved} recruiters (top {pct}%)" if activity high, else "open to work, {response}% recruiter response".

**Examples (top pick):** `Senior ML Engineer, 6.4 yrs; 5 verified core skills (PyTorch·expert, Vector Search·advanced, RAG·advanced); search/IR & RAG specialist; assessed 82/100 on Embeddings; saved by 40 recruiters (top 2%).`
**Promoted transition:** `Backend/Data Engineer, 6.9 yrs (transitioning to ML); 3 verified core skills (Spark·advanced, NLP·advanced, Fine-tuning LLMs·advanced); solid data-infra base; PhD-level field; open to work, 60% recruiter response.`
**Never** produce reasoning that praises a honeypot; if H>0.3 the candidate won't be in top-100 anyway.

---

## SECTION 15 — PERFORMANCE OPTIMIZATION

- **Vectorization:** after feature extraction, hold everything in a pandas/numpy table; compute all scores as column ops (no per-row Python loops in the hot path). Skill features: precompute a dict of skill→tier_w once; use list comprehensions per candidate during the single parse pass.
- **Caching:** embeddings cached to `.npy` (§9). Feature table cached to `features/features.parquet` so scoring re-runs skip parsing.
- **Batching:** embeddings batched (256 GPU / 32 CPU). JSON parse streamed line-by-line with `orjson` (fallback `json`).
- **Parallelism:** offline embedding on GPU; feature parse can use `multiprocessing` over line chunks if needed (optional — single-thread parse of 100k ≈ 20–40 s is acceptable).
- **Embedding reuse:** JD embedded once; cosine = single `cand_emb @ jd_emb` (both unit-normalized).
- **Estimates:** graded `rank.py` (cache present) — parse+features ~30 s, scoring <2 s, cosine <1 s, write+validate <2 s ⇒ **~35 s total on CPU**, peak RAM **<4 GB**, GPU **0** at ranking time. Offline precompute ~1–3 min GPU, ~2 GB VRAM. Comfortably within the 5-min/16-GB/no-GPU/no-network competition envelope.

---

## SECTION 16 — FILE STRUCTURE

```
repo/
├── plan.md                         # this file
├── rank.py                         # ENTRY POINT: candidates.jsonl -> submission.csv (CPU, no network)
├── precompute_embeddings.py        # OFFLINE (GPU): builds embeddings/*.npy cache
├── validate_quality.py             # no-label quality/audit/stability tests (§13)
├── requirements.txt                # pinned deps
├── submission_metadata.yaml        # filled from template
├── README.md                       # run instructions + methodology_summary (<=200 words)
├── src/
│   ├── __init__.py
│   ├── config.py                   # ALL constants: dictionaries, weights, thresholds (§8,§11)
│   ├── io_utils.py                 # streaming jsonl reader, csv writer (quoted)
│   ├── clean.py                    # sentinel mapping, unicode, date/tenure derivations
│   ├── skills.py                   # skill tiering + verification features (§8)
│   ├── features.py                 # all non-semantic features -> feature table
│   ├── embeddings.py               # bge-base load (local), encode, cache load/append, cosine
│   ├── honeypot.py                 # H score + CoherenceGate (§10)
│   ├── scoring.py                  # Base, bonuses, modifiers, FinalScore, calibration (§11)
│   ├── reasoning.py                # templated reasoning (§14)
│   └── submission.py               # rank, spread, tie-break, write, self-validate
├── models/
│   └── bge-base-en-v1.5/           # bundled model weights (offline, no network)
├── data/
│   └── candidates.jsonl            # provided at runtime via --candidates
├── features/
│   └── features.parquet            # cached feature table (regenerated if stale)
├── embeddings/
│   ├── cand_emb.npy                # N x 768 float32 (unit-normalized)
│   ├── cand_ids.npy                # aligned candidate_id order
│   └── jd_emb.npy                  # 768-d JD embedding
├── cache/                          # scratch
└── outputs/
    └── submission.csv              # final output
```
`rank.py` CLI: `--candidates <path>` (default ./data/candidates.jsonl), `--out <path>` (default ./outputs/submission.csv), `--no-cache` (force CPU re-embed). Must match the metadata `reproduce_command`.

---

## SECTION 17 — IMPLEMENTATION ORDER (checklist)

1. Create repo structure (§16) and `requirements.txt` (numpy, pandas, pyarrow, orjson, sentence-transformers or transformers+torch, scipy, pyyaml).
2. Implement `src/config.py`: all skill dictionaries, prof_w, tier weights, fusion weights, thresholds, DABBLER regex, JD text, ML_TITLES/NONTECH_TITLES sets, rare-cert/field sets.
3. Implement `src/io_utils.py`: streaming jsonl reader; quoted CSV writer.
4. Implement `src/clean.py`: sentinel→NaN, unicode normalize, tenure/date derivations.
5. Implement `src/skills.py`: per-skill scoring + all verification features.
6. Implement `src/features.py`: build full feature table; write `features/features.parquet`.
7. Implement `src/embeddings.py`: load bundled bge-base; `build_profile_text`; encode; cache load/append; cosine → M.
8. Implement `precompute_embeddings.py` (GPU): encode all 100k, write cache. Run it once offline.
9. Implement `src/honeypot.py`: H rules (§10) → CoherenceGate.
10. Implement `src/scoring.py`: Base + bonuses + modifiers → FinalScore + calibration/spread.
11. Implement `src/reasoning.py`: templates (§14).
12. Implement `src/submission.py`: rank, top-100, spread scores, tie-break, write, then call the provided `validate_submission.py` programmatically.
13. Implement `rank.py`: wire the pipeline end-to-end with the CLI.
14. Implement `validate_quality.py`: run all §13 tests; print pass/fail.
15. Run `rank.py` on `candidates.jsonl`; confirm `validate_submission.py` prints "Submission is valid."
16. Run `validate_quality.py`; ensure all pass criteria met; if honeypots leak into top-100, raise gate slope / lower tanh divisor until leakage = 0.
17. Hand-inspect the top-100 and reasoning strings; fix any pathological picks.
18. Fill `submission_metadata.yaml` (pre_computation_required: true; uses_gpu_for_inference: false; has_network_during_ranking: false) and write README methodology_summary.
19. Time the end-to-end CPU run; confirm <5 min. Freeze.

---

## SECTION 18 — FAILURE ANALYSIS (top 50: symptom → root cause → fix)

1. Honeypots in top-100 → gate too weak → raise gate slope (0.85→0.92) / add HR weight.
2. Top-100 all non-tech buzzword profiles → ranking by keyword count/cosine only → ensure S uses tier weights + verification, not raw counts.
3. Genuine transitions dumped to bottom → gate over-penalizes → ensure CR1 transition protection active.
4. Real experts with sparse signals missed → penalizing missing data → impute neutral, never low.
5. `-1` treated as value → github/offer_acc poison scores → map to NaN in clean.py.
6. Validator "score must be non-increasing" → float rounding created rise → sort by FinalScore then assign monotone spread; round consistently.
7. Validator "tie-break candidate_id ascending" → equal scores misordered → stable sort by (−score, candidate_id).
8. Validator "exactly 100 rows" → dedupe/short list → assert len==100 before write.
9. Validator "candidate_id pattern" → malformed id passthrough → validate regex on read.
10. Non-UTF-8 write → default encoding → open with encoding="utf-8".
11. Reasoning breaks CSV (commas/newlines) → unquoted field → use csv.writer with QUOTE_MINIMAL; strip newlines.
12. Runtime >5 min → CPU re-embedding 100k → ship embedding cache; load, don't recompute.
13. Network call at runtime → model auto-download → bundle weights in models/, set HF_HUB_OFFLINE=1.
14. GPU used at ranking → torch picks cuda → force device="cpu" in rank.py.
15. OOM loading 464 MB file → json.load whole file → stream line-by-line.
16. Embedding cache/id misalignment → order drift → store ids array aligned to emb rows; index by id.
17. Cache miss on new sample → KeyError → CPU-encode missing ids and append.
18. bge query/passage asymmetry ignored → weaker recall → add BGE query instruction to JD only.
19. Embeddings not normalized → cosine wrong → normalize on encode.
20. SemanticFit dominates → M weight too high / stuffers score high on cosine → keep M at 0.20, gate still applies.
21. Fundamentals dict misspelled skill names → 0 matches → match case-insensitively against exact dataset names (§4 list).
22. Skill name variants (e.g., "Natural Language Processing" vs "NLP") → missed → include both in FUND.
23. Hidden gems lost → dictionary-only skills → include CORE_IR non-standard phrasings + rely on M.
24. Expert bonus never triggers → proficiency compare wrong → compare lowercased == "expert".
25. tanh saturates → everyone S≈1 → tune divisor (6.0) so p95 core candidate ≈0.85.
26. Experience penalizes seniors (14 yrs) → σ too tight → σ=3.0 keeps 10–13 yrs reasonable; add seniority bonus.
27. Education gate excludes non-tier-1 → bias → education is additive/low weight, never a gate.
28. PhD over-rewarded (17.5% have it) → bonus only when field_relevant AND PhD.
29. Industry over-penalizes Manufacturing genuine ML → industry weight low (in Qmix 0.06).
30. Company name used as signal → fictional noise → use company_size only.
31. Languages/work_mode used → zero information → drop.
32. connection_count inflates networkers → excluded from primary → in activity modifier only, bounded.
33. offer_acceptance leakage → outcome variable → include only when ≠−1 and only in reliability modifier.
34. saved/search drive ranking → leakage → bounded ±≤12% modifier only.
35. Duplicate candidate_ids in output → multiple parses → dedupe by id keeping first.
36. Score spread produces <100 distinct but with wrong tie order → equal scores allowed; ensure id-ascending tie order.
37. Rounding to 4 dp collapses top scores to equal → spread into [0.50,0.99] before rounding.
38. Empty skills candidate errors → division by zero → guard max(1, …); S=0.
39. Missing summary → embedding text empty → fall back to headline+title+skills.
40. Regex dabbler false positives on genuine → SR1 only fires when fundamentals_count==0.
41. Coherence regex flags genuine multi-domain → keep HR2 conservative; overridden by CR2/CR3.
42. Feature parquet stale after code change → check mtime/schema; regenerate if mismatch.
43. Different candidates.jsonl at grading (same file expected) → keep pipeline file-agnostic; cache keyed by id.
44. Sandbox small sample has no cache → CPU-encode sample (fast) — verified path.
45. Score all-zero (all gated) → gate floor 0.15 prevents total collapse; sanity assert max FinalScore>0.
46. Non-deterministic ordering across runs → set stable sort + fixed seeds; no randomness in scoring.
47. Reasoning too long / truncates mid-word → cap at 220 chars on word boundary.
48. Validator run path wrong → call with the output path; assert exit "valid".
49. requirements unpinned → env drift → pin versions in requirements.txt.
50. Overfitting weights to audit set → keep audit sets diverse + run stability test (§13) before freezing.

---

## SECTION 19 — SUBMISSION STRATEGY

Process (in `src/submission.py`):
1. Rank all candidates by FinalScore descending; stable secondary key candidate_id ascending.
2. Select top 100.
3. **Score formatting:** spread top-100 FinalScores into [0.50, 0.99] preserving order (§11), round to 4 decimals; guarantee non-increasing by construction; if adjacent equal, allowed.
4. **Rank formatting:** integers 1..100, assigned by sorted order.
5. **Tie-break:** for equal output scores, ensure candidate_id ascending.
6. **Reasoning formatting:** ≤~220 chars, CSV-quoted, no newlines.
7. **Write:** UTF-8 CSV, header exactly `candidate_id,rank,score,reasoning`, exactly 100 data rows.
8. **Validation checks:** programmatically run the provided `validate_submission.py` on the output; assert it prints "Submission is valid." Also assert: 100 unique ids, ranks 1..100 complete, scores non-increasing, ties id-ascending.
9. Save to `outputs/submission.csv` (and a copy named `<team_id>.csv` for portal upload).

---

## SECTION 20 — FINAL BLUEPRINT (one page)

**Problem.** Rank 100,000 candidates for one implicit role — a **Senior AI/ML Engineer in Search / IR / Semantic Search / RAG / Recommendation Systems** (confidence HIGH; evidence: the rare, expert-concentrated IR/vector skill cluster) — and output the top 100. The dataset is a **honeypot trap**: ~69% non-tech professionals, many stuffed with AI buzzwords and fluent "dabbler" summaries; the `sample_submission.csv` demonstrates the trap and its IDs don't match real data (format-only).

**Winning insight (measured).** Genuine engineers are separated from impostors by verification signals impostors lack: **ML fundamentals** (Python/PyTorch/TF/sklearn/ML/DL/NLP) present in 79.6% of ML-core vs **0.0%** of non-tech; **expert proficiency** on core skills in 14.9% vs **0.0%**; and monotonic platform behavior (saved/search). A small elite uses **non-standard skill phrasing** that only embeddings recover.

**Architecture.** Coherence-Gated Hybrid Scorer: stream → clean (`-1`→missing) → features → structured score ∥ bge-base-en-v1.5 semantic fit (cached) → `Base = 0.30·SkillFit + 0.24·RoleIdentity + 0.20·SemanticFit + 0.12·Experience + 0.08·Education + 0.06·Qmix` + elite bonuses, then `FinalScore = Base · CoherenceGate(anti-honeypot) · BehavioralMult · ActivityMult` → top-100 → spread [0.50,0.99] → tie-break id-asc → templated recruiter reasoning → CSV → self-validate.

**Anti-honeypot (decisive).** HoneypotScore H from hard rules (non-tech title + buzzwords + **zero fundamentals**; title/summary incoherence; non-tech trajectory) + soft rules (dabbler template w/o fundamentals; unverified buzz; buzzword-without-core) − confidence overrides (transition protection; expert override; assessment override). `Gate = clip(1−0.85·H, 0.15, 1.0)`. Target: **0 impostors in top-100.**

**Skills backbone.** Weight verified role-core skills only: tiers FUND=1.0, CORE_IR=1.0, CORE_LLM=0.70, ML_SUPPORT=0.55, ML_ADJACENT=0.35, INFRA_POS=0.12, GENERIC=0.0; each ×proficiency×duration×endorsement×assessment; `S=tanh(sum/6)`. Fundamentals presence and expert-core flag are the genuine/impostor lever.

**Embeddings.** One model: **BAAI/bge-base-en-v1.5** (768-d, unit-normalized, BGE query-instruction on JD). Precompute 100k offline on GPU; ship `.npy` cache; runtime cosine <1 s on CPU; CPU fallback for sandbox samples. No network, no GPU at ranking.

**Validation (no labels).** Genuine-positive recall (≥90% in top-5%), **honeypot leakage = 0 in top-100**, hidden-gem recovery (≥60% top-10%), weak-label Spearman ρ 0.55–0.85 (not ~1.0), ±20% weight stability (Jaccard ≥0.85), plus the official format validator.

**Compliance.** ~35 s CPU run, <4 GB RAM, no GPU/network at ranking; `pre_computation_required: true`. `reproduce_command: python rank.py --candidates ./candidates.jsonl --out ./submission.csv`.

**One-line thesis.** *Trust proven expertise, distrust decoration, recover the overlooked, let popularity only nudge — and the top-100 becomes the list an elite recruiter would actually pick.*
