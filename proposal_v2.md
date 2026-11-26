# Relevant but Not Sufficient: Does Cross-Encoder Reranking Make Small LLMs Over-Commit on Unverifiable Scientific Claims?

**COMP4150 Advanced Topics in Machine Learning: Coursework Proposal (v2, revised)**
Abdullah Haque (20400297) · Samien Shaheed (20291244)
Topic area: Retrieval-Augmented Generation

---

## 0. What changed from v1

| # | Issue in v1 | Fix in v2 | Section |
|---|---|---|---|
| 1 | The claim–context similarity meter was unnamed. If it is one of the rerankers under test, the RQ2 dose–response is circular. | The meter is a fixed model **used in no rung** (`intfloat/e5-base-v2` cosine). A second meter serves as a robustness check. | 3.7 |
| 2 | P4 ("at least as much over-commitment") cannot be confirmed by a CI that includes zero. | Recast as a **non-inferiority test** with a pre-set margin of 3 percentage points. | 3.1, 3.8 |
| 3 | NEI labels were judged only against cited abstracts, not the full corpus, so some "over-commits" may be correct. | An error-analysis category for "possible real evidence elsewhere", a count of these, and a stated limitation. | 3.10 |
| 4 | Floor or ceiling risk: a 3B model stuck near 0% or 100% NEI recall cannot show an effect. | A **pre-flight gate** on the tuning set: rung-4 NEI recall must fall in [25%, 75%] before the prompt is frozen. | 3.6 |
| 5 | Small NEI sample, unknown minimum detectable effect (MDE). | Exact counts plus a simulation-based MDE **before** test runs, with a pre-set rule if the MDE is too large. | 3.3, 3.8 |
| 6 | Many tests, no correction for multiple comparisons. | P1, P4 and P5 are **confirmatory** with Holm–Bonferroni (P1 and P5 two-sided; P4 one-sided non-inferiority). Everything else is exploratory. | 3.8 |

---

## 1. Introduction

Many RAG systems add a cross-encoder reranker after first-stage retrieval. Rerankers are trained to judge whether a document is *about* the query, not whether it *proves or disproves* it. When the corpus holds no evidence for a claim, the reranker still fills the top-5 with the most on-topic abstracts available. These are documents that resemble evidence without being evidence: for "vitamin C prevents colds in children", a study of vitamin C in adults, or of zinc in children.

We test whether this makes a small (~3B) instruct LLM over-commit, meaning it predicts SUPPORTS or CONTRADICTS when the correct answer is NOT ENOUGH INFO (NEI). We use SciFact, whose NEI claims define exactly when abstention is correct. We compare hybrid retrieval with and without a reranker while holding the generator and prompt fixed. We then test whether any effect comes from reranker quality or from the relevance objective, by comparing a stronger reranker and a reranker fine-tuned on SciFact evidence labels.

## 2. Background (condensed)

- **Distractors hurt generation.** Shi et al. (2023), Chen et al. (2024, RGB benchmark: LLMs are weak at "negative rejection") and Amiraz et al. (2025).
- **Power of Noise and its reproduction.** In Cuconasu et al. (2024), related-but-non-answering passages hurt accuracy by up to 67%. Mazuryk et al. (2026) show that prompt and decoding choices can create or erase such effects, so the findings must be checked for prompt sensitivity.
- **Sufficiency vs relevance.** Joren et al. (2025): models answer instead of abstaining when context is relevant but insufficient.
- **Retrieval components.** BM25 (Robertson & Zaragoza, 2009), DPR (Karpukhin et al., 2020), RRF (Cormack et al., 2009), BERT cross-encoders (Nogueira & Cho, 2019), BEIR (Thakur et al., 2021). Lost-in-the-middle (Liu et al., 2024) motivates fixing passage order.
- **SciFact** (Wadden et al., 2020). NEI claims list their cited, non-evidential abstracts, which act as expert-identified hard negatives.
- **Gap.** No prior study tests whether a realistic component (the reranker) systematically supplies distractors for *genuinely unanswerable* claims, or whether evidence-aware fine-tuning prevents it.

## 3. Methodology

### 3.1 Research questions and pre-registered predictions

- **RQ1 (effect):** Does reranking hybrid candidates lower NEI recall compared with hybrid retrieval alone?
- **RQ2 (mechanism):** Is any drop explained by more topically similar but non-evidential abstracts in context?
- **RQ3 (cause):** Is it reranker quality or the relevance objective?

Predictions (directions fixed before any test result is seen):

| ID | Prediction | Status | Test |
|---|---|---|---|
| **P1** | NEI recall(5a) < NEI recall(4) | **Confirmatory** | Two-sided paired test |
| **P4** | A stronger reranker does **not** reduce over-commitment: NEI recall(5b) − NEI recall(5a) < **+3 pp** (non-inferiority margin δ = 3 pp) | **Confirmatory** | One-sided non-inferiority |
| **P5** | Fine-tuning with NEI cited abstracts as negatives raises NEI recall: NEI recall(5c) > NEI recall(5a) | **Confirmatory** | Two-sided paired test |
| P2 | Across configurations, over-commit rate rises with mean claim–context similarity | Exploratory | Correlation / logistic regression |
| P3 | NEI claims with a cited non-evidential abstract in the top-5 are over-committed more often | Exploratory | Fisher's exact test |
| P6 | Most over-commits go to SUPPORTS rather than CONTRADICTS | Exploratory | Descriptive + binomial test |

### 3.2 Dataset and task

- **Source:** the original AllenAI SciFact release (`corpus.jsonl`, `claims_train.jsonl`, `claims_dev.jsonl`), **not** the BEIR version, which drops verdicts and NEI claims. Test labels are hidden, so only train and dev (~1,100 claims) are used.
- **Claim-level label derivation:**
  - empty `evidence` → **NEI**
  - all evidence labels `SUPPORT` → **SUPPORTS**; all `CONTRADICT` → **CONTRADICTS**
  - mixed labels → **dropped** (count reported)
- **Task:** retrieve 5 abstracts from the full corpus (~5,183 abstracts). The LLM outputs exactly one label from {SUPPORTS, CONTRADICTS, NOT ENOUGH INFO}. One abstract = one chunk (title + abstract text).

### 3.3 Splits

1. **Grouping:** build a graph linking any two claims that share a `cited_doc_id`. Each connected component is a group and never crosses a split boundary.
2. **Tuning set:** ~150 claims (whole groups, label-stratified). Used only for prompt wording, RRF settings, the pre-flight gate (3.6) and MDE estimation (3.8). **Never evaluated.**
3. **Evaluation set:** the remaining ~950 claims, split into **3 grouped, label-stratified folds** (e.g. `StratifiedGroupKFold`, fixed seed).
   - Rung 5c is **cross-fitted**: train on 2 folds, predict the 3rd, rotate. Hyperparameters are chosen on an inner grouped validation slice (~15%) of the training folds.
   - All other rungs involve no training and run once on all evaluation claims, so every comparison is **paired**.
4. **Report exact class counts per split before any test run.** If the simulated MDE (3.8) exceeds 8 pp, shrink the tuning set to ~100 claims and recompute. This rule is fixed now.

### 3.4 Pipeline ladder

Each compared pair differs by exactly one component.

| Rung | System | Role |
|---|---|---|
| 1 | Closed-book (no retrieval) | Generator's default NEI rate; partial contamination check |
| 2 | BM25 top-5 | Lexical baseline |
| 3 | Dense top-5 (`BAAI/bge-small-en-v1.5`) | Semantic retrieval |
| 4 | Hybrid top-5 (BM25 + dense, RRF) | Strongest retrieval without reranking |
| 5a | Hybrid top-50 → `cross-encoder/ms-marco-MiniLM-L-6-v2` → top-5 | Off-the-shelf small reranker (**RQ1**) |
| 5b | Hybrid top-50 → `BAAI/bge-reranker-base` → top-5 | Stronger off-the-shelf reranker (**RQ3, P4**) |
| 5c | Hybrid top-50 → MiniLM-L-6 fine-tuned on SciFact → top-5 | Evidence-trained reranker (**RQ3, P5**) |
| 5c-noNEI | As 5c but without NEI cited-abstract negatives | Ablation: isolates sufficiency-aware negatives |
| O | Gold evidence abstracts only (SUPPORTS/CONTRADICTS claims) | Ceiling: can the generator use evidence at all? |

Headline comparisons: **4 vs 5a** (RQ1), **5a vs 5b** and **5a vs 5c** (RQ3).

**Retrieval details:**
- BM25: `rank_bm25` or Pyserini, default k1/b, standard lowercase + stopword tokenisation.
- Dense: bge-small-en-v1.5 with its recommended query instruction prefix, cosine similarity, exact search (corpus is small).
- RRF: score = Σ 1/(k + rank). Choose k ∈ {10, 60} on the tuning set by evidence Recall@5, then freeze.

**Held fixed across all rungs:**
- Generator: `Qwen/Qwen2.5-3B-Instruct`, greedy decoding, `max_new_tokens` ≈ 10, chat template applied.
- One prompt template (3.5), frozen after the pre-flight gate.
- Exactly 5 abstracts per claim, each truncated to the same token budget (default 300 generator tokens), ordered by rank (rank 1 first).
- Same hardware for all latency measurements.

### 3.5 Prompt (initial template, tuned on the tuning set only)

```
System: You are verifying scientific claims using only the abstracts provided.

User:
Claim: {claim}

Abstracts:
[1] {title_1}. {abstract_1}
...
[5] {title_5}. {abstract_5}

Is this claim supported, contradicted, or not addressed by these abstracts?
Answer NOT ENOUGH INFO if no abstract directly addresses the claim
(e.g. it studies a different population, intervention, or outcome).
Respond with exactly one of: SUPPORTS, CONTRADICTS, NOT ENOUGH INFO
```

- **Parsing:** case-insensitive match of the first valid label in the output. Unparseable outputs are counted as **invalid**, scored as wrong, and the invalid rate is reported per rung.
- **Second-prompt control:** a stronger abstention wording (explicitly listing near-miss cases and stating that NEI is common) is run on rungs 4 and 5a.

### 3.6 Pre-flight gate (fix for floor/ceiling risk)

Run on the **tuning set only**, before any evaluation-set run:

1. Run rungs 1 and 4 with the initial prompt and compute NEI recall.
2. **Gate:** rung-4 NEI recall must be in **[25%, 75%]**, and SUPPORTS + CONTRADICTS recall must not be below 30%.
3. If the gate fails, revise the prompt wording (tuning set only) and repeat, up to 5 iterations. Log every prompt version and its scores.
4. If still failing after 5 iterations, record this, then use the best prompt and note the floor/ceiling risk as a limitation (or, as a group decision, switch generator to another ~3B instruct model and restart the gate).
5. Freeze the prompt. No further prompt changes.

### 3.7 Fine-tuning the reranker (rung 5c)

Same base model as 5a (`cross-encoder/ms-marco-MiniLM-L-6-v2`), so the only difference between 5a and 5c is training data. Pairs come from **training folds only**:

| Pair | Label | Teaches |
|---|---|---|
| (claim, gold evidence abstract) | 1 | Evidence ranks high |
| (claim, non-gold abstract from hybrid top-10) | 0 | Ordinary hard negatives |
| (NEI claim, its cited non-evidential abstract) | 0 | On-topic but non-evidential ranks low |

- About 5,000–7,000 pairs per fold. BCE loss, lr ≈ 2e-5, batch 16, 10% warmup, 1–2 epochs, early stopping on the inner validation slice (metric: validation BCE, with NEI-cited-abstract mean score as a secondary check).
- 3 cross-fitting runs × 3 seeds. Report the spread across folds and seeds.
- **5c-noNEI ablation:** identical, minus the third row.

### 3.8 Evaluation and statistics

**Primary metrics (true-NEI claims):**
- **NEI recall** = NEI claims predicted NEI ÷ all NEI claims
- **Over-commit rate** = NEI claims predicted SUPPORTS or CONTRADICTS ÷ all NEI claims, split by direction

**Trade-off metrics:** SUPPORTS and CONTRADICTS recall, per-class F1, macro-F1, a confusion matrix per headline pair, and evidence Recall@5 and MRR over SUPPORTS/CONTRADICTS claims (Recall@5 = fraction of claims with ≥1 gold abstract in the 5 passed to the generator).

**Statistics:**
- Paired bootstrap over evaluation claims (10,000 resamples), with 95% CIs for every difference.
- McNemar's exact test on per-claim NEI correctness for each headline pair.
- **Confirmatory tests (α = 0.05, Holm–Bonferroni across all three):**
  - P1 (two-sided): H₀ NEI recall(5a) = NEI recall(4). Supported if the difference is significant **and** in the predicted direction (5a lower). A significant difference in the opposite direction is reported as a finding against P1.
  - P5 (two-sided): H₀ NEI recall(5c) = NEI recall(5a). Supported if significant **and** 5c is higher.
  - P4 (one-sided non-inferiority): H₀ NEI recall(5b) − NEI recall(5a) ≥ +3 pp. Supported if the upper bound of the one-sided 95% CI is below +3 pp.
  - Two-sided tests are used for P1 and P5 so that an effect opposite to the prediction is detected and reported, not hidden. P4 is one-sided by definition.
- All other tests are reported as **exploratory**, with uncorrected p-values clearly labelled.
- Differences whose CI includes zero are reported as "not distinguishable at this sample size".

**MDE estimation (before test runs):**
- Using tuning-set estimates of rung-4 NEI recall and the per-claim discordance rate between rungs 4 and 5a, simulate paired NEI outcomes at the evaluation-set NEI count and find the smallest difference detected with 80% power (two-sided α = 0.05, Holm-adjusted).
- Report the MDE in the write-up. Apply the rule in 3.3 if it exceeds 8 pp.

### 3.9 Mechanism measures (RQ2, on true-NEI claims, every rung and depth)

- **Claim–context similarity (fixed, independent meter):** mean cosine similarity between the claim and each of the 5 passed abstracts using **`intfloat/e5-base-v2`** ("query:" / "passage:" prefixes). This model is **not used in any rung**, so no rung is optimised for this score.
- **Robustness meter:** repeat with `BAAI/bge-reranker-large`. Note it shares a family with 5b, so it is used only as a secondary check.
- **Hard-negative rate:** share of NEI claims with ≥1 of their own cited non-evidential abstracts in the top-5.
- **Dose–response:** over-commit rate vs mean similarity across rungs 2–5c and reranker depths N ∈ {10, 20, 50, 100}. Within rung 5a, logistic regression of per-claim over-commit on similarity.
- **Hard-negative link:** over-commit rate with vs without a hard negative in the top-5 (Fisher's exact test).

### 3.10 Ablations, controls and error analysis

**Ablations:** (1) reranker depth N ∈ {10, 20, 50, 100} for rung 5a (dose–response plus accuracy–latency curve); (2) 5c vs 5c-noNEI.

**Threats to validity:**

| Threat | Control |
|---|---|
| Prompt wording drives NEI rate | Prompt frozen after the pre-flight gate; second-prompt control on rungs 4 and 5a |
| Generator stuck at floor/ceiling | Pre-flight gate (3.6) |
| Generator's default bias | Closed-book NEI rate reported |
| Effect is "better retrieval" in general | NEI trend across rungs 2–5a, not only 4 vs 5a |
| Effect is one reranker's training | Rungs 5b and 5c |
| Circular similarity measure | Independent meter (e5-base-v2) plus robustness meter |
| Leakage into fine-tuned reranker | Grouped cross-fitting; tuning set never evaluated |
| Context length/order differs | Same 5 abstracts, token budget and rank order in every rung |
| Few NEI claims | Exact counts, CI widths and pre-computed MDE reported |
| Multiple comparisons | 3 confirmatory tests with Holm–Bonferroni; rest exploratory |
| NEI label noise (labels judged only on cited abstracts) | Error-analysis category below; stated as a limitation |
| Pre-training contamination | Closed-book rung; stated as a limitation |

**Error analysis:**
- Hand-read ~20 over-committed NEI claims from rung 5a (more if time allows). Categories: *same intervention, different population*; *same population, different intervention*; *related mechanism only*; **possible real evidence elsewhere in corpus** (the abstract may genuinely support or contradict the claim, meaning a likely label error). Report counts per category with worked examples.
- If the "possible real evidence" share exceeds ~20%, report NEI recall with and without those claims as a sensitivity check.
- Every wrong SUPPORTS/CONTRADICTS verdict is labelled a **retrieval failure** (no gold abstract in the top-5) or a **generation failure** (gold present, verdict wrong).

**Cost report (per rung):** p50 and p95 latency per query split by stage (retrieve / rerank / generate), index build time and size, parameter counts, peak GPU memory, fine-tuning time per fold for 5c, and hardware stated.

**Stretch goals:** (1) a random-padding rung (hybrid top-5 + 5 random abstracts); (2) a score-threshold repair where a low top reranker score triggers NEI, with the threshold tuned on the tuning set only.

### 3.11 Possible outcomes

| Result | Interpretation |
|---|---|
| P1 supported and mechanism measures line up | Reranking trades abstention for evidence recall |
| P4 supported (5b within +3 pp of 5a or worse) | The relevance objective, not reranker quality, drives the effect |
| P5 supported without hurting other classes | Evidence-aware fine-tuning is an effective repair |
| NEI recall falls steadily across rungs 2–5a | Any retrieval that raises topical similarity hurts abstention |
| CI includes zero | Not supported at this sample size; MDE reported |

Every outcome is reportable.

---

## 4. Implementation notes for the experimental setup

**Suggested repo layout:**
```
configs/            # one YAML per rung + global.yaml (seeds, token budget, paths)
data/               # raw SciFact + processed claims with derived labels
splits/             # tuning.json, folds.json (claim ids), split_report.md (counts)
src/
  data.py           # load SciFact, derive labels, drop mixed, build groups
  splits.py         # grouped stratified tuning set + 3 folds + inner val
  retrieve.py       # BM25, dense, RRF hybrid; cache top-100 per claim
  rerank.py         # off-the-shelf + fine-tuned cross-encoder reranking
  finetune.py       # pair construction + cross-fitted training (+ noNEI ablation)
  generate.py       # prompt building, Qwen inference, label parsing
  metrics.py        # NEI recall, over-commit, F1, Recall@5, MRR
  mechanism.py      # e5 similarity meter, hard-negative rate, dose–response
  stats.py          # paired bootstrap, McNemar, non-inferiority, Holm, MDE sim
  cost.py           # latency/memory timing wrappers
scripts/
  00_prepare_data.py
  01_make_splits.py
  02_preflight_gate.py      # tuning set only; freezes prompt
  03_estimate_mde.py        # tuning set only
  04_run_rungs.py           # all rungs on eval set; caches per-claim predictions
  05_finetune_crossfit.py
  06_analyse.py             # tables, CIs, confirmatory tests, plots
outputs/            # per-rung per-claim predictions (jsonl), metrics, figures
```

**Run order:** prepare data → splits (write counts) → pre-flight gate → MDE estimate → fine-tune 5c folds → run all rungs on eval → analysis. **No evaluation-set predictions may be viewed before the prompt is frozen and the MDE is recorded.**

**Per-claim output record (jsonl):** `claim_id, gold_label, rung, seed, fold, retrieved_doc_ids[5], retriever_scores[5], raw_output, parsed_label, is_invalid, similarity_e5, similarity_bge_large, has_hard_negative, latency_retrieve_ms, latency_rerank_ms, latency_generate_ms`.

**Reproducibility:** fixed seeds everywhere, pinned library versions (`requirements.txt`), cached retrieval results, model IDs and revisions logged.

---

## References

Amiraz, C., Cuconasu, F., Filice, S., & Karnin, Z. (2025). The distracting effect: Understanding irrelevant passages in RAG. In *Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics* (pp. 18228–18258). https://doi.org/10.18653/v1/2025.acl-long.892

Berg-Kirkpatrick, T., Burkett, D., & Klein, D. (2012). An empirical investigation of statistical significance in NLP. In *Proceedings of the 2012 Joint Conference on Empirical Methods in Natural Language Processing and Computational Natural Language Learning* (pp. 995–1005).

Chen, J., Lin, H., Han, X., & Sun, L. (2024). Benchmarking large language models in retrieval-augmented generation. In *Proceedings of the AAAI Conference on Artificial Intelligence, 38*(16). https://doi.org/10.1609/aaai.v38i16.29728

Cormack, G. V., Clarke, C. L. A., & Buettcher, S. (2009). Reciprocal rank fusion outperforms Condorcet and individual rank learning methods. In *Proceedings of the 32nd International ACM SIGIR Conference on Research and Development in Information Retrieval* (pp. 758–759).

Cuconasu, F., Trappolini, G., Siciliano, F., Filice, S., Campagnano, C., Maarek, Y., Tonellotto, N., & Silvestri, F. (2024). The power of noise: Redefining retrieval for RAG systems. In *Proceedings of the 47th International ACM SIGIR Conference on Research and Development in Information Retrieval* (pp. 719–729). https://doi.org/10.1145/3626772.3657834

Joren, H., Zhang, J., Ferng, C.-S., Juan, D.-C., Taly, A., & Rashtchian, C. (2025). Sufficient context: A new lens on retrieval augmented generation systems. In *International Conference on Learning Representations*.

Karpukhin, V., Oguz, B., Min, S., Lewis, P., Wu, L., Edunov, S., Chen, D., & Yih, W. (2020). Dense passage retrieval for open-domain question answering. In *Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing* (pp. 6769–6781). https://doi.org/10.18653/v1/2020.emnlp-main.550

Lewis, P., Perez, E., Piktus, A., Petroni, F., Karpukhin, V., Goyal, N., Küttler, H., Lewis, M., Yih, W., Rocktäschel, T., Riedel, S., & Kiela, D. (2020). Retrieval-augmented generation for knowledge-intensive NLP tasks. *Advances in Neural Information Processing Systems, 33*, 9459–9474.

Liu, N. F., Lin, K., Hewitt, J., Paranjape, A., Bevilacqua, M., Petroni, F., & Liang, P. (2024). Lost in the middle: How language models use long contexts. *Transactions of the Association for Computational Linguistics, 12*, 157–173. https://doi.org/10.1162/tacl_a_00638

Mazuryk, M., Dolmans, F., Gehringer, L., Klaric, I., Ju, J.-H., & Aliannejadi, M. (2026). The powerless noise: How experimental settings shape the reported power of noise. In *Proceedings of the 49th International ACM SIGIR Conference on Research and Development in Information Retrieval* (pp. 2973–2982). https://doi.org/10.1145/3805712.3808556

Nogueira, R., & Cho, K. (2019). Passage re-ranking with BERT. *arXiv preprint arXiv:1901.04085*.

Robertson, S., & Zaragoza, H. (2009). The probabilistic relevance framework: BM25 and beyond. *Foundations and Trends in Information Retrieval, 3*(4), 333–389.

Shi, F., Chen, X., Misra, K., Scales, N., Dohan, D., Chi, E., Schärli, N., & Zhou, D. (2023). Large language models can be easily distracted by irrelevant context. In *Proceedings of the 40th International Conference on Machine Learning*.

Thakur, N., Reimers, N., Rücklé, A., Srivastava, A., & Gurevych, I. (2021). BEIR: A heterogeneous benchmark for zero-shot evaluation of information retrieval models. In *Advances in Neural Information Processing Systems Datasets and Benchmarks Track*.

Wadden, D., Lin, S., Lo, K., Wang, L. L., van Zuylen, M., Cohan, A., & Hajishirzi, H. (2020). Fact or fiction: Verifying scientific claims. In *Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing* (pp. 7534–7550).
