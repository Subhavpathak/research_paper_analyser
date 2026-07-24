# Research Brief — Adaptive Token Pruning for Efficient Long-Document Transformers

*Generated 2026-07-24T06:25:29+00:00 · source: `samples/sample_paper.txt`*

## 1. Paper metadata

| Field | Value |
| --- | --- |
| Title | Adaptive Token Pruning for Efficient Long-Document Transformers |
| Authors | Maya Herrera, Tobias Lindqvist, Priya Raghunathan |
| Year | 2026 |
| Venue | arXiv |
| DOI | — |
| arXiv ID | 2603.11482 |
| Keywords | token pruning, long documents, efficient transformers |
| Pages | — |

## 2. Executive summary

Transformer encoders scale quadratically with sequence length, so full-document inference on contracts and scientific papers is slow and expensive, and the usual fixes require retraining an encoder that a team may not own. This paper asks whether a frozen model can decide at inference time which tokens it may discard. The authors introduce Adaptive Token Pruning, which scores each token by the attention mass it receives in the first two encoder layers, then removes the lowest-scoring tokens before the remaining layers run, choosing the pruning ratio per document rather than globally. Across four long-document benchmarks and three encoder sizes, the method removes about 46 percent of tokens while retaining 98.1 percent of full-model F1, cuts median latency from 412 to 217 milliseconds, and lowers peak memory by 38 percent; random pruning at the same ratio retains only 71.4 percent. The main caveat is coverage-oriented work: summarisation on GovReport degrades, and documents whose evidence sits in the final tenth of the text account for most pruning errors.

**In one line:** Scoring tokens by early-layer attention lets a frozen encoder drop nearly half its input with almost no accuracy loss.

*Word count: 166*

## 3. Research analysis

### Problem statement

Self-attention scales quadratically with sequence length, which makes full-document inference expensive for tasks such as contract review and scientific summarisation.

### Hypothesis / central claim

Attention mass in the earliest encoder layers is a sufficient statistic for token importance, so pruning on that signal preserves task accuracy at much lower compute.

### Methodology

Adaptive Token Pruning scores each token by the column attention mass it receives in layers one and two, normalises the scores across the sequence, and drops the lowest-scoring tokens before layer three executes. Positions of surviving tokens are preserved, special tokens and paragraph-initial sentences are exempt, and the pruning ratio is set per document from the score distribution with a 20 to 70 percent retention band. No gradient updates are required and the encoder stays frozen.

### Datasets

- QASPER
- ContractNLI
- GovReport
- Internal corpus of 4,200 maintenance reports

### Key experiments

| Experiment | Setup | Result |
| --- | --- | --- |
| Accuracy retention versus baselines | Four benchmarks, three frozen encoders, compared against unpruned, random and fixed-ratio pruning. | 98.1 percent of full-model F1 retained at 46 percent tokens removed, versus 71.4 percent for random pruning and 92.7 percent for fixed-ratio pruning. |
| Latency and memory | Single NVIDIA A10, batch size one, median of 500 runs. | Median latency falls from 412 ms to 217 ms and peak memory falls by 38 percent. |
| Exemption ablation | Retention scores compared with human relevance judgements on 300 QASPER documents. | Removing the special-token exemption costs 4.3 F1; correlation with human judgements is rho 0.61. |

### Main findings

- Adaptive Token Pruning removes 46 percent of tokens while retaining 98.1 percent of full-model F1.
- Median latency drops by 1.9x and peak memory by 38 percent on a single A10 GPU.
- Per-document adaptivity is worth 5.4 points of retained performance over a fixed 50 percent ratio.
- Summarisation degrades more than extraction, retaining only 94.2 percent of ROUGE-L on GovReport.

### Limitations acknowledged by the authors

- All experiments use English documents.
- Only encoder-only models are evaluated; decoder attention is untested.
- Documents with evidence in the final ten percent of the text account for 63 percent of pruning errors.

## 4. Citations and references

**12 references extracted.**

**Key related work**

- Attention is all you need
- Longformer: The long-document transformer
- Token dropping for efficient BERT pretraining

| # | Reference | Year | Key |
| --- | --- | --- | --- |
| 1 | Vaswani et al.. Attention is all you need *NeurIPS* | 2017 | ★ |
| 2 | Devlin et al.. BERT: Pre-training of deep bidirectional transformers *NAACL* | 2019 |  |
| 3 | Beltagy et al.. Longformer: The long-document transformer *arXiv* | 2020 | ★ |
| 4 | Zaheer et al.. Big Bird: Transformers for longer sequences *NeurIPS* | 2020 | ★ |
| 5 | Hou et al.. Token dropping for efficient BERT pretraining *ACL* | 2022 | ★ |
| 6 | Dasigi et al.. QASPER dataset *NAACL* | 2021 | ★ |
| 7 | Bolya et al.. Token merging: Your ViT but faster *ICLR* | 2023 |  |
| 8 | Koreeda and Manning. ContractNLI *Findings of EMNLP* | 2021 | ★ |
| 9 | Lewis et al.. Retrieval-augmented generation *NeurIPS* | 2020 |  |
| 10 | Huang et al.. Efficient attentions for long document summarization *NAACL* | 2021 |  |
| 11 | He et al.. DeBERTa *ICLR* | 2021 | ★ |
| 12 | Tay et al.. Efficient transformers: A survey *ACM Computing Surveys* | 2022 |  |

## 5. Key insights

### Practical takeaways

- Attention mass from the first two layers is enough to rank token importance, so pruning can be added to an existing service without retraining.
- Set the pruning ratio per document from the score distribution; a fixed 50 percent ratio costs 5.4 points of retained performance.
- Keep special tokens exempt from pruning: removing that exemption costs 4.3 F1, far more than the paragraph-initial rule.
- Expect extraction and question answering to survive pruning better than summarisation, which needs broad coverage.

### Implications

- Inference-time efficiency work can target frozen third-party encoders, which changes the build-versus-reuse calculation for platform teams.
- Evaluation of pruning methods should report where in the document the evidence sits, since position drives most of the errors.

### Potential applications

- Contract review pipelines that encode long agreements under a latency budget.
- Literature triage over scientific PDFs where cost per document matters.
- On-device or single-GPU serving where peak memory is the binding constraint.

### Open questions

- Does the retention score transfer to morphologically rich, non-English languages?
- Can the position bias toward late-document evidence be corrected without retraining?
- Does the same early-layer signal work for decoder-only architectures?

**Who should read the full paper:** Engineers serving long-document encoders under latency or cost constraints.

---

## Appendix — quality control

| Stage | Attempts | Final score | Best score | Status |
| --- | --- | --- | --- | --- |
| Paper Analyzer | 1 | 8.5 | 8.5 | approved |
| Summary Generator | 1 | 8.0 | 8.0 | approved |
| Citation Extractor | 1 | 8.5 | 8.5 | approved |
| Key Insights | 1 | 8.0 | 8.0 | approved |

### Iteration history

**Paper Analyzer**

- Attempt 1: **8.5/10** (approve) — accuracy 8.5, completeness 8.5, clarity 8.5, grounding 8.5
    - Evidence grounding: 4/4 quoted fragments were found verbatim in the paper.

**Summary Generator**

- Attempt 1: **8.0/10** (approve) — accuracy 8.0, completeness 8.0, clarity 8.0, grounding 8.0
    - Executive summary length: 166 words (required 150-200).

**Citation Extractor**

- Attempt 1: **8.5/10** (approve) — accuracy 8.5, completeness 8.5, clarity 8.5, grounding 8.5
    - Reference grounding: 12/12 extracted entries were located in the paper's reference block.
    - Reference block appears to contain about 12 entries.

**Key Insights**

- Attempt 1: **8.0/10** (approve) — accuracy 8.0, completeness 8.0, clarity 8.0, grounding 8.0

### Run statistics

| Metric | Value |
| --- | --- |
| Run ID | `c463a7ef` |
| Provider / model | mock / `mock-1` |
| Duration | 0.04s |
| LLM calls | 9 |
| Tokens in / out | 11851 / 2651 |
| Estimated cost | $0.0000 |
| Quality threshold | 7.0/10 |
| Max retries per agent | 2 |
