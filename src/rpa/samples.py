"""A synthetic paper used by ``rpa selftest`` and the test-suite.

This text is **not a real publication**. It was written for this repository so
that the whole pipeline — section detection, reference splitting, grounding
checks — can be exercised offline without redistributing anyone's copyrighted
PDF. Numbers, authors and results are invented.
"""

from __future__ import annotations

SAMPLE_PAPER_TEXT = """Adaptive Token Pruning for Efficient Long-Document Transformers

Maya Herrera, Tobias Lindqvist, Priya Raghunathan
Institute for Applied Language Systems, Vellore
{herrera, lindqvist, raghunathan}@ials-example.org

arXiv:2603.11482v2 [cs.CL] 4 March 2026

Abstract

Transformer encoders scale quadratically with sequence length, which makes
full-document inference expensive for tasks such as contract review and
scientific summarisation. We ask whether a model can decide, at inference time
and without retraining, which tokens it may safely discard. We introduce
Adaptive Token Pruning (ATP), a training-free procedure that estimates a
per-token retention score from attention mass accumulated in the first two
encoder layers and prunes the lowest-scoring tokens before the remaining
layers execute. Across four long-document benchmarks, ATP removes 46 percent of
tokens on average while retaining 98.1 percent of the full-model F1, and it
reduces median latency by 1.9x on a single A10 GPU. We further show that the
retention score correlates with human relevance judgements at a Spearman rho of
0.61, and that pruning errors concentrate in documents whose key evidence
appears in the final ten percent of the text. ATP requires no gradient updates
and can be applied to any pretrained encoder.

1 Introduction

Long-document understanding is bottlenecked by the cost of self-attention. A
16k-token contract costs roughly sixty-four times the attention compute of a
2k-token passage, and in production settings this dominates both latency and
serving cost. Existing remedies fall into two families: architectural changes
that sparsify attention, and distillation into smaller models. Both require
retraining, which is unattractive when the encoder is a shared asset owned by a
different team.

We take a different position: much of a long document is irrelevant to any
particular query, and a pretrained encoder already knows which parts those are.
Our hypothesis is that attention mass in the earliest layers is a sufficient
statistic for token importance, and that pruning on this signal preserves task
accuracy at a fraction of the compute. This paper tests that hypothesis.

Our contributions are: (i) Adaptive Token Pruning, a training-free pruning rule
driven by early-layer attention mass; (ii) an evaluation across four benchmarks
and three encoder sizes; and (iii) an error analysis identifying the document
geometry under which pruning fails.

2 Related Work

Sparse attention methods such as Longformer and BigBird reduce the cost of
attention by restricting the attention pattern [3, 4]. These approaches are
effective but require pretraining or at least substantial finetuning. Token
merging has been explored for vision transformers [7], where spatial redundancy
is high; text is less redundant, and merging degrades named entities. Retrieval
based chunking [9] avoids the problem by never encoding the full document, at
the cost of losing cross-chunk context. Our work is closest to layer-wise token
dropping [5], which prunes during training; we prune at inference only.

3 Method

Let H_l denote hidden states at layer l and A_l the attention matrix averaged
over heads. We define the retention score of token i as the column mass
s_i = sum over j of A_1[j, i] + A_2[j, i], normalised across the sequence. Tokens
are ranked by s_i and the lowest k percent are removed before layer three
executes; positions of surviving tokens are preserved so that positional
embeddings remain valid. Special tokens and the first sentence of each paragraph
are exempt from pruning, a rule we ablate in Section 5.

The pruning ratio k is chosen per document rather than globally. We fit a simple
threshold on the score distribution: tokens whose score falls more than one
standard deviation below the document mean are removed, subject to a floor of 20
percent and a ceiling of 70 percent retention. This adaptivity matters: fixed
ratios either under-prune short documents or destroy evidence in dense ones.

4 Experimental Setup

We evaluate on four datasets: QASPER for question answering over papers,
ContractNLI for entailment over legal documents, GovReport for summarisation,
and an internal corpus of 4,200 annotated maintenance reports. Encoders are
RoBERTa-base, RoBERTa-large and DeBERTa-v3-large, all frozen. Baselines are the
unpruned encoder, random pruning at the same ratio, and fixed-ratio pruning at
50 percent. Latency is measured on a single NVIDIA A10 with batch size one,
reporting the median of 500 runs. All results are averaged over three seeds; we
report standard deviations in Appendix B.

5 Results

ATP retains 98.1 percent of full-model F1 while removing 46 percent of tokens on
average. Random pruning at the same ratio retains only 71.4 percent, confirming
that the retention score carries real signal. Fixed-ratio pruning at 50 percent
retains 92.7 percent, so adaptivity is worth 5.4 points. Median latency falls
from 412 ms to 217 ms, a 1.9x speedup, and peak memory falls by 38 percent.

The exemption rule matters less than expected: removing the first-sentence
exemption costs 0.6 F1, while removing the special-token exemption costs 4.3 F1.
Correlation between retention scores and human relevance judgements collected on
300 QASPER documents is rho = 0.61 (p < 0.001).

Performance degrades on GovReport, where ATP retains only 94.2 percent of ROUGE-L.
Inspection shows that summarisation requires broad coverage rather than a small
evidence set, which is precisely the regime pruning cannot serve.

6 Discussion

Our results support the hypothesis that early attention layers already encode
token importance well enough for inference-time pruning. The practical appeal is
that no retraining is required, so ATP can be deployed on a frozen third-party
encoder.

Three limitations qualify these findings. First, all experiments use English
documents; morphologically rich languages tokenise differently and may spread
attention mass more evenly. Second, we evaluate encoder-only models, and the
extension to decoder attention is untested. Third, documents whose critical
evidence sits in the final ten percent of the text account for 63 percent of our
pruning errors, which suggests a position bias in the retention score that we do
not currently correct.

7 Conclusion

We presented Adaptive Token Pruning, a training-free method that removes 46
percent of tokens from long documents while preserving 98.1 percent of task
performance and nearly halving latency. The method is simple, requires no
gradient updates, and works across three encoder sizes. Future work should
address the position bias we identify and extend the analysis to decoder-only
architectures and to non-English corpora.

References

[1] Vaswani, A., Shazeer, N., Parmar, N., et al. Attention is all you need. Advances in Neural Information Processing Systems, 2017.
[2] Devlin, J., Chang, M., Lee, K., Toutanova, K. BERT: Pre-training of deep bidirectional transformers for language understanding. NAACL, 2019.
[3] Beltagy, I., Peters, M., Cohan, A. Longformer: The long-document transformer. arXiv preprint, 2020.
[4] Zaheer, M., Guruganesh, G., Dubey, A., et al. Big Bird: Transformers for longer sequences. NeurIPS, 2020.
[5] Hou, L., Pang, R., Zhou, T., et al. Token dropping for efficient BERT pretraining. ACL, 2022.
[6] Dasigi, P., Lo, K., Beltagy, I., et al. A dataset of information-seeking questions and answers anchored in research papers. NAACL, 2021.
[7] Bolya, D., Fu, C., Dai, X., et al. Token merging: Your ViT but faster. ICLR, 2023.
[8] Koreeda, Y., Manning, C. ContractNLI: A dataset for document-level natural language inference for contracts. Findings of EMNLP, 2021.
[9] Lewis, P., Perez, E., Piktus, A., et al. Retrieval-augmented generation for knowledge-intensive NLP tasks. NeurIPS, 2020.
[10] Huang, L., Cao, S., Parulian, N., et al. Efficient attentions for long document summarization. NAACL, 2021.
[11] He, P., Liu, X., Gao, J., Chen, W. DeBERTa: Decoding-enhanced BERT with disentangled attention. ICLR, 2021.
[12] Tay, Y., Dehghani, M., Bahri, D., Metzler, D. Efficient transformers: A survey. ACM Computing Surveys, 2022.

Note: this document is a synthetic sample written for testing the Research Paper Analyzer. It is not a real publication and its results are invented.
"""

__all__ = ["SAMPLE_PAPER_TEXT"]
