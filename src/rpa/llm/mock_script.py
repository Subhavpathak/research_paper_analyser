"""Canned replies for :class:`~rpa.llm.providers.MockLLM`.

These are written against :data:`rpa.samples.SAMPLE_PAPER_TEXT`, so
``rpa selftest`` and ``rpa analyze --provider mock`` exercise the *real*
control flow — including the deterministic validators, which genuinely check
these responses against the sample paper — with no API key and no cost.

Keys are agent tags. A tag maps to a *list* of replies: the first call gets the
first entry, the second call the second, and the last entry repeats. Tests
override individual tags to script failure and retry scenarios.
"""

from __future__ import annotations

import json

_SUMMARY = (
    "Transformer encoders scale quadratically with sequence length, so full-document "
    "inference on contracts and scientific papers is slow and expensive, and the usual "
    "fixes require retraining an encoder that a team may not own. This paper asks "
    "whether a frozen model can decide at inference time which tokens it may discard. "
    "The authors introduce Adaptive Token Pruning, which scores each token by the "
    "attention mass it receives in the first two encoder layers, then removes the "
    "lowest-scoring tokens before the remaining layers run, choosing the pruning ratio "
    "per document rather than globally. Across four long-document benchmarks and three "
    "encoder sizes, the method removes about 46 percent of tokens while retaining 98.1 "
    "percent of full-model F1, cuts median latency from 412 to 217 milliseconds, and "
    "lowers peak memory by 38 percent; random pruning at the same ratio retains only "
    "71.4 percent. The main caveat is coverage-oriented work: summarisation on "
    "GovReport degrades, and documents whose evidence sits in the final tenth of the "
    "text account for most pruning errors."
)


def _review(score: float, feedback: str = "The draft is accurate and complete.") -> str:
    """A passing review at ``score`` on every rubric axis."""
    verdict = "approve" if score >= 7 else "revise"
    return json.dumps(
        {
            "stage": "mock",
            "attempt": 1,
            "score": score,
            "rubric": {
                "accuracy": score,
                "completeness": score,
                "clarity": score,
                "grounding": score,
            },
            "verdict": verdict,
            "issues": [] if verdict == "approve" else ["Draft does not meet the stage brief."],
            "unsupported_claims": [],
            "feedback": feedback,
            "reviewer": "llm",
        }
    )


_METADATA = json.dumps(
    {
        "title": "Adaptive Token Pruning for Efficient Long-Document Transformers",
        "authors": ["Maya Herrera", "Tobias Lindqvist", "Priya Raghunathan"],
        "year": "2026",
        "venue": "arXiv",
        "doi": None,
        "arxiv_id": "2603.11482",
        "keywords": ["token pruning", "long documents", "efficient transformers"],
    }
)

_ANALYSIS = json.dumps(
    {
        "problem_statement": (
            "Self-attention scales quadratically with sequence length, which makes "
            "full-document inference expensive for tasks such as contract review and "
            "scientific summarisation."
        ),
        "hypothesis": (
            "Attention mass in the earliest encoder layers is a sufficient statistic for "
            "token importance, so pruning on that signal preserves task accuracy at much "
            "lower compute."
        ),
        "methodology": (
            "Adaptive Token Pruning scores each token by the column attention mass it "
            "receives in layers one and two, normalises the scores across the sequence, "
            "and drops the lowest-scoring tokens before layer three executes. Positions of "
            "surviving tokens are preserved, special tokens and paragraph-initial "
            "sentences are exempt, and the pruning ratio is set per document from the "
            "score distribution with a 20 to 70 percent retention band. No gradient "
            "updates are required and the encoder stays frozen."
        ),
        "datasets": ["QASPER", "ContractNLI", "GovReport", "Internal corpus of 4,200 maintenance reports"],
        "experiments": [
            {
                "name": "Accuracy retention versus baselines",
                "setup": "Four benchmarks, three frozen encoders, compared against unpruned, random and fixed-ratio pruning.",
                "result": "98.1 percent of full-model F1 retained at 46 percent tokens removed, versus 71.4 percent for random pruning and 92.7 percent for fixed-ratio pruning.",
            },
            {
                "name": "Latency and memory",
                "setup": "Single NVIDIA A10, batch size one, median of 500 runs.",
                "result": "Median latency falls from 412 ms to 217 ms and peak memory falls by 38 percent.",
            },
            {
                "name": "Exemption ablation",
                "setup": "Retention scores compared with human relevance judgements on 300 QASPER documents.",
                "result": "Removing the special-token exemption costs 4.3 F1; correlation with human judgements is rho 0.61.",
            },
        ],
        "key_findings": [
            "Adaptive Token Pruning removes 46 percent of tokens while retaining 98.1 percent of full-model F1.",
            "Median latency drops by 1.9x and peak memory by 38 percent on a single A10 GPU.",
            "Per-document adaptivity is worth 5.4 points of retained performance over a fixed 50 percent ratio.",
            "Summarisation degrades more than extraction, retaining only 94.2 percent of ROUGE-L on GovReport.",
        ],
        "limitations": [
            "All experiments use English documents.",
            "Only encoder-only models are evaluated; decoder attention is untested.",
            "Documents with evidence in the final ten percent of the text account for 63 percent of pruning errors.",
        ],
        "evidence": [
            "removes 46 percent of tokens on average",
            "retaining 98.1 percent of the full-model F1",
            "Median latency falls from 412 ms to 217 ms",
            "rho = 0.61",
        ],
    }
)

_SUMMARY_JSON = json.dumps(
    {
        "executive_summary": _SUMMARY,
        "one_line_takeaway": (
            "Scoring tokens by early-layer attention lets a frozen encoder drop nearly half "
            "its input with almost no accuracy loss."
        ),
    }
)

_REFERENCE_LINES = [
    (
        "Vaswani, A., Shazeer, N., Parmar, N., et al. Attention is all you need. Advances in Neural Information Processing Systems, 2017.",
        "Vaswani et al.", "Attention is all you need", "2017", "NeurIPS", True,
        "The transformer architecture whose attention matrices the pruning score is computed from.",
    ),
    (
        "Devlin, J., Chang, M., Lee, K., Toutanova, K. BERT: Pre-training of deep bidirectional transformers for language understanding. NAACL, 2019.",
        "Devlin et al.", "BERT: Pre-training of deep bidirectional transformers", "2019", "NAACL", False,
        "Origin of the encoder family the method is applied to.",
    ),
    (
        "Beltagy, I., Peters, M., Cohan, A. Longformer: The long-document transformer. arXiv preprint, 2020.",
        "Beltagy et al.", "Longformer: The long-document transformer", "2020", "arXiv", True,
        "Sparse-attention baseline the paper positions itself against.",
    ),
    (
        "Zaheer, M., Guruganesh, G., Dubey, A., et al. Big Bird: Transformers for longer sequences. NeurIPS, 2020.",
        "Zaheer et al.", "Big Bird: Transformers for longer sequences", "2020", "NeurIPS", True,
        "Second sparse-attention baseline requiring pretraining.",
    ),
    (
        "Hou, L., Pang, R., Zhou, T., et al. Token dropping for efficient BERT pretraining. ACL, 2022.",
        "Hou et al.", "Token dropping for efficient BERT pretraining", "2022", "ACL", True,
        "Closest prior work; prunes during training rather than at inference.",
    ),
    (
        "Dasigi, P., Lo, K., Beltagy, I., et al. A dataset of information-seeking questions and answers anchored in research papers. NAACL, 2021.",
        "Dasigi et al.", "QASPER dataset", "2021", "NAACL", True,
        "Provides the QASPER evaluation benchmark.",
    ),
    (
        "Bolya, D., Fu, C., Dai, X., et al. Token merging: Your ViT but faster. ICLR, 2023.",
        "Bolya et al.", "Token merging: Your ViT but faster", "2023", "ICLR", False,
        "Vision analogue of token reduction, cited as motivation.",
    ),
    (
        "Koreeda, Y., Manning, C. ContractNLI: A dataset for document-level natural language inference for contracts. Findings of EMNLP, 2021.",
        "Koreeda and Manning", "ContractNLI", "2021", "Findings of EMNLP", True,
        "Provides the ContractNLI evaluation benchmark.",
    ),
    (
        "Lewis, P., Perez, E., Piktus, A., et al. Retrieval-augmented generation for knowledge-intensive NLP tasks. NeurIPS, 2020.",
        "Lewis et al.", "Retrieval-augmented generation", "2020", "NeurIPS", False,
        "Chunking alternative discussed in related work.",
    ),
    (
        "Huang, L., Cao, S., Parulian, N., et al. Efficient attentions for long document summarization. NAACL, 2021.",
        "Huang et al.", "Efficient attentions for long document summarization", "2021", "NAACL", False,
        "Related efficiency work on summarisation.",
    ),
    (
        "He, P., Liu, X., Gao, J., Chen, W. DeBERTa: Decoding-enhanced BERT with disentangled attention. ICLR, 2021.",
        "He et al.", "DeBERTa", "2021", "ICLR", True,
        "One of the three frozen encoders evaluated.",
    ),
    (
        "Tay, Y., Dehghani, M., Bahri, D., Metzler, D. Efficient transformers: A survey. ACM Computing Surveys, 2022.",
        "Tay et al.", "Efficient transformers: A survey", "2022", "ACM Computing Surveys", False,
        "Survey framing the efficiency literature.",
    ),
]

_CITATIONS = json.dumps(
    {
        "citations": [
            {
                "raw": raw,
                "authors": authors,
                "title": title,
                "year": year,
                "venue": venue,
                "is_key": is_key,
                "relevance": relevance,
            }
            for raw, authors, title, year, venue, is_key, relevance in _REFERENCE_LINES
        ],
        "key_papers": [
            "Attention is all you need",
            "Longformer: The long-document transformer",
            "Token dropping for efficient BERT pretraining",
        ],
        "notes": None,
    }
)

_INSIGHTS = json.dumps(
    {
        "takeaways": [
            "Attention mass from the first two layers is enough to rank token importance, so pruning can be added to an existing service without retraining.",
            "Set the pruning ratio per document from the score distribution; a fixed 50 percent ratio costs 5.4 points of retained performance.",
            "Keep special tokens exempt from pruning: removing that exemption costs 4.3 F1, far more than the paragraph-initial rule.",
            "Expect extraction and question answering to survive pruning better than summarisation, which needs broad coverage.",
        ],
        "implications": [
            "Inference-time efficiency work can target frozen third-party encoders, which changes the build-versus-reuse calculation for platform teams.",
            "Evaluation of pruning methods should report where in the document the evidence sits, since position drives most of the errors.",
        ],
        "applications": [
            "Contract review pipelines that encode long agreements under a latency budget.",
            "Literature triage over scientific PDFs where cost per document matters.",
            "On-device or single-GPU serving where peak memory is the binding constraint.",
        ],
        "open_questions": [
            "Does the retention score transfer to morphologically rich, non-English languages?",
            "Can the position bias toward late-document evidence be corrected without retraining?",
            "Does the same early-layer signal work for decoder-only architectures?",
        ],
        "audience": "Engineers serving long-document encoders under latency or cost constraints.",
    }
)

#: tag -> ordered list of replies.
DEFAULT_SCRIPT: dict[str, list[str]] = {
    "metadata": [_METADATA],
    "analyzer": [_ANALYSIS],
    "summarizer": [_SUMMARY_JSON],
    "citations": [_CITATIONS],
    "insights": [_INSIGHTS],
    "condense": ['{"summary": "Condensed excerpt retaining claims, numbers and names."}'],
    "review:analysis": [_review(8.5)],
    "review:summary": [_review(8.0)],
    "review:citations": [_review(8.5)],
    "review:insights": [_review(8.0)],
}

__all__ = ["DEFAULT_SCRIPT"]
