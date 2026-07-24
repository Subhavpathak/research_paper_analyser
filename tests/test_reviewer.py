"""Quality control: the deterministic validators that back the Review Agent.

These are the checks an LLM judge is bad at — counting words, verifying that a
"verbatim" quote is actually verbatim, noticing that only 3 of 12 references
were extracted. They cap the achievable score, which is what forces a retry.
"""

from __future__ import annotations

from rpa.agents.reviewer import validate
from rpa.schemas import (
    AnalysisOutput,
    Citation,
    CitationsOutput,
    Experiment,
    InsightsOutput,
    SummaryOutput,
)


def _analysis(**overrides) -> AnalysisOutput:
    base = dict(
        problem_statement="Attention cost grows quadratically with document length.",
        hypothesis="Early-layer attention mass predicts which tokens can be dropped.",
        methodology=(
            "Score every token by the attention mass it receives in the first two layers, "
            "then prune the lowest scoring tokens before the remaining layers execute."
        ),
        datasets=["QASPER"],
        experiments=[Experiment(name="Ablation", setup="Four benchmarks.", result="98.1 percent F1 retained.")],
        key_findings=["Removes 46 percent of tokens with 98.1 percent F1 retained."],
        limitations=["English only."],
        evidence=["removes 46 percent of tokens on average"],
    )
    base.update(overrides)
    return AnalysisOutput(**base)


# --------------------------------------------------------------------------
# Analysis
# --------------------------------------------------------------------------


def test_grounded_analysis_is_not_capped(sections):
    outcome = validate("analysis", _analysis(), sections)
    assert outcome.score_cap is None
    assert any("1/1" in note for note in outcome.notes)


def test_fabricated_evidence_caps_the_score(sections):
    outcome = validate(
        "analysis",
        _analysis(evidence=["the model achieves 300 percent accuracy on Mars data"]),
        sections,
    )
    assert outcome.score_cap == 4.0
    assert any("fabricated" in note.lower() for note in outcome.notes)


def test_missing_findings_and_experiments_are_flagged(sections):
    outcome = validate("analysis", _analysis(key_findings=[], experiments=[]), sections)
    assert outcome.score_cap is not None and outcome.score_cap <= 5.0


def test_missing_evidence_is_penalised(sections):
    outcome = validate("analysis", _analysis(evidence=[]), sections)
    assert outcome.score_cap == 6.5


# --------------------------------------------------------------------------
# Summary — the 150-200 word rule from the brief
# --------------------------------------------------------------------------


def _summary(words: int) -> SummaryOutput:
    return SummaryOutput(
        executive_summary=" ".join(["word"] * words),
        one_line_takeaway="Pruning tokens keeps accuracy and halves latency.",
    )


def test_summary_inside_the_window_passes(sections):
    outcome = validate("summary", _summary(175), sections)
    assert outcome.score_cap is None


def test_short_summary_is_capped_below_threshold(sections):
    outcome = validate("summary", _summary(80), sections)
    assert outcome.score_cap == 5.0
    assert any("Length requirement violated" in note for note in outcome.notes)


def test_long_summary_is_capped_below_threshold(sections):
    outcome = validate("summary", _summary(260), sections)
    assert outcome.score_cap == 5.0


def test_summary_must_be_one_paragraph(sections):
    draft = SummaryOutput(
        executive_summary="- bullet one\n- bullet two " + " ".join(["word"] * 160),
        one_line_takeaway="Short takeaway.",
    )
    outcome = validate("summary", draft, sections)
    assert outcome.score_cap is not None and outcome.score_cap <= 6.0


# --------------------------------------------------------------------------
# Citations
# --------------------------------------------------------------------------


def test_matching_references_are_not_capped(sections):
    real = [
        "Vaswani, A., Shazeer, N., Parmar, N., et al. Attention is all you need. Advances in Neural Information Processing Systems, 2017.",
        "Beltagy, I., Peters, M., Cohan, A. Longformer: The long-document transformer. arXiv preprint, 2020.",
        "Zaheer, M., Guruganesh, G., Dubey, A., et al. Big Bird: Transformers for longer sequences. NeurIPS, 2020.",
        "Hou, L., Pang, R., Zhou, T., et al. Token dropping for efficient BERT pretraining. ACL, 2022.",
        "Dasigi, P., Lo, K., Beltagy, I., et al. A dataset of information-seeking questions and answers anchored in research papers. NAACL, 2021.",
        "Bolya, D., Fu, C., Dai, X., et al. Token merging: Your ViT but faster. ICLR, 2023.",
        "Koreeda, Y., Manning, C. ContractNLI: A dataset for document-level natural language inference for contracts. Findings of EMNLP, 2021.",
        "Lewis, P., Perez, E., Piktus, A., et al. Retrieval-augmented generation for knowledge-intensive NLP tasks. NeurIPS, 2020.",
        "Huang, L., Cao, S., Parulian, N., et al. Efficient attentions for long document summarization. NAACL, 2021.",
        "He, P., Liu, X., Gao, J., Chen, W. DeBERTa: Decoding-enhanced BERT with disentangled attention. ICLR, 2021.",
        "Tay, Y., Dehghani, M., Bahri, D., Metzler, D. Efficient transformers: A survey. ACM Computing Surveys, 2022.",
        "Devlin, J., Chang, M., Lee, K., Toutanova, K. BERT: Pre-training of deep bidirectional transformers for language understanding. NAACL, 2019.",
    ]
    draft = CitationsOutput(
        citations=[Citation(raw=entry, is_key=index < 3) for index, entry in enumerate(real)],
        key_papers=["Attention is all you need"],
    )
    outcome = validate("citations", draft, sections)
    assert outcome.score_cap is None


def test_invented_references_are_capped(sections):
    draft = CitationsOutput(
        citations=[
            Citation(raw="Nobody, N. A paper that does not exist. Journal of Nothing, 1999.", is_key=True)
        ]
    )
    outcome = validate("citations", draft, sections)
    assert outcome.score_cap == 4.0


def test_incomplete_extraction_is_capped(sections):
    draft = CitationsOutput(
        citations=[
            Citation(
                raw="Vaswani, A., Shazeer, N., Parmar, N., et al. Attention is all you need. Advances in Neural Information Processing Systems, 2017.",
                is_key=True,
            )
        ]
    )
    outcome = validate("citations", draft, sections)
    assert outcome.score_cap is not None and outcome.score_cap <= 6.0
    assert any("of roughly 12" in note for note in outcome.notes)


def test_empty_citations_are_capped(sections):
    outcome = validate("citations", CitationsOutput(), sections)
    assert outcome.score_cap == 4.0


# --------------------------------------------------------------------------
# Insights
# --------------------------------------------------------------------------


def test_specific_insights_pass(sections):
    draft = InsightsOutput(
        takeaways=[
            "Add pruning to a frozen encoder without retraining it.",
            "Set the ratio per document rather than globally.",
            "Keep special tokens exempt from pruning.",
        ],
        applications=["Contract review under a latency budget."],
    )
    assert validate("insights", draft, sections).score_cap is None


def test_vague_insights_are_capped(sections):
    draft = InsightsOutput(
        takeaways=[
            "More research is needed on this topic.",
            "This could be useful for many teams.",
            "Set the ratio per document rather than globally.",
        ],
        applications=["Contract review."],
    )
    outcome = validate("insights", draft, sections)
    assert outcome.score_cap == 6.0


def test_too_few_takeaways_are_capped(sections):
    draft = InsightsOutput(takeaways=["Only one."], applications=["Something."])
    assert validate("insights", draft, sections).score_cap == 6.0
