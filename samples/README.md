# Samples

| File | What it is |
| --- | --- |
| `sample_paper.txt` | A **synthetic** paper written for this repository. It is not a real publication — the authors, numbers and results are invented — so the pipeline can be exercised end to end without redistributing anyone's copyrighted PDF. |
| `sample_brief.md` | The research brief produced from `sample_paper.txt`. |
| `sample_brief.json` | The same brief as structured data. |

## Reproducing these files

Offline, no API key, deterministic:

```bash
python -m rpa analyze samples/sample_paper.txt --provider mock --out samples
```

The committed brief was generated exactly that way, with the **mock provider** —
so the wording of each section comes from the canned responses in
`src/rpa/llm/mock_script.py`, while the *review scores, grounding checks and
audit trail in the appendix are real*: the deterministic validators genuinely
matched the evidence fragments and all 12 references against `sample_paper.txt`.

To see the system work with a real model on a real paper:

```bash
python -m rpa analyze https://arxiv.org/abs/1706.03762 --provider anthropic
```
