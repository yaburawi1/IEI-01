# LENS-C — Independent Exploratory Implementation (IEI-01)

A small, self-contained exploratory prototype of the LENS-C framework
("lightweight, causal-aware, explainable neuro-symbolic framework for
evidence-based curriculum sequencing in low-resource higher education"),
built independently from the specification in
`LENS_C_Knowledge_Model_v1.0.md` (included unmodified for reference).

This is a proof of concept, not a production system. No LLMs, no database,
no microservices: plain Python, JSON file storage, numpy + scipy only.

## Package layout

```
LENS_C_Knowledge_Model_v1.0.md   original specification (unmodified, reference only)
README.md                        this file
requirements.txt                 dependencies
data/raw/cpr_recover/            CPR-Recover dataset (vendored, unmodified; CC BY-NC-SA 4.0)
lensc/
  lexicon.py                     normalization, tokenization, TF-IDF index, lexical matching
  kg.py                          knowledge model: Course/Concept/Assertion/Evidence,
                                 evidence dedup, conflict + circular-support handling
  acquire.py                     knowledge acquisition (5.1): gazetteer linking, EXPECTS
                                 regex, dependency-annotation import, rule R-EX
  reason.py                      symbolic reasoning (5.3): k=0/k=1/k>=2 hypotheses,
                                 eligibility, supply-vs-contribution, genericity filter
  sequence.py                    curriculum sequencing (5.5): precedence decisions,
                                 constraints, conflicts, abstention, topological tiers
  explain.py                     explanation (5.6): only from actually-used evidence
  causal.py                      causal layer (5.4): PC algorithm, Fisher-z CI test,
                                 Meek rules, CPDAG-SHD, prior knowledge handling
  measure.py                     wall-clock timer + peak memory
  run_scenario.py                end-to-end scenario (8 CMU courses) -> outputs/stage*.json
  experiments.py                 experiments E1-E6 -> outputs/experiments.json
  robustness.py                  robustness cases R1-R10 + circular-support check
tests/test_correctness.py        20 functional/logical correctness tests
outputs/                         all generated artefacts (committed as produced)
```

## Environment

- Python 3.12.14 (any Python >= 3.10 should work; dataclasses + `X | Y` syntax used)
- numpy 2.5.5, scipy 1.18.1 (see `requirements.txt`)
- CPU only; no GPU, no network access needed at runtime (data is vendored)

## Dataset

**CPR-Recover** (Liang, Lu, et al., "Assessing Bipartite Course-Requisite
Alignment", EAAI 2017), retrieved from
`https://github.com/harrylclc/eaai17-cpr-recover`, files vendored unmodified
in `data/raw/cpr_recover/`:

| File | Contents | Size |
|---|---|---|
| `cs_courses.csv` | 654 CS courses, 11 US universities (id, description) | 654 rows |
| `cs_edges.csv` | 861 institutional prerequisite edges between courses | 861 rows |
| `cs_annotations.tsv` | 3,544 concept-pair prerequisite annotations (3 annotators each) | 3,544 rows |
| `cs_preqs.csv` | 1,008 majority-vote concept prerequisite pairs over 407 concepts | 1,008 rows |

License: CC BY-NC-SA 4.0 (per the dataset README). Research/educational use
only. Provenance, statistics, and limitations are analysed in the report
(Section C). **Re-preparation:** nothing to do — the raw files are used
directly by `lensc.acquire`. If you delete `data/raw/cpr_recover/`,
re-download the four files above from the GitHub repository (no other
preparation step is required).

## Reproducible execution

Run from this directory:

```bash
pip install -r requirements.txt

# 1. End-to-end scenario with full data-flow trace
python3 -m lensc.run_scenario

# 2. Preliminary experiments E1-E6 (about 2.5 minutes; E4 causal mechanism dominates)
python3 -m lensc.experiments

# 3. Robustness / failure cases
python3 -m lensc.robustness

# 4. Correctness tests
python3 -m unittest discover -s tests
```

All scripts are deterministic (fixed random seeds inside `experiments.py`
and `causal.py`) and write only under `outputs/`. Measured wall-clock on a
single CPU core: `run_scenario` ≈ 2 s, `experiments` ≈ 158 s, `robustness`
≈ 1 s; peak process memory ≈ 119 MiB during `experiments`.

## Key outputs

- `outputs/stage0_dataflow_trace.json` … `stage5_explanations.json` —
  intermediate artefacts of the end-to-end scenario (Section E of the report)
- `outputs/experiments.json` + `experiments_summary.md` — raw and summarised
  experimental results (Section F)
- `outputs/robustness.json` — failure-injection results (Section G)
- `LENS_C_IEI_01_Report.md` — the comprehensive report (Sections A–L)

## Citation note

CPR-Recover: Liang, C., Lu, Z., Li, X., Zhao, J., Lin, H., & Yu, P. S.
(2017). "Assessing Bipartite Course-Requisite Alignment Based on Concepts
and Prerequisite Relations Extracted from Course Description Videos."
International Educational Data Mining Society (EAAI 2017). Dataset used
unmodified under CC BY-NC-SA 4.0; the `cs_preqs.csv` concept-pair
annotations are used ONLY as an evaluation reference and for variable
selection, never as automatic input to the acquisition pipeline's priors
(leakage caveats documented in the report).
