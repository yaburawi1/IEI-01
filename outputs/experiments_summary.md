# Preliminary experiments — summary (auto-generated)

## E1 Lexical vs TF-IDF matching (names-only retrieval)
- queries: 30, evaluable with proxy reference: 26, abstained: 4
- top-1 accuracy: lexical 0.038, tf-idf 0.077, agreement 0.154

## E2/E3 Minimal vs enriched knowledge; direct vs dependency reasoning

| condition | asserts | hyps (k0/k1/k>=2) | eligible | evid-based PRECEDES | vs ref P/R/F1 | abstain+conflict |
|---|---|---|---|---|---|---|
| minimal | 64 | 0/0/0 | 0 | 0 | None/0.0/None | 19+0 |
| enriched | 2352 | 25/80/286 | 105 | 17 | 0.294/0.556/0.385 | 3+5 |

## E4 Causal E-C1 (synthetic mechanism test)

| config | n | coverage | flip | F1 mean (sd) | SHD mean (sd) |
|---|---|---|---|---|---|
| C0_data_only | 100 | 0.5 | 0.0 | 0.77 (0.077) | 10.0 (3.8) |
| C0_data_only | 100 | 0.5 | 0.25 | 0.77 (0.077) | 10.0 (3.8) |
| C0_data_only | 100 | 0.5 | 0.5 | 0.77 (0.077) | 10.0 (3.8) |
| C0_data_only | 100 | 1.0 | 0.0 | 0.77 (0.077) | 10.0 (3.8) |
| C0_data_only | 100 | 1.0 | 0.25 | 0.77 (0.077) | 10.0 (3.8) |
| C0_data_only | 100 | 1.0 | 0.5 | 0.77 (0.077) | 10.0 (3.8) |
| C0_data_only | 300 | 0.5 | 0.0 | 0.857 (0.045) | 6.8 (2.7) |
| C0_data_only | 300 | 0.5 | 0.25 | 0.857 (0.045) | 6.8 (2.7) |
| C0_data_only | 300 | 0.5 | 0.5 | 0.857 (0.045) | 6.8 (2.7) |
| C0_data_only | 300 | 1.0 | 0.0 | 0.857 (0.045) | 6.8 (2.7) |
| C0_data_only | 300 | 1.0 | 0.25 | 0.857 (0.045) | 6.8 (2.7) |
| C0_data_only | 300 | 1.0 | 0.5 | 0.857 (0.045) | 6.8 (2.7) |
| C0_data_only | 1000 | 0.5 | 0.0 | 0.912 (0.05) | 5.5 (3.9) |
| C0_data_only | 1000 | 0.5 | 0.25 | 0.912 (0.05) | 5.5 (3.9) |
| C0_data_only | 1000 | 0.5 | 0.5 | 0.912 (0.05) | 5.5 (3.9) |
| C0_data_only | 1000 | 1.0 | 0.0 | 0.912 (0.05) | 5.5 (3.9) |
| C0_data_only | 1000 | 1.0 | 0.25 | 0.912 (0.05) | 5.5 (3.9) |
| C0_data_only | 1000 | 1.0 | 0.5 | 0.912 (0.05) | 5.5 (3.9) |
| C1_direct_prior | 100 | 0.5 | 0.0 | 0.77 (0.077) | 9.8 (2.7) |
| C1_direct_prior | 100 | 0.5 | 0.25 | 0.77 (0.077) | 11.1 (2.7) |
| C1_direct_prior | 100 | 0.5 | 0.5 | 0.77 (0.077) | 11.7 (3.2) |
| C1_direct_prior | 100 | 1.0 | 0.0 | 0.77 (0.077) | 8.2 (2.8) |
| C1_direct_prior | 100 | 1.0 | 0.25 | 0.77 (0.077) | 9.8 (3.2) |
| C1_direct_prior | 100 | 1.0 | 0.5 | 0.77 (0.077) | 12.6 (3.4) |
| C1_direct_prior | 300 | 0.5 | 0.0 | 0.857 (0.045) | 7.9 (2.0) |
| C1_direct_prior | 300 | 0.5 | 0.25 | 0.857 (0.045) | 9.2 (2.5) |
| C1_direct_prior | 300 | 0.5 | 0.5 | 0.857 (0.045) | 10.2 (2.9) |
| C1_direct_prior | 300 | 1.0 | 0.0 | 0.857 (0.045) | 6.0 (1.7) |
| C1_direct_prior | 300 | 1.0 | 0.25 | 0.857 (0.045) | 8.2 (2.2) |
| C1_direct_prior | 300 | 1.0 | 0.5 | 0.857 (0.045) | 11.2 (2.6) |
| C1_direct_prior | 1000 | 0.5 | 0.0 | 0.912 (0.05) | 6.7 (2.1) |
| C1_direct_prior | 1000 | 0.5 | 0.25 | 0.912 (0.05) | 8.2 (2.7) |
| C1_direct_prior | 1000 | 0.5 | 0.5 | 0.912 (0.05) | 9.6 (3.6) |
| C1_direct_prior | 1000 | 1.0 | 0.0 | 0.912 (0.05) | 4.8 (2.0) |
| C1_direct_prior | 1000 | 1.0 | 0.25 | 0.912 (0.05) | 7.2 (2.5) |
| C1_direct_prior | 1000 | 1.0 | 0.5 | 0.912 (0.05) | 10.7 (2.6) |
| C2_inferred_prior | 100 | 0.5 | 0.0 | 0.77 (0.077) | 9.8 (2.7) |
| C2_inferred_prior | 100 | 0.5 | 0.25 | 0.77 (0.077) | 11.1 (2.6) |
| C2_inferred_prior | 100 | 0.5 | 0.5 | 0.77 (0.077) | 11.9 (3.2) |
| C2_inferred_prior | 100 | 1.0 | 0.0 | 0.77 (0.077) | 8.2 (2.8) |
| C2_inferred_prior | 100 | 1.0 | 0.25 | 0.77 (0.077) | 9.8 (3.0) |
| C2_inferred_prior | 100 | 1.0 | 0.5 | 0.77 (0.077) | 12.8 (3.8) |
| C2_inferred_prior | 300 | 0.5 | 0.0 | 0.857 (0.045) | 7.9 (2.0) |
| C2_inferred_prior | 300 | 0.5 | 0.25 | 0.857 (0.045) | 9.3 (2.4) |
| C2_inferred_prior | 300 | 0.5 | 0.5 | 0.857 (0.045) | 11.0 (3.3) |
| C2_inferred_prior | 300 | 1.0 | 0.0 | 0.857 (0.045) | 6.0 (1.7) |
| C2_inferred_prior | 300 | 1.0 | 0.25 | 0.857 (0.045) | 8.2 (2.1) |
| C2_inferred_prior | 300 | 1.0 | 0.5 | 0.857 (0.045) | 11.1 (2.8) |
| C2_inferred_prior | 1000 | 0.5 | 0.0 | 0.912 (0.05) | 6.7 (2.1) |
| C2_inferred_prior | 1000 | 0.5 | 0.25 | 0.912 (0.05) | 8.3 (2.8) |
| C2_inferred_prior | 1000 | 0.5 | 0.5 | 0.912 (0.05) | 10.3 (4.1) |
| C2_inferred_prior | 1000 | 1.0 | 0.0 | 0.912 (0.05) | 4.8 (2.0) |
| C2_inferred_prior | 1000 | 1.0 | 0.25 | 0.912 (0.05) | 7.3 (2.3) |
| C2_inferred_prior | 1000 | 1.0 | 0.5 | 0.912 (0.05) | 10.2 (3.0) |

## E5 Causal E-C2 bridge (semi-synthetic)

- status: PARTIAL - semi-synthetic bridge only
- variables: ['Artificial intelligence', 'Data structure', 'Speech recognition', 'Robotics', 'Machine learning', 'Graph theory', 'Computational science', 'Natural language processing', 'Analysis of algorithms', 'Algorithm design']
- KG-derived priors: 16

| config | F1 mean (sd) | SHD mean |
|---|---|---|
| C0_data_only | 0.655 (0.035) | 16.3 |
| C1O_oracle_prior_upper_bound | 0.655 (0.035) | 12.0 |
| C1_lensc_prior | 0.655 (0.035) | 19.0 |

## E6 Information levels

- **T1** (T1_names_only): sequencing={'pairs': 28, 'abstentions': 28, 'note': 'with no asserted local knowledge, sequencing abstains for all pairs; conditional proposals reference reference-assertions only'}
- **T2** (T2_names_descriptions): sequencing={'pairs': 28, 'precedence_evidence_based': 0, 'precedence_constraint_only': 9, 'conflicts': 0, 'abstentions': 19, 'constraint_cycles': 0}
- **T3** (T3_full): sequencing={'pairs': 28, 'precedence_evidence_based': 17, 'precedence_constraint_only': 3, 'conflicts': 5, 'abstentions': 3, 'constraint_cycles': 0}