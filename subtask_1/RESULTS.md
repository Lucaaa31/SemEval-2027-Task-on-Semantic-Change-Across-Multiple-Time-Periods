# Subtask 1 results

Scores on the Swedish dev set (10 words, 1983 usages), computed with `competition/evaluation/evaluation.py`. Higher is better.

| ID | Date | System | Encoder | Clustering | Parameters | 1a precision | 1a recall | 1a BCubed F1 | 1b Spearman | Clusters per word | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|
| B1 | 2026-12-23 | Monosemy baseline | none | single cluster | none | 0.646 | 0.981 | **0.756** | **0.000** | 1.0 | Every usage gets `[0]` |
| B2 | 2026-12-23 | XL-LEXEME baseline | `pierluigic/xl-lexeme` | agglomerative, average linkage, cosine distance | threshold 0.32 | 0.784 | 0.819 | **0.791** | **0.454** | 4.9 | One sense per usage; run on the Apple GPU with `subtask_1/baselines/run_xl_lexeme_any_device.py` |
| E1 | 2026-12-23 | XL-LEXEME, no fine-tuning | `pierluigic/xl-lexeme` | agglomerative, average linkage, cosine distance | threshold chosen on the other nine words | – | – | **0.785** | **0.431** | 2.9 | AUC 0.776; `model_selection/compare_models.ipynb` |
| E2 | 2026-12-23 | CALE-XLLEX, no fine-tuning | `gabrielloiseau/CALE-XLLEX` | agglomerative, average linkage, cosine distance | threshold chosen on the other nine words | – | – | **0.741** | **0.280** | 4.3 | AUC 0.771; `model_selection/compare_models.ipynb` |
| E3 | 2026-12-23 | CALE-XLM-R, no fine-tuning | `gabrielloiseau/CALE-XLM-R` | agglomerative, average linkage, cosine distance | threshold chosen on the other nine words | – | – | **0.780** | **0.492** | 2.7 | AUC 0.764; `model_selection/compare_models.ipynb` |
| E4 | 2026-12-23 | mmBERT-base, no fine-tuning | `jhu-clsp/mmBERT-base`, layers 13-15 | agglomerative, average linkage, cosine distance | threshold chosen on the other nine words | – | – | **0.756** | **0.000** | 1.0 | AUC 0.620; `model_selection/compare_models.ipynb` |

- **ID**: `B` for the organisers' baselines, `E` for our experiments.
- **Clusters per word**: average number of predicted clusters. The gold average is 5.7 senses.
- **Threshold chosen on the other nine words**: not directly comparable with B2, whose threshold of 0.32 was fixed by the organisers.
- **AUC**: probability that two usages sharing a sense are closer than two that do not, averaged over words; 0.5 is chance. It does not depend on a threshold.
- **–**: not reported by the notebook.

## Encoder comparison by word (E1-E4)

From the run of `model_selection/compare_models.ipynb` on 2026-12-23. Each cell is AUC / 1a F1 / predicted clusters.

| Word | Gold senses | E1 XL-LEXEME | E2 CALE-XLLEX | E3 CALE-XLM-R | E4 mmBERT-base |
|---|---|---|---|---|---|
| kvinna | 5 | 0.611 / 0.787 / 1 | 0.646 / 0.788 / 2 | 0.676 / 0.787 / 1 | 0.593 / 0.787 / 1 |
| skär | 6 | 0.694 / 0.631 / 3 | 0.597 / 0.438 / 11 | 0.645 / 0.582 / 6 | 0.571 / 0.545 / 1 |
| fröken | 4 | 0.772 / 0.815 / 2 | 0.837 / 0.823 / 2 | 0.599 / 0.819 / 1 | 0.522 / 0.819 / 1 |
| dumpa | 6 | 0.892 / 0.898 / 4 | 0.906 / 0.886 / 5 | 0.896 / 0.900 / 4 | 0.606 / 0.849 / 1 |
| exportera | 3 | 0.971 / 0.946 / 1 | 0.926 / 0.946 / 1 | 0.928 / 0.946 / 1 | 0.582 / 0.946 / 1 |
| fru | 5 | 0.684 / 0.890 / 4 | 0.707 / 0.890 / 3 | 0.745 / 0.890 / 4 | 0.721 / 0.896 / 1 |
| herre | 8 | 0.780 / 0.666 / 7 | 0.746 / 0.633 / 10 | 0.772 / 0.663 / 4 | 0.672 / 0.815 / 1 |
| förort | 3 | 0.546 / 0.804 / 1 | 0.559 / 0.796 / 2 | 0.608 / 0.804 / 1 | 0.602 / 0.804 / 1 |
| suga | 12 | 0.852 / 0.451 / 3 | 0.821 / 0.320 / 1 | 0.810 / 0.472 / 3 | 0.670 / 0.320 / 1 |
| motiv | 5 | 0.958 / 0.963 / 3 | 0.969 / 0.891 / 6 | 0.963 / 0.940 / 2 | 0.659 / 0.782 / 1 |

## Encoder comparison on the merged pairs, before fine-tuning

From `model_selection/compare_models_pairs.ipynb`, run on 2026-12-24 on the validation split of `subtask_1/data/` (2,452 pairs, six languages). The test split was not used. These are not 1a/1b scores: no clustering is involved.

**AUC per language**: probability that a same-sense pair is more similar than a different-sense pair; 0.5 is chance. The mean gives each language the same weight. The 95% interval is a bootstrap over words.

| Encoder | SV | EN | IT | ES | NL | RU | Mean | 95% interval |
|---|---|---|---|---|---|---|---|---|
| CALE-XLLEX | 0.814 | 0.688 | 0.916 | 0.834 | 0.683 | 0.736 | **0.779** | 0.755-0.798 |
| XL-LEXEME | 0.817 | 0.676 | 0.909 | 0.811 | 0.703 | 0.749 | **0.777** | 0.753-0.798 |
| CALE-XLM-R | 0.793 | 0.648 | 0.873 | 0.835 | 0.657 | 0.661 | **0.745** | 0.719-0.765 |
| mmBERT-base | 0.616 | 0.589 | 0.737 | 0.706 | 0.575 | 0.609 | **0.639** | 0.608-0.664 |

Difference in mean AUC from CALE-XLLEX, 95% interval: XL-LEXEME 0.001 (-0.010 to 0.012), CALE-XLM-R 0.034 (0.019 to 0.049), mmBERT-base 0.139 (0.115 to 0.165).

**AUC within word**: the same, comparing only pairs of the same word. In SV and IT the labels are not balanced within each word, so the table above partly rewards recognising the word; this one does not.

| Encoder | SV | EN | IT | ES | NL | RU | Mean |
|---|---|---|---|---|---|---|---|
| XL-LEXEME | 0.820 | 0.711 | 0.913 | 0.873 | 0.766 | 0.813 | **0.816** |
| CALE-XLLEX | 0.798 | 0.720 | 0.923 | 0.908 | 0.715 | 0.790 | **0.809** |
| CALE-XLM-R | 0.833 | 0.653 | 0.857 | 0.921 | 0.695 | 0.714 | **0.779** |
| mmBERT-base | 0.651 | 0.644 | 0.801 | 0.789 | 0.598 | 0.654 | **0.690** |

**AUC by period**, average of EN and RU (the languages with enough dated pairs):

| Encoder | Within 1800-1949 (270 pairs) | Across periods (268) | From 1950 on (272) |
|---|---|---|---|
| CALE-XLLEX | 0.678 | 0.713 | 0.741 |
| XL-LEXEME | 0.670 | 0.706 | 0.748 |
| CALE-XLM-R | 0.645 | 0.654 | 0.666 |
| mmBERT-base | 0.582 | 0.626 | 0.610 |
