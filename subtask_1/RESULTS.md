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
| E5 | 2026-12-25 | XL-LEXEME, contrastive fine-tuning | `XL-LEXEME-contrastive-ft`, ours | agglomerative, average linkage, cosine distance | threshold chosen on the other nine words | – | – | **0.788** | **0.482** | 3.0 | AUC 0.786; `model_selection/compare_models.ipynb` |
| E6 | 2026-12-25 | CALE-XLLEX, contrastive fine-tuning | `CALE-XLLEX-contrastive-ft`, ours | agglomerative, average linkage, cosine distance | threshold chosen on the other nine words | – | – | **0.761** | **0.139** | 5.6 | AUC 0.785; `model_selection/compare_models.ipynb` |
| E7 | 2026-12-25 | XL-LEXEME, contrastive fine-tuning | `XL-LEXEME-contrastive-ft`, ours | agglomerative, average linkage, cosine distance | threshold 0.230, from the Swedish validation pairs | 0.788 | 0.813 | **0.790** | **0.575** | 5.2 | One sense per usage; `clustering/clustering.ipynb` |
| E8 | 2026-12-25 | XL-LEXEME, contrastive fine-tuning | `XL-LEXEME-contrastive-ft`, ours | correlation clustering, cosine distance | threshold 0.230, from the Swedish validation pairs | 0.773 | 0.808 | **0.780** | **0.559** | 5.8 | One sense per usage; `clustering/clustering.ipynb` |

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

## Fine-tuned encoders on the merged pairs

From `fine_tuning/finetune.ipynb`, run on Colab on 2026-12-24/25 (one seed, 3 epochs) and scored on the same 2,452 validation pairs. The test split was not used. For each run the best of six checkpoints was chosen on this same split by mean AUC within word, so its scores here are slightly optimistic. No clustering is involved: these are not 1a/1b scores.

**AUC within word** (selection metric). The gain is over the same encoder before fine-tuning, with a 95% interval:

| Run | SV | EN | IT | ES | NL | RU | Mean | Gain | 95% interval |
|---|---|---|---|---|---|---|---|---|---|
| XL-LEXEME, contrastive | 0.832 | 0.724 | 0.913 | 0.908 | 0.766 | 0.816 | **0.827** | +0.011 | -0.003 to +0.023 |
| CALE-XLLEX, contrastive | 0.838 | 0.711 | 0.932 | 0.915 | 0.742 | 0.819 | **0.826** | +0.017 | -0.001 to +0.034 |
| CALE-XLLEX, AnglE | 0.802 | 0.742 | 0.929 | 0.905 | 0.762 | 0.803 | **0.824** | +0.015 | -0.005 to +0.031 |
| XL-LEXEME, AnglE | 0.815 | 0.751 | 0.911 | 0.900 | 0.730 | 0.806 | **0.819** | +0.003 | -0.013 to +0.018 |
| XL-LEXEME, before | 0.820 | 0.711 | 0.913 | 0.873 | 0.766 | 0.813 | **0.816** | | |
| CALE-XLLEX, before | 0.798 | 0.720 | 0.923 | 0.908 | 0.715 | 0.790 | **0.809** | | |

**AUC** (all pairs of a language together; no interval computed for the gain):

| Run | SV | EN | IT | ES | NL | RU | Mean | Gain |
|---|---|---|---|---|---|---|---|---|
| CALE-XLLEX, contrastive | 0.825 | 0.719 | 0.928 | 0.855 | 0.711 | 0.781 | **0.803** | +0.024 |
| CALE-XLLEX, AnglE | 0.816 | 0.719 | 0.926 | 0.840 | 0.710 | 0.784 | **0.799** | +0.020 |
| XL-LEXEME, AnglE | 0.805 | 0.705 | 0.918 | 0.851 | 0.720 | 0.779 | **0.796** | +0.018 |
| XL-LEXEME, contrastive | 0.819 | 0.698 | 0.916 | 0.855 | 0.723 | 0.754 | **0.794** | +0.016 |
| CALE-XLLEX, before | 0.814 | 0.688 | 0.916 | 0.834 | 0.683 | 0.736 | **0.779** | |
| XL-LEXEME, before | 0.817 | 0.680 | 0.909 | 0.810 | 0.702 | 0.749 | **0.778** | |

The XL-LEXEME "before" row differs slightly from the previous section (0.777) because the notebook uses the shared input format, which cuts long sentences differently.

## Effect of fine-tuning on the Swedish dev set (E1, E2, E5, E6)

Change after contrastive fine-tuning, 95% interval from a bootstrap over the 10 words. Both XL-LEXEME models use the training input format here, so "before" differs slightly from E1 (1b 0.404 instead of 0.431, 1a unchanged).

| Encoder | AUC | 1a F1 | 1b Spearman |
|---|---|---|---|
| XL-LEXEME | +0.009 (+0.001 to +0.017) | +0.003 (-0.007 to +0.014) | +0.078 (-0.003 to +0.205) |
| CALE-XLLEX | +0.014 (-0.005 to +0.033) | +0.020 (-0.014 to +0.065) | -0.141 (-0.764 to +0.372) |

**One threshold for all words**, 1a F1 / 1b Spearman at a given average number of clusters per word. This shows how the scores move with granularity. It is not a fair estimate of either score, because the same words are used to read off the threshold.

| Encoder | 2.7 clusters | 4.4 | 6.1 | 7.7 | 9.4 | 14.4 |
|---|---|---|---|---|---|---|
| XL-LEXEME, before | 0.804 / 0.434 | 0.797 / 0.479 | 0.768 / 0.501 | 0.754 / 0.544 | 0.745 / 0.619 | 0.653 / 0.660 |
| XL-LEXEME, fine-tuned | 0.809 / 0.505 | 0.788 / 0.521 | 0.783 / 0.642 | 0.771 / 0.652 | 0.758 / 0.630 | 0.704 / 0.598 |
| CALE-XLLEX, before | 0.768 / 0.466 | 0.777 / 0.503 | 0.772 / 0.546 | 0.766 / 0.571 | 0.751 / 0.536 | 0.679 / 0.614 |
| CALE-XLLEX, fine-tuned | 0.782 / 0.241 | 0.778 / 0.488 | 0.782 / 0.584 | 0.781 / 0.623 | 0.764 / 0.631 | 0.694 / 0.737 |

## Clustering threshold from the validation pairs (E7, E8)

From `clustering/clustering.ipynb`, run on 2026-12-25. For each language, the cosine distance with the best balanced accuracy on the validation pairs; 95% interval from a bootstrap over words. No Swedish dev label is used to choose it.

| | SV | EN | IT | ES | NL | RU |
|---|---|---|---|---|---|---|
| Threshold | 0.230 | 0.280 | 0.285 | 0.290 | 0.220 | 0.205 |
| 95% interval | 0.185-0.340 | 0.130-0.290 | 0.255-0.305 | 0.180-0.310 | 0.150-0.295 | 0.180-0.300 |
| Balanced accuracy | 0.741 | 0.649 | 0.858 | 0.778 | 0.684 | 0.693 |

Swedish dev scores at the two ends of the Swedish interval, 1a F1 / 1b Spearman / clusters per word:

| Algorithm | 0.185 | 0.230 (chosen) | 0.340 |
|---|---|---|---|
| Average linkage | 0.771 / 0.652 / 7.7 | 0.790 / 0.575 / 5.2 | 0.806 / 0.475 / 2.2 |
| Correlation clustering | 0.767 / 0.570 / 8.7 | 0.780 / 0.559 / 5.8 | 0.795 / 0.452 / 2.6 |

Differences, 95% interval from a bootstrap over the 10 words. E7 minus the B2 configuration (original XL-LEXEME, threshold 0.32, training input format, 0.791 / 0.457): 1a -0.001 (-0.008 to +0.006), 1b +0.118 (-0.041 to +0.396). E7 minus E8: 1a +0.010 (-0.003 to +0.025), 1b +0.016 (-0.135 to +0.140).

## One threshold per language or a single one

From `clustering/clustering.ipynb`, section 4, run on 2026-12-26 on the 2,452 validation pairs. The threshold is chosen on nine tenths of the words and checked on the others (ten folds, repeated 20 times). The single threshold gives each language the same weight. These are not 1a/1b scores: no clustering is involved.

**Held-out balanced accuracy**, mean of the six languages. Difference is per language minus single, with a 95% interval from a bootstrap over words:

| Encoder | Single threshold | 95% interval | Per language | Single | Difference |
|---|---|---|---|---|---|
| XL-LEXEME, contrastive | 0.230 | 0.205-0.300 | 0.715 | 0.714 | +0.001 (-0.006 to +0.008) |
| XL-LEXEME, AnglE | 0.135 | 0.115-0.150 | 0.716 | 0.726 | -0.010 (-0.016 to -0.005) |
| CALE-XLLEX, contrastive | 0.270 | 0.240-0.300 | 0.725 | 0.731 | -0.006 (-0.014 to +0.002) |
| CALE-XLLEX, AnglE | 0.100 | 0.095-0.110 | 0.716 | 0.725 | -0.009 (-0.013 to -0.004) |

**Difference by language**, per language minus single:

| Encoder | SV | EN | IT | ES | NL | RU |
|---|---|---|---|---|---|---|
| XL-LEXEME, contrastive | -0.009 | -0.003 | +0.020 | -0.018 | +0.014 | +0.004 |
| XL-LEXEME, AnglE | +0.009 | -0.019 | +0.005 | -0.011 | -0.022 | -0.024 |
| CALE-XLLEX, contrastive | +0.003 | -0.008 | -0.002 | -0.003 | -0.002 | -0.024 |
| CALE-XLLEX, AnglE | -0.003 | -0.016 | +0.004 | -0.014 | -0.006 | -0.017 |

For XL-LEXEME contrastive the single threshold equals the Swedish one (0.230), so E7 and E8 do not change.

## Estimating the single threshold

From `analysis/single_threshold.ipynb`, run on 2026-12-26. Best threshold by three kinds of evidence, with a 95% interval from a bootstrap over words. The English and Russian words (90 and 55, from Wiktionary) are not in our dataset. Average linkage; the Swedish best thresholds are read on the dev words themselves, so they are a check and not fair scores.

| Encoder | Pairs, six languages | English 1a | Russian 1a | Swedish 1a | Swedish 1b |
|---|---|---|---|---|---|
| XL-LEXEME, contrastive | 0.230 (0.205-0.300) | 0.140 (0.125-0.185) | 0.115 (0.115-0.155) | 0.280 (0.200-0.335) | 0.085 (0.060-0.205) |
| XL-LEXEME, AnglE | 0.135 (0.115-0.150) | 0.100 (0.080-0.120) | 0.065 (0.055-0.080) | 0.155 (0.120-0.230) | 0.035 (0.025-0.095) |
| CALE-XLLEX, contrastive | 0.270 (0.240-0.300) | 0.190 (0.140-0.205) | 0.140 (0.110-0.185) | 0.385 (0.205-0.385) | 0.140 (0.030-0.260) |
| CALE-XLLEX, AnglE | 0.100 (0.095-0.110) | 0.080 (0.060-0.085) | 0.055 (0.050-0.065) | 0.170 (0.080-0.180) | 0.070 (0.020-0.205) |

**Swedish dev scores at the threshold of the pairs**, 1a F1 / 1b Spearman: XL-LEXEME contrastive 0.790 / 0.575 (as E7), XL-LEXEME AnglE 0.790 / 0.397, CALE-XLLEX contrastive 0.778 / 0.505, CALE-XLLEX AnglE 0.778 / 0.420.

**Why English and Russian give lower thresholds** (XL-LEXEME contrastive, best threshold for 1a; temporary script, not in the repository). Their words have few usages per sense, and this alone lowers the best threshold:

| Words | Usages per sense | Best threshold |
|---|---|---|
| English, lowest / middle / highest third | 2.1 / 3.1 / 4.8 | 0.100 / 0.155 / 0.225 |
| Russian, lowest / middle / highest third | 2.1 / 2.5 / 3.2 | 0.115 / 0.125 / 0.185 |
| Swedish, all usages | about 35 | 0.280 |
| Swedish, 25 random usages per word | as in the full set | 0.280 |
| Swedish, at most 3 usages per sense | at most 3 | 0.150 |
