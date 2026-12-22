# SemEval-2027: Task on Semantic Change Across Multiple Time Periods

Nina Tahmasebi, Pierluigi Cassotti, Felix Morger, Lucia Siciliani, Eduardo Calò, Pablo Mosteiro, Stefano De Pascale, Mariia Fedorova

<p align="center">
  <img width="452" height="113" alt="image" src="https://github.com/user-attachments/assets/9afd9775-18a7-47e3-9238-571eb9e8e132" />
</p>

### Abstract

Help shape the future of Lexical Semantic Change Detection! Join the SemEval-2027 shared task on tracking word meanings across multiple time periods.

**Date** Jun 26, 2026 9:00 AM — Mar 30, 2027 12:30 PM

**Event** [Semantic Change Across Multiple Time Periods (SemEval-2027)](https://www.codabench.org/competitions/17510/)

## Overview

Computational modeling of semantic change aims to study how the meanings of words evolve over time. Existing benchmarks have mostly focused on comparing two time periods, but semantic change is often gradual and unfolds across decades. This task extends the evaluation setting from two time periods to ten, enabling the modeling of individual word senses and their dynamics over time.

The task is based on a novel, multilingual benchmark covering Swedish, English, Italian, Spanish, Dutch, and Russian, with manually annotated data across ten time periods and approximately 120,000 human annotations.

## Task Description

# Subtask 1: Diachronic Word Sense Induction

The objective of Subtask 1 is to discover how the meanings of a word evolve over time **without access to predefined sense inventories**.

Participants receive dated usages of a target word and must automatically identify the underlying senses. The predictions are used for two complementary tracks through which Subtask 1 is evaluated.

### Goal

Assign each usage of a target word to the senses it expresses.

Participants are free to induce any number of senses. The sense identifiers themselves are arbitrary; only the grouping of usages is evaluated.

### Input

For every usage, participants receive:

- the sentence,
- the target word,
- the publication year,
- a textual definition of the target sense.

### Example

A system could produce:

| Usage | Senses |
|---|---|
| "The mouse ran across the floor." | [1] |
| "The laboratory mouse..." | [2] |
| "The mouse was on the kitchen table." | [1,2] |
| "Click the mouse button." | [1] |

Here, cluster **1** represents the animal sense, while cluster **2** represents the computer device.

Multiple senses can be assigned to the same sentence. However, if your system produce only one label per sentence, read how to format your submission in the Data and Submission Format section.

---

## Subtask 1a: Diachronic Sense Assignment

### Evaluation

Performance is measured using **BCubed F1**, a clustering metric that evaluates how well predicted sense assignments match the gold standard.

Scores are computed independently for each target word and then macro-averaged across all target words for each language.

---

## Subtask 1b: Sense Dynamics

### Goal

Estimate how the distribution of senses changes over time.

Instead of evaluating individual usages, this track focuses on the **temporal evolution** of each induced sense.

### Evaluation

A semantic change score is computed from the annotated sense distributions using **Jensen-Shannon Divergence (JSD)** between consecutive time periods.

Participant systems are evaluated by comparing their predicted rankings with the gold rankings using **Spearman's rank correlation coefficient**.

Higher correlation indicates better modeling of semantic change.

---

# Subtask 2: Hypothesis-Driven Change Detection

Unlike Subtask 1, participants are given a **target sense definition**.

The objective is to identify which usages correspond to that specific meaning.

This setting reflects many real-world humanities applications, where researchers are interested in tracing the evolution of one particular concept rather than discovering all possible senses.

### Input

For every usage, participants receive:

- the sentence,
- the target word,
- the publication year,
- a textual definition of the target sense.

### Output

For each usage, systems must predict whether the usage expresses the provided sense.

| Usage | Prediction |
|---|---|
| expresses target sense | 1 |
| does not express target sense | 0 |

### Evaluation

Performance is measured using **F1-score**, computed independently for each target word and then averaged across all words.

---

# Evaluation Summary

| Track | Evaluation | Goal | Output | Metric |
|---|---|---|---|---|
| **Subtask 1**<br>Group usages by semantic sense (i.e., diachronic WSI) | **1a: Accuracy of sense assignments** | Group usages by semantic sense | Cluster assignment | BCubed F1 |
|  | **1b: Measure semantic change score across time** | Model semantic change across time | Change ranking | Spearman Correlation |
| **Subtask 2**<br>Detect all usages of a given sense | **Accuracy of usage classification** | Detect usages matching a target sense | Binary classification | Average F1 |

## Data

The benchmark contains dated usages from diachronic corpora spanning approximately 1880–2023. Each language is divided into ten time periods of roughly equal length.

- **Swedish:** 40 target words, plus 10 development words
- **English:** 30 target words
- **Italian, Spanish, Dutch, and Russian:** 15 target words each

For each target word, usages are sampled from each time period. Each usage is manually annotated by at least three annotators.

## How to participate

The task, together with data and the evaluation, is hosted on Codabench and more information is available on: [SemEval-2027 Task 3 Codabench](https://www.codabench.org/competitions/17510/)

# Important Dates

- Training data ready: 1 September 2026
- Evaluation start: 10 January 2027
- Evaluation end by: latest date 31 January 2027
- Paper submission due: February 2027
- Notification to authors: March 2027
- Camera ready due: April 2027
- SemEval workshop: Summer 2027 (co-located with a major NLP conference)

# Organisers:

[Nina Tahmasebi](https://tahmasebi.se/), [Pierluigi Cassotti](https://pierluigic.github.io/) [Felix Morger](https://www.gu.se/om-universitetet/hitta-person/felixmorger), [Lucia Siciliani](https://swap.di.uniba.it/members/siciliani.lucia/), [Eduardo Calò](https://eduardo-calo.github.io/), [Pablo Mosteiro](https://www.uu.nl/staff/PJMosteiroRomero), [Stefano De Pascale](https://bcls.research.vub.be/prof-dr-stefano-de-pascale), and [Mariia Fedorova](https://www.mn.uio.no/ifi/english/people/aca/mariiaf/)

## References:

- Nina Tahmasebi, Adam Jatowt, Lars Borin. [Survey of Computational Approaches to Lexical Semantic Change Detection](https://doi.org/10.5281/zenodo.5040302). Nina Tahmasebi, Lars Borin, Adam Jatowt, Yang Xu, Simon Hengchen (eds). Computational Approaches to Semantic Change. Berlin: Language Science Press.
- Francesco Periti and Nina Tahmasebi[A Systematic Comparison of Contextualized Word Embeddings for Lexical Semantic Change](https://aclanthology.org/2024.naacl-long.240). (2023) In Proc. of NAACL2024
- Stefano Montanelli and Francesco Periti, [Lexical Semantic Change through Large Language Models: a Survey](https://dl.acm.org/doi/full/10.1145/3672393). ACM Computing Surveys (2024)
- Pierluigi Cassotti, Lucia Siciliani, Marco DeGemmis, Giovanni Semeraro, Pierpaolo Basile, [XL-LEXEME: WiC Pretrained Model for Cross-Lingual LEXical sEMantic changE](https://aclanthology.org/2023.acl-short.135/). (2023) In Proc. of ACL2023
- Simon Hengchen, Nina Tahmasebi, Dominik Schlechtweg, Haim Dubossarsky. [Challenges for Computational Lexical Semantic Change](https://langsci-press.org/catalog/view/303/3037/2384-1). Nina Tahmasebi, Lars Borin, Adam Jatowt, Yang Xu, Simon Hengchen (eds). Computational Approaches to Semantic Change. Berlin: Language Science Press.

[Language Change Detection](https://www.changeiskey.org/tag/language-change-detection/) · [Historical Semantic Change](https://www.changeiskey.org/tag/historical-semantic-change/) · [Lexical Replacement](https://www.changeiskey.org/tag/lexical-replacement/) · [Digital Humanities](https://www.changeiskey.org/tag/digital-humanities/)
