# CMA-TM: Individualised Algorithms for Belief-Sensitive Reasoning

Explainable Python algorithms that predict how **individuals** reason with believable or unbelievable syllogistic problems. Developed through Human–LLM collaboration using the CMA-TM framework.

This repository contains the code based on the conference paper:

> Bhadra, M. (2025). Disentangling Belief and Inference: Adaptive Algorithms for Individual Human Reasoning. In *Proceedings of the 28th European Conference on Artificial Intelligence (ECAI 2025)*, Frontiers in Artificial Intelligence and Applications, vol. 413, pp. 1454–1461. IOS Press.

---

## Overview

When reasoners judge whether a conclusion follows from syllogistic premises, they are often influenced by whether the conclusion is **believable**, not just whether it is **logically valid**. Individuals differ, though: some may accept conclusions based on their believability, others may reason more carefully along logical terms, while some may exhibit other heuristic-based reasoning behaviour.

The algorithms in this repository learn **each individual's** reasoning tendencies from their observed responses and predict how the reasoner will respond to new problems. The algorithms are:

- **Individualised:** a reasoning profile is built separately for each reasoner.
- **Explainable:** every prediction can be traced back to explicit, inspectable rules. No neural network or black-box model is involved.
- **Deterministic:** the predictions are consistent.
- **Standalone:** plain Python. No LLM is needed to run them.

## The algorithms

Problems are grouped into four types by believability and logical validity:

| Type | Believability | Validity |
|------|---------------|----------|
| 1 | Believable | Invalid |
| 2 | Believable | Valid |
| 3 | Unbelievable | Valid |
| 4 | Unbelievable | Invalid |

Participants rate each conclusion on a 1–6 scale. Ratings of 1–3 count as rejection and 4–6 as acceptance. So there are two levels to the individualised reasoning behaviour: the dichotomised acceptance or rejection, and the rating assigned in each case.

- **CMA-TM Binary:** predicts whether an individual will **accept or reject** a conclusion. From the training responses, it infers the person's levels of *credulity* (judging by believability) and *scepticism* (reasoning logically or using other strategies) for each problem type. It then applies this profile to unseen problems.
- **CMA-TM IND:** predicts the **rating** (1–6). It builds on the Binary prediction and uses the individual's own typical ratings for accepted and rejected conclusions.
- **CMA-TM PC:** predicts the **rating**. Like IND, but it also draws on other participants whose ratings correlate with the target individual's, weighted by Pearson correlation.

For each individual, the algorithms learn from the first 5/8 of their responses (training) and predict the remaining 3/8 (test).

## Results

Evaluated on 993 individuals from 22 experiments (Trippas et al., 2018).

**Acceptance and rejection (mean predictive accuracy, higher is better):**

| Model | Accuracy |
|-------|----------|
| **CMA-TM Binary** | **75%** |
| FOL + Misinterpreted Necessity | 71% |
| FOL + Selective Scrutiny | 71% |
| Global majority (baseline) | 70% |
| mReasoner + Misinterpreted Necessity | 70% |
| mReasoner + Selective Scrutiny | 70% |
| PHM + Selective Scrutiny | 62% |
| Random (baseline) | 50% |
| PHM + Misinterpreted Necessity | 44% |


**Ratings (mean absolute difference between predicted and actual rating, lower is better):** 

CMA-TM IND reaches 1.12 and CMA-TM PC 1.18, both lower than the state-of-the-art belief-augmented models.

The state-of-the-art models are used from Brand et al.: https://github.com/brand-d/cogsci-beliefmodeling

## Repository structure

```
cmatm-belief-bias/
├── src/
│   ├── cmatm_binary.py     # acceptance/rejection predictions
│   ├── cmatm_ind.py        # rating predictions (individual)
│   └── cmatm_pc.py         # rating predictions (Pearson-weighted)
├── results/                # output predictions and evaluation
├── requirements.txt
├── CITATION.cff
├── LICENSE
└── README.md
```

## Installation

Requires Python [VERSION].

```bash
git clone https://github.com/Meghna08/cmatm-belief-bias.git
cd cmatm-belief-bias
pip install -r requirements.txt
```

## Data

This repository does **not** include the dataset. Please obtain it from the original source:

> Trippas, D., Kellen, D., Singmann, H., Pennycook, G., Koehler, D. J., Fugelsang, J. A., & Dubé, C. (2018). Characterizing belief bias in syllogistic reasoning: A hierarchical Bayesian meta-analysis of ROC data. *Psychonomic Bulletin & Review*, 25(6), 2141–2174. https://doi.org/10.3758/s13423-018-1460-7


## How these algorithms were developed

The algorithms were developed with **CMA-TM** (Cognitive Model Augmentation using Transformer-based Models), a human–LLM collaborative framework. A human modeller defines the problem and supervises every step. The LLM helps identify reasoning patterns in the training data, formulate modelling hypotheses, and generate candidate code. Each candidate is run, checked against the intended hypothesis and evaluated by the human modeller, who decides whether to retain it.

The LLM is **not** used to make predictions. The result is a standalone, explainable algorithm that runs without any LLM. The algorithms have been reproduced across independent trials with the LLMs: ChatGPT, Claude and Gemini.

## Citation

If you use this code, please cite the paper:

```bibtex
@inproceedings{bhadra2025disentangling,
  author    = {Bhadra, Meghna},
  title     = {Disentangling Belief and Inference: Adaptive Algorithms for Individual Human Reasoning},
  booktitle = {Proceedings of the 28th European Conference on Artificial Intelligence (ECAI 2025)},
  series    = {Frontiers in Artificial Intelligence and Applications},
  volume    = {413},
  pages     = {1454--1461},
  publisher = {IOS Press},
  year      = {2025}
}
```

## License

MIT License. See [LICENSE](LICENSE).

## Author

**Meghna Bhadra**, Technische Universität Dresden
[Google Scholar](https://scholar.google.com/citations?user=uAXUkzMAAAAJ) · [ORCID](https://orcid.org/0009-0001-0718-3976) · [LinkedIn](https://www.linkedin.com/in/meghnabhadra/)
