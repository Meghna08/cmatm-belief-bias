# Input data for the CMA-TM belief-bias algorithms

> **Note:** the relevant rating column used throughout, for training and for
> evaluation, is `rating_new`, not `rating`. In the CMA-TM input file,
> `rating` holds the original, unnormalised ratings and is not used by any
> program. All programs use the 'rating_new' column instead, which is also part of the dataset. In the CCOBRA training and test files, the `rating` column contains the `rating_new` values.

This file describes the input CSV files used by the CMA-TM belief-bias
algorithms (Binary, Ind, PC and Poss) and by the CCOBRA comparison models. In
particular, it explains the `rating_new` column, which was added to the
original data.

## Source

The data come from the meta-analysis by Trippas et al. (2018), as provided
by Brand et al. (2021) at https://github.com/brand-d/cogsci-beliefmodeling
(`Trippas2018.csv`). It contains 993 participants from 22 experiments, each
with 32 or 64 syllogistic problems (a few participants have between 57 and 63).

## Files

| File | Used by | Contents |
|---|---|---|
| `Trippas2018-training-test-5-3.csv` | Binary | Original data, with test responses removed |
| `Trippas2018-Normalised-Ratings-training-test-3.csv` | Binary, Ind, PC, Poss | As above, plus the `rating_new` column |
| `Trippas2018-normalised-3-train.csv` | CCOBRA models | Training rows only; `rating` holds the `rating_new` values |
| `Trippas2018-normalised-3-test.csv` | CCOBRA models | Test rows only; `rating` holds the `rating_new` values |

All files are semicolon-delimited, except where the CCOBRA settings specify
otherwise.

## Training/test split

For each participant, the rows are ordered by `sequence`. The first 5/8 of the
rows (rounded down) are training rows; the remaining rows are test rows:

| Rows per participant | Training | Test |
|---|---|---|
| 32 | 20 | 12 |
| 64 | 40 | 24 |
| 57 to 63 | 35 to 39 | 22 to 24 |

In the CMA-TM input files, the `response` field of every test row is left
empty. **All four CMA-TM programs identify training and test rows only through
this field**: a row with a response is a training row, and a row without one
is a test row. The CCOBRA training and test files contain exactly the same
training and test rows.

## Columns

| Column | Description |
|---|---|
| `id` | Participant identifier |
| `sequence` | Position of the problem in the participant's data (from the original file) |
| `task` | The two premises, e.g. `No;A;B/Some;B;C` |
| `choices` | The offered conclusion, e.g. `Some not;A;C` |
| `response` | Dichotomised response: `True` (accept, rating 4-6) or `False` (reject, rating 1-3). **Empty for test rows.** |
| `rating` | Original confidence rating given by the participant, 1 (very sure invalid) to 6 (very sure valid). **Unchanged.** |
| `rating_new` | Normalised rating (see below). Only in the normalised file. |
| `is_changed` | Whether `rating_new` differs from `rating`. Only in the normalised file. |
| `experiment_id` | Experiment identifier |
| `enc_task` | Encoded premises (mood and figure, CCOBRA convention), e.g. `EI1` |
| `enc_resp` | Encoded conclusion, e.g. `Oac` |
| `is_believable` | Whether the conclusion is believable |
| `is_valid` | Whether the conclusion is logically valid |

## The `rating_new` column

`rating_new` was added alongside the original `rating` column; the original
ratings were not overwritten. It was produced by `Normalize-Ratings-3.py`
from `Trippas2018-2.csv`, before the training/test split.

**Why:** a participant sometimes rates the same syllogistic problem
differently on different occasions, even though both ratings are in the same
response band (1-3 or 4-6). The normalisation reduces this variation.

**Which ratings are changed:** ratings are grouped per participant and per
problem, i.e. rows with the same `id`, `enc_task`, `enc_resp`, `is_believable`
and `is_valid`. A group is normalised only if

- all its ratings are in the same band (all 1-3 or all 4-6), and
- it contains at least two different rating values.

All other groups keep their original ratings: problems that appear only once,
repeats with identical ratings, and repeats whose ratings fall in different
bands.

**How:** within a group that is normalised, every rating is replaced by one
value:

1. the most frequent rating in the group;
2. if several ratings are equally frequent, the one among them that the
   participant uses most often in their other problems (same band);
3. if still tied, the average of the tied ratings, rounded half up
   (e.g. 4 and 5 give 5).

Because ratings are only replaced within a band, `response` (accept or reject)
is the same whether it is derived from `rating` or from `rating_new`.

## Which columns each program uses

| Program | Training rows | Test rows |
|---|---|---|
| CMA-TM Binary | `response` | problem only: `enc_task`, `enc_resp`, `is_believable`, `is_valid` |
| CMA-TM Ind | `response`, `rating_new` | problem only (through the binary stage) |
| CMA-TM PC | `response`, `rating_new` (all participants' training rows) | problem only (through the binary stage) |
| CMA-TM Poss | `response` | problem only (through the binary stage) |

No program reads the `rating` column, and no program reads the response or
rating of a test row.

## Evaluation

- **Binary predictions** are compared with the participant's actual response
  on each test row (accept if the rating is 4-6).
- **Rating predictions** are compared with `rating_new` on each test row, using
  the mean absolute difference. The CCOBRA comparison models are evaluated
  against the same values (in both CCOBRA files, the `rating` column holds
  the `rating_new` values).

## References

- Trippas, D., Kellen, D., Singmann, H., Pennycook, G., Koehler, D. J.,
  Fugelsang, J. A., & Dubé, C. (2018). Characterizing belief bias in syllogistic
  reasoning: A hierarchical Bayesian meta-analysis of ROC data. *Psychonomic
  Bulletin & Review, 25*, 2141-2174.
- Brand, D., Riesterer, N., & Ragni, M. (2021). Unifying models for belief and
  syllogistic reasoning. *Proceedings of the Annual Meeting of the Cognitive
  Science Society, 43*.
