# Baseline comparison: math500-baseline vs the authors' unedited Gemma 3 270M IT (MATH-500)

95% intervals are bootstrap over problems (all samples of a problem stay together).

## Aggregates

| metric             |      ours |        lo |        hi |   authors | authors in our CI   |
|:-------------------|----------:|----------:|----------:|----------:|:--------------------|
| acc_strict         |    0.0320 |    0.0220 |    0.0430 |    0.0275 | True                |
| acc_lenient        |    0.0755 |    0.0595 |    0.0940 |    0.0680 | True                |
| cut_share          |    0.0805 |    0.0665 |    0.0945 |    0.0850 | True                |
| mean_tokens        | 1564.7155 | 1450.6512 | 1685.2862 | 1631.6700 | True                |
| no_answer_finished |    0.3815 |    0.3500 |    0.4125 |    0.3925 | True                |

## Acceptance checks (2-4; check 1 is tests/test_grading.py)

- [x] lenient 95% CI contains the authors' 6.8%
- [x] strict 95% CI contains the authors' 2.75%
- [x] cut share within 3 points of 8.5%
- [x] mean tokens within 15% of 1,632
- [x] run outputs saved

## Per problem (strict, solves out of 4)

Pearson 0.4391, Spearman 0.3582 between our and their solve rates.

Split-half noise ceiling (each side's 4 samples split into 2+2; correlation of solve counts across problems):
- ours vs ours 0.3889, authors vs authors 0.1588, ours vs authors 0.3082
- ours-vs-authors minus the mean of the two ceilings: 0.0344 (95% CI -0.0734 to 0.1331); about 0 means the two runs agree as much as noise allows
- ours-ours minus authors-authors: 0.2301 (95% CI 0.0175 to 0.4290): is one run more self-consistent?

Ever solved: both 19, ours only 26, authors only 29, neither 426.

Problems by (our solves, their solves):

|   ours: solves |   0 |   1 |   2 |   3 |   4 |
|---------------:|----:|----:|----:|----:|----:|
|              0 | 426 |  28 |   1 |   0 |   0 |
|              1 |  20 |   9 |   1 |   1 |   0 |
|              2 |   6 |   4 |   0 |   0 |   0 |
|              3 |   0 |   1 |   1 |   1 |   0 |
|              4 |   0 |   1 |   0 |   0 |   0 |

Largest disagreements:

| id                                  |   k_ours |   k_theirs |
|:------------------------------------|---------:|-----------:|
| test/prealgebra/1924.json           |        4 |          1 |
| test/algebra/109.json               |        3 |          1 |
| test/prealgebra/1272.json           |        2 |          0 |
| test/algebra/722.json               |        2 |          0 |
| test/number_theory/46.json          |        2 |          0 |
| test/intermediate_algebra/1151.json |        2 |          0 |
| test/prealgebra/1787.json           |        2 |          0 |
| test/precalculus/801.json           |        2 |          0 |
| test/prealgebra/505.json            |        1 |          3 |
| test/algebra/864.json               |        0 |          2 |

## By level (strict)

|   level |   problems |   ours |     lo |     hi |   authors |
|--------:|-----------:|-------:|-------:|-------:|----------:|
|       1 |         43 | 0.0872 | 0.0349 | 0.1512 |    0.0640 |
|       2 |         90 | 0.0639 | 0.0306 | 0.1028 |    0.0500 |
|       3 |        105 | 0.0381 | 0.0167 | 0.0619 |    0.0357 |
|       4 |        128 | 0.0059 | 0.0000 | 0.0117 |    0.0117 |
|       5 |        134 | 0.0131 | 0.0056 | 0.0224 |    0.0093 |

## By subject (strict)

| subject                |   problems |   ours |     lo |     hi |   authors |
|:-----------------------|-----------:|-------:|-------:|-------:|----------:|
| Algebra                |        124 | 0.0524 | 0.0282 | 0.0786 |    0.0484 |
| Counting & Probability |         38 | 0.0197 | 0.0000 | 0.0526 |    0.0132 |
| Geometry               |         41 | 0.0244 | 0.0061 | 0.0488 |    0.0122 |
| Intermediate Algebra   |         97 | 0.0129 | 0.0026 | 0.0284 |    0.0155 |
| Number Theory          |         62 | 0.0161 | 0.0000 | 0.0403 |    0.0000 |
| Prealgebra             |         82 | 0.0518 | 0.0244 | 0.0854 |    0.0579 |
| Precalculus            |         56 | 0.0223 | 0.0000 | 0.0580 |    0.0089 |
