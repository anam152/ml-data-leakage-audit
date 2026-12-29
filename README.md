# Does data leakage always raise accuracy?

Independent AI-assisted experiment on handwritten digit parity. This is a deliberately constructed evaluation failure using real images. No client engagement or naturally occurring breach is implied.

## Findings from the archived Colab run

| Classifier | Clean mean | Contaminated mean | Paired change (percentage points) |
|---|---:|---:|---:|
| Logistic regression | 92.10% | 91.93% | -0.17 |
| Random forest | 98.11% | 99.44% | +1.34 |
| XGBoost | 97.77% | 99.44% | +1.67 |

Changes use unrounded means. See [audit report](Leakage_Audit.pdf). Run `python verify.py` first to check the supplied CSVs without fitting models. The standalone verifier adds checks after the Colab run. requirements.txt describes the matching local environment. Colab package versions were not logged.

![Comparison of paired accuracy changes](Leakage_Cover.png)

## Run
In a fresh Python 3.12 Linux environment, run these commands from the extracted project. Keep a copy of the original results since rerunning replaces them.

    python -m pip install -r requirements.txt
    python audit.py
    python verify.py
    python figures.py

Alternatively upload Leakage_Study.ipynb to Colab and run all cells on CPU. The notebook uses the runtime packages and installs XGBoost if missing. Local versions are pinned for closer replication. Small differences across versions are possible.

## Inspect the evidence
- Split 0 is the holdout. Splits 1–5 are separate CV folds spanning the entire dataset. Never pool the holdout with the folds.
- splits.csv lists the original partition and deliberate injection flag. In the leaked fit, training consists of the original training rows plus flagged test rows. checks.csv counts identical IDs and pixel vectors across partitions.
- predictions.csv stores image index, digit, actual parity, predicted parity, probability of odd and injection selection. The selected flag tracks the same subset across conditions. Only the Leaked fit trains on it.
- scores.csv contains all fits. cv_summary.csv and paired_change_pp.csv give unweighted fold statistics. verify.py independently recomputes five metrics, including AUC from ranks.
- Leakage_Audit.pdf and Leakage_Cover.png are the measured run's portfolio assets. The report combines plotted results with interpretation specific to this run. Recheck prose when modifying the experiment.

## Methodological Considerations
## Methodological Considerations

Digit parity classification provides a binary prediction
task suitable for evaluating precision, recall, F1-score
and ROC-AUC.

Identical test partitions were maintained across experimental
conditions to control for differences in sample difficulty.

Following leakage removal, the original training observations
and their ordering were restored. Fixed random seeds enabled
verification of baseline recovery.

The observed results demonstrate that data leakage does not
uniformly increase classification accuracy across algorithms.

## Limitations and Future Work

- Training set size varied across contamination conditions.
- Exact matching does not detect near-duplicate observations.
- Writer-level independence was not established.
- Further experiments could investigate multiple random
  seeds, controlled contamination ratios and group-aware
  validation strategies.
## Data credit
E. Alpaydin and C. Kaynak, Optical Recognition of Handwritten Digits, UCI Machine Learning Repository, https://doi.org/10.24432/C50P49 (CC BY 4.0, https://creativecommons.org/licenses/by/4.0/). Via sklearn.datasets.load_digits. Pixels scaled by 16, labels converted to parity, partitions created for this study. No external data download needed.

