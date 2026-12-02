# Probability of default

I estimate a probability of default on the UCI Default of Credit Card Clients file: 30,000 credit-card accounts from Taiwan, with a flag for default in the next month. The model is a logistic scorecard. A gradient boosting model on the same split is there as a comparison.

## Data

The workbook is downloaded on first run from the UCI Machine Learning Repository (CC BY 4.0). It is cached under `data/` and left out of git. The script checks the file against a known hash.

Yeh, I. (2009). Default of Credit Card Clients [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C55S3H.

The default rate is 22.1%. The file has no application date, so the validation sample is a stratified 70/30 holdout. Sex is on the file. I leave it out.

## Approach

Binning and the regression are fit on the training sample only: 21,000 accounts, seed 42. Each characteristic is binned, and each bin is replaced by its weight of evidence, defined as the log of the share of non-defaults over the share of defaults. A characteristic stays in the model when its information value is at least 0.02, the correlation of its weight of evidence with any stronger characteristic is below 0.70, and the logistic coefficient is negative and significant at 5%. A safer bin has a higher weight of evidence, so the coefficient on weight of evidence should be negative.

Three characteristics stay in:

| Characteristic | Information value |
| --- | ---: |
| Latest repayment status | 0.894 |
| Earlier months past due | 0.689 |
| Credit limit | 0.167 |

Latest status on its own has a holdout AUC of 0.700. The two delinquency measures move together (correlation of the weight-of-evidence columns is 0.58) and both keep a coefficient. Age, marriage and education fall below the information-value cutoff. Undocumented education codes, and the small "other" code, are coded as university. Utilization has an information value of 0.049 and the payment-to-statement ratio 0.096. In the regression both coefficients are indistinguishable from zero, so they stay out of the scorecard.

Points use the usual scaling: 600 points at odds of 50 good accounts to 1 bad, and 20 points to double the odds. The integer score runs from 440, with every characteristic in its worst bin, to 554 in the best. Base points are 523. This book defaults at 22%, so the scores sit below the 600-point anchor. Rank-ordering metrics use the model PD. Points in `outputs/scorecard.csv` are rounded to the nearest integer.

On this file, revolving accounts default less often than accounts coded paid duly: 12.6% against 17.0% in the training sample. The points follow that, +14 for revolving and +7 for paid duly. Two or more months late is -44 to -47.

The gradient boosting model sees the same candidate characteristics, including the ones the scorecard drops. It is a depth-3 model with 200 trees. It has no points scale.

## Results

Holdout, 9,000 accounts.

| Model | AUC | Gini | KS |
| --- | ---: | ---: | ---: |
| Scorecard, train | 0.763 | 0.525 | 0.419 |
| Scorecard, holdout | 0.744 | 0.487 | 0.394 |
| Gradient boosting, train | 0.794 | 0.587 | 0.441 |
| Gradient boosting, holdout | 0.772 | 0.544 | 0.400 |

PSI of the integer score, training sample against the holdout, is 0.0005. On a random split that only checks that the two samples have the same mix.

Mean predicted PD on the holdout is 0.219, against an observed default rate of 0.221. Across deciles the count-weighted absolute gap is 1.6 percentage points. The worst decile is predicted at 0.713 and comes in at 0.681. The safest deciles sit close together, and the observed rates there swap order in a couple of bands. Decile 1 on the chart is the lowest predicted PD.

![Holdout ROC](outputs/roc.png)

![Holdout calibration](outputs/calibration.png)

Internal grades are fixed PD bands for this exercise, up to 2%, 5%, 10%, 15%, 22%, 35%, 50%, and the remainder. Grades 1 and 2 are empty on the holdout. Grade 4, PD up to 15%, holds 4,683 of the 9,000 accounts, with an observed default rate of 12.1%. Grade 8, PD above 50%, holds 1,033 accounts, observed rate 66.0%. The full table is `outputs/grades_holdout.csv`.

Expected loss on the holdout is PD x LGD x EAD. I set LGD to 45% and EAD to the positive latest statement balance, with no add-on for undrawn limit. That gives 43.0 million of expected loss on 461.7 million of exposure, or 9.3% of EAD. The unit is the New Taiwan dollar, as on the file. LGD is an assumption.

## How to run

From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/run_model.py
pytest
```

The script writes the scorecard, the bin statistics, the calibration and grade tables, and the two charts to `outputs/`.

## Limitations

This is a behavioral PD on accounts already on the book, including accounts that are already past due. Latest repayment status does most of the work. One cross-section, one product, one market. The holdout was drawn at random. It does not show how the score would move through time. A 22% default rate is high for a current retail book, which is why the top grades are empty. I would not use these numbers for capital or for a reported PD.
