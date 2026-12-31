# Employee retention analysis

**How much did a random forest improve on logistic regression?** In my MSc study, it correctly classified four more survey responses out of 34 held-out cases. That is an 11.8 percentage point gain on one small test set.

I used SPSS to explore the survey and Python to compare three classifiers. The survey covered working conditions, career development, job satisfaction and employees’ experiences of leaving a company.

## Project documents

[Final report (PDF)](Employee-Retention-Final-Report.pdf) · [PowerPoint slides](Employee-Retention-Presentation.pptx) · [Research poster (A3 PDF)](Employee-Retention-Poster.pdf)

## Results from the study

| Model or comparison | Correct | Accuracy |
| --- | ---: | ---: |
| Random forest | 26 / 34 | **76.5%** |
| Always predict the most frequent test class | 23 / 34 | 67.6% |
| Logistic regression | 22 / 34 | 64.7% |
| Decision tree | 17 / 34 | 50.0% |

The majority-class row gives context for the class imbalance. The random forest got three more cases right than this simple benchmark. It still missed five of the eleven class 0 cases. A larger, independent test would help establish whether the improvement holds.

| Logistic regression | Random forest |
| --- | --- |
| ![Logistic regression confusion matrix with 5 and 17 correct predictions](logistic-regression.png) | ![Random forest confusion matrix with 6 and 20 correct predictions](random-forest.png) |

These are the original confusion matrices. The decision tree score comes from the saved classification report. The comparison describes this research sample only and should not guide decisions about individual employees.

## Check the numbers

From the repository directory, run the following command with Python 3.9 or later. It uses the aggregate counts in the two figures and requires only the standard library.

```sh
python retention.py
```

## Run the model comparison

With the dependencies listed in [requirements.txt](requirements.txt) available, run the demonstration.

```sh
python retention.py --demo
```

[The Python script](retention.py) adapts the dissertation appendix. It keeps the 70/30 split, seed 42, logistic regression, decision tree and 100-tree random forest. The public version estimates missing values using training rows only. It generates a fictional survey with five numeric features so the workflow can be run without access to participant records.

The demo prints its own scores separately. The original study used private data and a different preprocessing workflow, so these scores are not a replication of the historical results.
