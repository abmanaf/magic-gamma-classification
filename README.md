# MAGIC Gamma Telescope Classification

Binary classification of Monte Carlo–generated MAGIC gamma telescope shower images into gamma (signal) vs. hadron (background), using Hillas image parameters.

## Dataset

MAGIC gamma telescope data 2004 (`magic04`). 19,020 instances, 10 continuous features:

- `fLength`, `fWidth`, `fSize`, `fConc`, `fConc1`, `fAsym`, `fM3Long`, `fM3Trans`, `fAlpha`, `fDist`
- Target `class`: `g` (gamma/signal) → 1, `h` (hadron/background) → 0

Source: R. K. Bock et al., MAGIC project (http://wwwmagic.mppmu.mpg.de). Donor: P. Savicky, Institute of Computer Science AS CR.

## Approach (`magic+gamma+telescope (1)/classify.ipynb`)

- Load `magic04.data.csv`, map classes to binary.
- Split: 80/20 train/test, then 75/25 train/validation.
- `StandardScaler` fit on train; `RandomOverSampler` to balance classes on train only.
- Train and compare three classifiers: Logistic Regression, SVM (`SVC`), KNN (`KNeighborsClassifier`, k=5).
- Evaluate with accuracy, classification report, and confusion matrix on validation and test sets.

## Requirements

- Python, pandas, scikit-learn, imbalanced-learn, numpy

## Usage

Open and run `magic+gamma+telescope (1)/classify.ipynb` in Jupyter, ensuring `magic04.data.csv` is present in the same directory.