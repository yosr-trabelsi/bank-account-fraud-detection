# Bank Account Fraud Detection: a Machine Learning Project

Supervised classification project (Machine Learning course, ESSECT, Licence en Informatique de Gestion).
The goal is to detect fraudulent online bank account applications and to compare three classical algorithms
on a very imbalanced dataset.

**Author:** Yosr

---

## 1. Problem

Each row of the dataset is an online bank account application. A fraudster may impersonate someone or invent an
identity, then max out the credit line attached to the account. The bank wants to flag these applications.

- **Task:** binary classification
- **Target:** `fraud_bool` (0 = legitimate, 1 = fraud)
- **Difficulty:** only about **1.1 %** of applications are fraudulent, so accuracy alone is misleading
  (a model that always answers "legitimate" gets 98.9 % accuracy and detects nothing).

## 2. Dataset

| | |
|---|---|
| Name | Bank Account Fraud (BAF) Dataset Suite, NeurIPS 2022 (Feedzai) |
| File used | `Base.csv` (the base variant) |
| Size | 1,000,000 rows, 32 columns (31 explanatory variables + the target) |
| Nature | Synthetic data, generated from a real anonymized bank dataset |
| Kaggle | https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022 |
| GitHub | https://github.com/feedzai/bank-account-fraud |
| Paper | Jesus et al., *Turning the Tables: Biased, Imbalanced, Dynamic Tabular Datasets for ML Evaluation*, NeurIPS 2022 (https://arxiv.org/abs/2211.13358) |

The dataset is **not included** in this repository (file too large). Download `Base.csv` from Kaggle.

The 31 variables describe the applicant (age, income, employment, housing), the contact data (e-mail, phones),
the application (credit limit, risk score), recent activity (velocity and count aggregates) and the device/session used.

## 3. Method

The notebook follows these steps, in this order.

1. **Presentation and exploration:** target, size, types, number of distinct values, duplicates, missing values,
   descriptive statistics and visualizations.
2. **Sampling:** a stratified sample of 200,000 rows (about 2,200 frauds) to keep computations fast on Colab.
3. **Train/test split:** 80 % / 20 %, stratified (160,000 / 40,000 rows, 441 frauds in the test set), done
   **before** any transformation that learns from the data, to avoid data leakage.
4. **Preprocessing** (everything that learns from data is fitted on the training set only):
   - removal of the constant column `device_fraud_count`;
   - hidden missing values: in five columns, `-1` means "unknown". They are converted to `NaN` and imputed with the
     training median. Three binary indicators keep the information "value was absent"
     (`prev_address_manquant`, `bank_months_manquant`, `balcon_negatif`), since absence is linked to a higher fraud rate;
   - `velocity_6h`: 4 impossible negative values set to 0;
   - outliers detected with the IQR method but **not removed** (in a 1 % fraud problem, extreme values often carry signal);
   - one-hot encoding of the 5 categorical variables;
   - standardization of numeric variables (used for logistic regression only);
   - feature selection: `month` removed (correlation 0.85 with `velocity_4w`, almost no link with fraud) and `source` removed
     (near-zero importance, 0.7 % of rows). Final dataset: 51 columns.
5. **Models:** three algorithms, all with `class_weight='balanced'` to compensate the rarity of fraud.

   | Model | Main settings |
   |---|---|
   | Logistic regression | `max_iter=1000`, standardized data |
   | Decision tree | `max_depth=8`, `min_samples_leaf=50` |
   | Random forest | 100 trees, `max_depth=12`, `min_samples_leaf=20` |

6. **Evaluation** on the test set with precision, recall, F1, ROC-AUC and PR-AUC, plus confusion matrices,
   precision-recall curves, an illustration of the decision threshold, and the logistic regression coefficients.

## 4. Results (test set: 40,000 applications, 441 frauds)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| Logistic regression | 0.805 | 0.045 | 0.819 | 0.085 | 0.890 | 0.125 |
| Decision tree | 0.783 | 0.035 | 0.701 | 0.067 | 0.773 | 0.076 |
| Random forest | 0.947 | 0.096 | 0.449 | 0.158 | 0.873 | 0.122 |

Reference points: accuracy of an "always legitimate" model = 0.989; PR-AUC of a random model = 0.011.

| Model | Frauds detected | Frauds missed | False alarms |
|---|---|---|---|
| Logistic regression | 361 | 80 | 7,725 |
| Decision tree | 309 | 132 | 8,533 |
| Random forest | 198 | 243 | 1,867 |

**Main observations**

- All models are well above chance (PR-AUC about 11 times the random baseline), but the problem remains hard.
- The decision tree is clearly behind on ranking quality (ROC-AUC 0.773).
- Logistic regression and random forest are very close on threshold-independent metrics (PR-AUC 0.125 vs 0.122).
  With only 441 frauds in the test set, this gap is too small to call a real difference. They mainly differ in their
  operating point: logistic regression catches more frauds but raises many more false alarms.
- The decision threshold (0.5 by default) is a tuning parameter. Raising it gives fewer alerts, lower recall and
  higher precision. It was only illustrated, not optimized.
- Variables that matter most in both the random forest importance and the logistic regression coefficients include
  `housing_status_BA`, `device_os_windows` and the "no previous address" indicator.

The final model choice and its justification are in the **Conclusion** section of the notebook.

## 5. Limitations

- The data are synthetic: results would not transfer directly to a real bank.
- A single train/test split, no cross-validation: no estimate of variability.
- Hyperparameters and decision threshold were not optimized (a separate validation set would be needed).
- Some categories are very rare (for example 50 to 368 rows), so their fraud rates and coefficients are unreliable.
- The interpretations of why models differ are hypotheses, not verified results.

## 6. Possible improvements

- Cross-validation and hyperparameter search.
- A validation set to choose the decision threshold according to the cost of a missed fraud vs a false alarm.
- Resampling of the training set (for example SMOTE) and other models (for example gradient boosting).
- A temporal split using the `month` variable, closer to real deployment.

## 7. How to run

1. Download `Base.csv` from Kaggle (a `Base.csv.zip` file is fine) and put it in your Google Drive.
2. Open the notebook in Google Colab.
3. In the loading cell, set `DATA_PATH` to the location of your file, for example
   `/content/drive/MyDrive/Base.csv.zip`.
4. Run **Runtime → Run all** and authorize access to Google Drive when asked.

Total runtime is a few minutes (the random forest takes about 40 seconds to train).

**Libraries:** `pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn` (all preinstalled on Colab).

All random operations use `random_state=42`, so results are reproducible.
