# Lab 3 — Text Classification

Classification of e-commerce product descriptions into 4 categories
(`Books`, `Clothing & Accessories`, `Electronics`, `Household`).

## Variant

- **Text models:** Bag of Words and TF-IDF with bigrams
- **Classifiers:** Logistic Regression and Gradient Boosting
- **Improvement:** GridSearchCV on each of the 4 baseline combinations

## Files

- `lab3.py` — main script
- `ecommerceDataset1.csv` — input dataset
- `make_report.py` — generates the DOCX report
- `lab3_report.docx` — final report

## Dependencies

```
pip install pandas numpy scikit-learn nltk python-docx
```

## Run

```
python lab3.py
```

The script:
1. Loads the dataset and takes a stratified subset of 300 documents per
   class (allowed by the methodology).
2. Preprocesses text (lowercasing, removing non-letters, stopword removal).
3. Splits into train (70%) and test (30%).
4. Trains 4 baseline combinations (BoW/TF-IDF × LogReg/GBC) and prints
   accuracy + `classification_report` for each.
5. Tunes each combination with `GridSearchCV` and prints the best
   parameters and test accuracy.
6. Prints a final 4×2 accuracy comparison table.
