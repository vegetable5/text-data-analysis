import re
import numpy as np
import pandas as pd
import nltk
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report

nltk.download('stopwords')

# Load dataset
data_df = pd.read_csv('ecommerceDataset1.csv')
data_df = data_df.dropna(subset=['text'])
data_df = data_df.groupby('category', group_keys=False).sample(n=300, random_state=0)
print(data_df['category'].value_counts())

# Preprocessing
wpt = nltk.WordPunctTokenizer()
stop_words = nltk.corpus.stopwords.words('english')

def preproc_doc(doc):
    doc = re.sub(r'[^a-zA-Z\s]', '', doc, re.I|re.A)
    doc = doc.lower()
    doc = doc.strip()
    tokens = wpt.tokenize(doc)
    filtered_tokens = [token for token in tokens if token not in stop_words]
    doc = ' '.join(filtered_tokens)
    return doc

preproc_corpus = np.vectorize(preproc_doc)
p_corpus = preproc_corpus(data_df['text'])

# Train/test split
train_corpus, test_corpus, train_label_names, test_label_names = train_test_split(
    p_corpus, data_df['category'], test_size=0.3, random_state=0)

results = {}

# ---------------- Baseline models ----------------

# BoW + Logistic Regression
cv = CountVectorizer()
cv_train_features = cv.fit_transform(train_corpus)
cv_test_features = cv.transform(test_corpus)
lr = LogisticRegression()
lr.fit(cv_train_features, train_label_names)
score = lr.score(cv_test_features, test_label_names)
print('\nBoW + LogReg:', score)
print(classification_report(test_label_names, lr.predict(cv_test_features)))
results['BoW + LogReg'] = score

# BoW + Gradient Boosting
gbc = GradientBoostingClassifier(n_estimators=10, random_state=0)
gbc.fit(cv_train_features, train_label_names)
score = gbc.score(cv_test_features, test_label_names)
print('\nBoW + GBC:', score)
print(classification_report(test_label_names, gbc.predict(cv_test_features)))
results['BoW + GBC'] = score

# TF-IDF (bigrams) + Logistic Regression
tv = TfidfVectorizer(use_idf=True, min_df=0.0, max_df=1.0, ngram_range=(1, 2))
tv_train_features = tv.fit_transform(train_corpus)
tv_test_features = tv.transform(test_corpus)
lr = LogisticRegression()
lr.fit(tv_train_features, train_label_names)
score = lr.score(tv_test_features, test_label_names)
print('\nTFIDF(bigrams) + LogReg:', score)
print(classification_report(test_label_names, lr.predict(tv_test_features)))
results['TFIDF(bigrams) + LogReg'] = score

# TF-IDF (bigrams) + Gradient Boosting
gbc = GradientBoostingClassifier(n_estimators=10, random_state=0)
gbc.fit(tv_train_features, train_label_names)
score = gbc.score(tv_test_features, test_label_names)
print('\nTFIDF(bigrams) + GBC:', score)
print(classification_report(test_label_names, gbc.predict(tv_test_features)))
results['TFIDF(bigrams) + GBC'] = score

# ---------------- GridSearchCV tuning ----------------
results_gs = {}

# BoW + LogReg
pipe = Pipeline([('cv', CountVectorizer()), ('lr', LogisticRegression())])
param_grid = {'cv__ngram_range': [(1, 1), (1, 2)], 'lr__C': [0.1, 1, 10]}
gs = GridSearchCV(pipe, param_grid, cv=5)
gs.fit(train_corpus, train_label_names)
score = gs.score(test_corpus, test_label_names)
print('\nGS BoW + LogReg, best:', gs.best_params_, 'accuracy:', score)
results_gs['BoW + LogReg'] = score

# BoW + GBC
pipe = Pipeline([('cv', CountVectorizer()), ('gbc', GradientBoostingClassifier(random_state=0))])
param_grid = {'gbc__n_estimators': [10, 50]}
gs = GridSearchCV(pipe, param_grid, cv=3)
gs.fit(train_corpus, train_label_names)
score = gs.score(test_corpus, test_label_names)
print('\nGS BoW + GBC, best:', gs.best_params_, 'accuracy:', score)
results_gs['BoW + GBC'] = score

# TF-IDF + LogReg
pipe = Pipeline([('tfidf', TfidfVectorizer()), ('lr', LogisticRegression())])
param_grid = {'tfidf__ngram_range': [(1, 1), (1, 2)], 'lr__C': [0.1, 1, 10]}
gs = GridSearchCV(pipe, param_grid, cv=5)
gs.fit(train_corpus, train_label_names)
score = gs.score(test_corpus, test_label_names)
print('\nGS TFIDF + LogReg, best:', gs.best_params_, 'accuracy:', score)
results_gs['TFIDF(bigrams) + LogReg'] = score

# TF-IDF + GBC
pipe = Pipeline([('tfidf', TfidfVectorizer()), ('gbc', GradientBoostingClassifier(random_state=0))])
param_grid = {'tfidf__ngram_range': [(1, 1), (1, 2)], 'gbc__n_estimators': [10, 50]}
gs = GridSearchCV(pipe, param_grid, cv=3)
gs.fit(train_corpus, train_label_names)
score = gs.score(test_corpus, test_label_names)
print('\nGS TFIDF + GBC, best:', gs.best_params_, 'accuracy:', score)
results_gs['TFIDF(bigrams) + GBC'] = score

# ---------------- Accuracy comparison ----------------
print('\nAccuracy comparison:')
print('Combination                      Baseline  GridSearchCV')
for key in results:
    print(f'{key:30s}   {results[key]:.4f}    {results_gs[key]:.4f}')