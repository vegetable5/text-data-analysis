# Lab 2 — Text Data Models

Text models built with scikit-learn and gensim on a 6-document corpus (`doc6.txt`), where each line is a separate document.

## Tasks

1. **Bag of N-Grams** (uni- + bigrams) — show the model as a table and the vector for `graphic design`.
2. **TF-IDF** — show the model as a table and cluster the documents via hierarchical agglomerative clustering.
3. **FastText** — show vectors for `mixer`, `medical` and find their most similar words.

## Requirements

```
pip install scikit-learn nltk gensim pandas numpy
```

## Run

```
python lab2.py
```

Place `doc6.txt` in the same folder. On first run, NLTK downloads the English stopwords list.

## Pipeline

- **Preprocessing:** strip non-letter characters, lowercase, tokenize (WordPunctTokenizer), remove English stopwords.
- **Task 1:** `CountVectorizer(ngram_range=(1, 2))` → frequency matrix.
- **Task 2:** `TfidfVectorizer` → TF-IDF matrix → `AgglomerativeClustering(n_clusters=3)`.
- **Task 3:** `FastText` (Skip-Gram) → word vectors and `most_similar`.

## Notes

- Clustering splits the corpus into 3 themes: cooking, graphic design, medicine.
- FastText parameters are reduced (`vector_size=50`, `window=5`, `min_count=1`) to fit the small corpus.
