# Lab 4 — Topic Modeling and Bigram Collocations

Latent Semantic Indexing (LSI) for topic modeling with scikit-learn, plus bigram collocation extraction from NLTK's gutenberg corpus.

## Tasks

1. **LSI topic modeling** on `documents1.csv` (1112 news articles, 5 classes):
   - Print terms describing each of the 10 topics
   - Print top documents contributing to each topic
   - Print top topics for 4 random documents
2. **Bigram collocations** from `austen-sense.txt`:
   - Top 10 bigrams by raw frequency
   - Top 10 bigrams by PMI (pointwise mutual information)

## Run

```bash
pip install nltk scikit-learn pandas numpy
python3 lab4.py
```

NLTK resources (`stopwords`, `gutenberg`, `punkt`, `punkt_tab`) are downloaded on first run.

## Files

- `lab4.py` — main script
- `documents1.csv` — input corpus
- `report.docx` — lab report template
