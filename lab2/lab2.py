import re
import numpy as np
import pandas as pd
import nltk
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.cluster import AgglomerativeClustering
from gensim.models.fasttext import FastText

nltk.download('stopwords')

# Read corpus from file
with open('doc6.txt', 'r', encoding='utf-8') as f:
    corpus = [line.strip() for line in f if line.strip()]

# ---------------- Preprocessing ----------------
wpt = nltk.WordPunctTokenizer()
stop_words = nltk.corpus.stopwords.words('english')

def preproc_doc(doc):
    doc = re.sub(r'[^a-zA-Z\s]', '', doc, flags=re.I | re.A)
    doc = doc.lower().strip()
    tokens = wpt.tokenize(doc)
    return ' '.join([t for t in tokens if t not in stop_words])

p_corpus = [preproc_doc(d) for d in corpus]

# ---------------- Task 1: Bag of N-Grams (uni- + bigrams) ----------------
bv = CountVectorizer(ngram_range=(1, 2))
bv_matrix = bv.fit_transform(p_corpus).toarray()
bv_df = pd.DataFrame(bv_matrix, columns=bv.get_feature_names_out())
print("Bag of N-Grams (1,2):")
print(bv_df)

print("\nVector for 'graphic design':")
print(bv_df['graphic design'].values)

# ---------------- Task 2: TF-IDF + agglomerative clustering ----------------
tv = TfidfVectorizer(min_df=0., max_df=1., norm='l2', use_idf=True, smooth_idf=True)
tv_matrix = tv.fit_transform(p_corpus).toarray()
tv_df = pd.DataFrame(np.round(tv_matrix, 3), columns=tv.get_feature_names_out())
print("\nTF-IDF model:")
print(tv_df)

# Hierarchical agglomerative clustering
ag = AgglomerativeClustering(n_clusters=3, metric='euclidean', linkage='ward')
ag.fit(tv_matrix)

print("\nClustering result (Document -> Cluster):")
print(pd.DataFrame({'Document': range(len(corpus)), 'Cluster': ag.labels_}))

# ---------------- Task 3: FastText ----------------
tokenized_corpus = [wpt.tokenize(doc) for doc in p_corpus]
ft_model = FastText(tokenized_corpus, vector_size=50, window=5,
                    min_count=1, sample=1e-3, sg=1, epochs=50)

# Word vectors
for word in ['mixer', 'medical']:
    print(f"\nVector for '{word}':")
    print(np.round(ft_model.wv[word], 3))

# Similar words
print("\nSimilar words:")
for term in ['mixer', 'medical']:
    sims = [item[0] for item in ft_model.wv.most_similar([term], topn=5)]
    print(f"{term}: {sims}")