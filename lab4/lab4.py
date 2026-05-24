import re
import numpy as np
import pandas as pd
import nltk
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import TruncatedSVD
from nltk.corpus import gutenberg
from nltk.collocations import BigramCollocationFinder, BigramAssocMeasures

nltk.download('stopwords')
nltk.download('gutenberg')
nltk.download('punkt')
nltk.download('punkt_tab')

# Load dataset
data_df = pd.read_csv('documents1.csv').dropna(subset=['Text'])
print(data_df['Label'].value_counts())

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
p_corpus = preproc_corpus(data_df['Text'])

# Vectorization
cv = CountVectorizer(min_df=10, max_df=0.6)
cv_features = cv.fit_transform(p_corpus)
vocabulary = cv.get_feature_names_out()

# LSI
Total_topics = 10
lsi_model = TruncatedSVD(n_components=Total_topics, n_iter=500, random_state=0)
document_topics = lsi_model.fit_transform(cv_features)

# Terms per topic
top_terms = 20
topic_terms = lsi_model.components_
topic_key_term_idxs = np.argsort(-np.absolute(topic_terms), axis=1)[:, :top_terms]
topic_keyterms = vocabulary[topic_key_term_idxs]
topics = [', '.join(topic) for topic in topic_keyterms]
print('\nTerms per topic:')
for i, t in enumerate(topics):
    print('Topic', i+1, t)

# Top documents per topic
print('\nTop documents per topic:')
for n in range(Total_topics):
    doc_idxs = np.argsort(-np.absolute(document_topics[:, n]))[:3]
    print('\nTopic', n+1)
    for i in doc_idxs:
        print(' ', i, round(document_topics[i, n], 3), data_df['Text'].iloc[i][:120])

# Top topics for 4 random documents
np.random.seed(0)
sample_idxs = np.random.choice(len(p_corpus), 4, replace=False)
print('\nTop topics for random documents:')
for i in sample_idxs:
    print('\nDoc', i, data_df['Text'].iloc[i][:120])
    topic_order = np.argsort(-np.absolute(document_topics[i]))[:3]
    for t in topic_order:
        print(' ', 'Topic', t+1, round(document_topics[i, t], 3), topics[t][:70])

# Bigrams from austen-sense.txt
austen = gutenberg.sents('austen-sense.txt')
sense = [' '.join(sent) for sent in austen]
sense = filter(None, preproc_corpus(sense))
sense = [tok_sent.split() for tok_sent in sense if len(tok_sent.split()) > 2]
finder = BigramCollocationFinder.from_documents(sense)
bigram_measures = BigramAssocMeasures()

print('\nTop bigrams by frequency:')
print(finder.nbest(bigram_measures.raw_freq, 10))

print('\nTop bigrams by PMI:')
print(finder.nbest(bigram_measures.pmi, 10))