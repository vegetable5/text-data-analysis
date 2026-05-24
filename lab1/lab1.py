import re
import nltk
from nltk.tokenize import word_tokenize, sent_tokenize, regexp_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')

# Read text from file
with open("text6.txt", "r", encoding="utf-8") as f:
    text = f.read()

print("Original text:")
print(text)

# ---------------- Task 2: phone numbers ----------------
phone_pattern = re.compile(r'\+?\(?\d{2,3}\)?-\d{2,3}-\d{2,3}(?:-\d{2})?')

phones = phone_pattern.findall(text)
print("\nPhone numbers found:", phones)


def mask_phone(match):
    phone = match.group()
    digits = [i for i, ch in enumerate(phone) if ch.isdigit()]
    last = digits[-1]
    return ''.join('*' if (i in digits and i != last) else ch
                   for i, ch in enumerate(phone))


masked_text = phone_pattern.sub(mask_phone, text)
print("\nText with masked phones:")
print(masked_text)

# ---------------- Task 3a: tokenization without phones ----------------
text_no_phones = phone_pattern.sub('', text)
tokens = word_tokenize(text_no_phones)
print("\nTokens:", tokens)

# ---------------- Task 3b: word count (no punctuation) ----------------
words = [t for t in tokens if t.isalnum()]
print("\nWord count:", len(words))

# ---------------- Task 3c: remove stopwords ----------------
stoplist = stopwords.words('english')
clean_words = [w for w in words if w.lower() not in stoplist]
print("\nWords without stopwords:", clean_words)
print("Count:", len(clean_words))

# ---------------- Task 3d: stem the penultimate sentence ----------------
sentences = sent_tokenize(text)
penultimate = sentences[-2]
print("\nPenultimate sentence:", penultimate)

pen_tokens = regexp_tokenize(penultimate, pattern=r'\w+')

pst = PorterStemmer()
stemmed = [pst.stem(t) for t in pen_tokens]

print("\nStemming result:")
for original, stem in zip(pen_tokens, stemmed):
    print(f"  {original} -> {stem}")
