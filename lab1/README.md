# Lab 1 — Text Processing in Python

Working with text data using regular expressions and the NLTK library.

## Tasks

1. String methods and regular expressions in Python.
2. Find all phone numbers and mask every digit except the last one.
3. On the original text:
   - tokenize words (after removing phone numbers);
   - count words (excluding punctuation and special characters);
   - remove stopwords;
   - stem the words of the penultimate sentence.

## Requirements

- Python 3.x
- NLTK

```bash
pip install nltk
```

NLTK data (`punkt`, `punkt_tab`, `stopwords`) is downloaded automatically on the first run.

## Usage

Place `text6.txt` in the same folder, then run:

```bash
python lab1.py
```

## Output

- list of phone numbers found and the text with masked numbers;
- word tokens and total word count;
- words after stopword removal;
- stemming result (Porter stemmer) for the penultimate sentence.
