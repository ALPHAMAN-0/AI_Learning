# 3.2 Text Normalization

> **In one line:** **Text normalization** turns raw text into one clean, consistent form, so that the same word is always written the same way.

## Simple idea

Before sorting letters, a post office makes every address look the same: same case, no extra spaces, standard short forms. Then "MAIN ST." and "main street" go to the same box. Normalization does this for the words in a text.

## Key points

- Goal: fewer **variants** of the same word. "Python", "PYTHON" and "python" become one token, so the vocabulary gets smaller.
- GfG's steps: **lowercasing** (`lower()`), **removing numbers** (`re.sub`), **removing punctuation** (3.6), **removing extra whitespace** (`strip()`) and **removing stop words** (3.5).
- Other common steps: **expanding contractions** ("don't" to "do not"), **removing accents** ("café" to "cafe") and **spelling correction** ("speling" to "spelling").
- **Stemming** (3.7) and **lemmatization** (3.8) are normalization too: they map "runs" and "running" to one base form.
- **Order matters.** Expand contractions before removing punctuation, or "don't" becomes "dont".
- Used before sentiment analysis, text classification, search engines, chatbots, text mining and machine translation.

## The GfG steps in code

```python
import re

s = "   Python 3.12 was released in 2023! It introduced many new features."
print(s.lower())
print(re.sub(r'\d+', '', s))       # remove numbers
print(re.sub(r'[^\w\s]', '', s))   # remove punctuation
print(s.strip())                   # remove spaces at both ends
```

```text
   python 3.12 was released in 2023! it introduced many new features.
   Python . was released in ! It introduced many new features.
   Python 312 was released in 2023 It introduced many new features
Python 3.12 was released in 2023! It introduced many new features.
```

Removing punctuation turned "3.12" into "312". Cleaning steps can change facts.

## A small pipeline

```python
import re, unicodedata

CONTRACTIONS = {"don't": "do not", "it's": "it is", "i'm": "i am", "can't": "cannot"}

def normalize(text):
    text = unicodedata.normalize('NFKD', text).encode('ascii', 'ignore').decode()
    text = text.lower()
    for short, full in CONTRACTIONS.items():
        text = text.replace(short, full)
    text = re.sub(r'\d+', '', text)          # numbers
    text = re.sub(r'[^\w\s]', '', text)      # punctuation
    return re.sub(r'\s+', ' ', text).strip() # many spaces -> one

print(normalize("  I'm LOVING the Café!!  It's open 24/7, don't miss it. "))
# i am loving the cafe it is open do not miss it
```

`NFKD` splits "é" into "e" plus an accent mark, and `encode('ascii', 'ignore')` drops the mark. `\s+` squeezes tabs, newlines and repeated spaces into one space.

For spelling, TextBlob (2.4) has a simple corrector:

```python
from textblob import TextBlob
print(TextBlob("I havv goood speling").correct())   # I have good spelling
```

It is slow on big data and can "fix" names and slang that were already right.

## Good and bad

- Good: consistent text, a smaller vocabulary, cleaner features and better accuracy downstream.
- Bad: it can throw away information. Numbers (prices, dates), punctuation ("!!" shows feeling), case ("US" the country vs "us") and stop words such as "not" can all matter.
- Different tasks need different steps. Domain text (medicine, law, tweets) often needs its own rules.

## Remember for exams

- Normalization makes text consistent and **reduces vocabulary size**.
- **Over-normalization** loses meaning: lowercasing "US" gives "us".
- Stemming and lemmatization are the normalization steps for word forms.

---

Source: [Normalizing Textual Data with Python](https://www.geeksforgeeks.org/python/normalizing-textual-data-with-python/)

Previous: [3.1 Regular Expressions for Text](01-regular-expressions.md) | [Chapter 3 home](README.md) | Next: [3.3 What Is Tokenization?](03-what-is-tokenization.md)
