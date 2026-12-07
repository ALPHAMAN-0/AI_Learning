# 2.4 TextBlob

> **In one line:** **TextBlob** is a beginner-friendly Python library, built on NLTK and Pattern, that gives sentiment scores, word and sentence tokens, POS tags and noun phrases through one simple `TextBlob` object.

## Simple idea

TextBlob is like a microwave with one-touch buttons. You put the text in, press `.sentiment` or `.words`, and get the result. You cannot tune much, but it is quick and easy.

## Key points

- Install: `pip install textblob`, then the data once: `python -m textblob.download_corpora` (GfG calls `download_corpora.download_all()` from Python, which does the same).
- Wrap any string: `blob = TextBlob(text)`. Everything is a property of `blob`.
- `.sentiment` returns `Sentiment(polarity, subjectivity)`.
- **Polarity** runs from **-1** (very negative) through **0** (neutral) to **+1** (very positive).
- **Subjectivity** runs from **0** (a fact) to **1** (an opinion).
- `.words` gives the words without punctuation. `.sentences` gives `Sentence` objects, and each has its own `.sentiment`.
- Also: `.tags` (POS tags) and `.noun_phrases`.

## Code: sentiment

```python
from textblob import TextBlob
for text in ["GFG is a good company and always value their employees.",
             "I hate bugs in my code.",
             "The sun rises in the east.",
             "I enjoy coding, but debugging can be frustrating."]:
    print(TextBlob(text).sentiment)
```

| Sentence | Polarity | Subjectivity | Meaning |
|---|---|---|---|
| GFG is a good company ... | 0.7 | 0.6 | Positive, fairly opinion-based |
| I hate bugs in my code. | -0.8 | 0.9 | Negative, strong opinion |
| The sun rises in the east. | 0.0 | 0.0 | Neutral fact |
| I enjoy coding, but debugging can be frustrating. | 0.0 | 0.7 | Mixed: the good and bad cancel, still an opinion |

The real print for the first one is `Sentiment(polarity=0.7, subjectivity=0.6000000000000001)`: a normal floating-point rounding effect.

## Code: tokenizing

```python
blob = TextBlob("Hello! I am learning NLP with TextBlob. It's a fun journey.")
print(blob.words)
# ['Hello', 'I', 'am', 'learning', 'NLP', 'with', 'TextBlob', 'It', "'s", 'a', 'fun', 'journey']
for s in blob.sentences:
    print(s, s.sentiment.polarity)
# Hello! 0.0
# I am learning NLP with TextBlob. 0.0
# It's a fun journey. 0.3
print(TextBlob("The new phone has a great camera.").noun_phrases)   # ['new phone', 'great camera']
```

`.words` drops punctuation ("!" and ".") but keeps the contraction piece "'s" as its own word. To remove stop words, filter `blob.words` with NLTK's `stopwords.words("english")` (3.5).

**Update:** TextBlob no longer translates or detects languages: the `translate()` and `detect_language()` methods are gone in current versions, although some GfG pages still list translation.

## Good for, not good for

- **Good for:** quick prototypes, teaching, a first look at reviews or feedback, simple tokenizing.
- **Not good for:** sarcasm and irony, mixed or context-heavy opinions, domain words (it uses a fixed, basic word list). "The movie was not good." scores -0.35: negation is handled only partly.

**Used later in:** compare it with rule-based VADER (9.7) and a trained RNN (9.8) for sentiment.

## Remember for exams

- Polarity: **-1 to +1**. Subjectivity: **0 to 1**. They are two different scales.
- High subjectivity means "opinion", not "positive".
- `.words` removes punctuation. `.sentences` splits into sentences, each with its own sentiment.

---

Source: [TextBlob.sentiment() method](https://www.geeksforgeeks.org/python/python-textblob-sentiment-method/), [Tokenize text using TextBlob](https://www.geeksforgeeks.org/machine-learning/python-tokenize-text-using-textblob/)

Previous: [2.3 spaCy](03-spacy.md) | [Chapter 2 home](README.md) | Next: [2.5 Gensim](05-gensim.md)
