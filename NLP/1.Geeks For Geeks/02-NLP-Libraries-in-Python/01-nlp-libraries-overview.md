# 2.1 NLP Libraries: An Overview

> **In one line:** An **NLP library** is a ready-made Python package with tested tools for language tasks such as tokenization, tagging, sentiment analysis, topic modelling and embeddings.

## Simple idea

A carpenter does not make his own hammer and saw. He picks the right tool from his toolbox. NLP libraries are our tools: each one is good at some jobs, so we choose by the job.

## Key points

- GfG lists 15 libraries. This chapter teaches the five used most in these notes: **NLTK** (2.2), **spaCy** (2.3), **TextBlob** (2.4), **Gensim** (2.5) and **Hugging Face Transformers** (2.6).
- **Rule-based** tools (regex, VADER) need no training. **Model-based** tools (spaCy, Stanza, Flair, Transformers) ship pre-trained models, often as a separate one-time download.
- Some suit **learning and research** (NLTK, PyNLPl), some **fast production** (spaCy), some **deep learning** (Transformers, KerasNLP, PyTorch-NLP, Flair).

## The libraries GfG lists

| Library | Good at | Note | In these notes |
|---|---|---|---|
| `re` (regex) | Finding and cleaning patterns: emails, dates, phone numbers | Built into Python | 3.1 |
| **NLTK** | Tokens, stems, lemmas, POS tags, NER, corpora | Teaching and research | 2.2, [Chapter 3](../03-Text-Preprocessing/README.md) |
| **spaCy** | Fast pipelines: tokens, POS, parsing, NER | Built for production | 2.3, 10.2 |
| **TextBlob** | Easy sentiment and tokenization | Built on NLTK and Pattern | 2.4 |
| Textacy | Cleaning, feature extraction, topic modelling | Built on spaCy | GfG only |
| **VADER** | Sentiment of social media text, emojis, slang | Rule-based lexicon | 9.7 |
| **Gensim** | Topic models, Word2Vec, Doc2Vec, similarity | Streams large corpora | 2.5, [Chapter 5](../05-Word-and-Document-Embeddings/README.md) |
| KerasNLP | Pre-trained transformer models in Keras | Now called KerasHub | GfG only |
| Stanza | Stanford's neural pipeline: tokens, POS, parsing, NER | Built on PyTorch | GfG only |
| PyTorch-NLP | Text encoders, datasets, utilities | For PyTorch models | GfG only |
| PyNLPl | Corpus processing, linguistic analysis | Research use | GfG only |
| **Transformers** | Pre-trained BERT, GPT, T5 and more | Hugging Face, PyTorch | 2.6, [Chapter 8](../08-Pre-Trained-Language-Models/README.md) |
| Flair | NER and text classification | Deep learning embeddings | GfG only |
| FastText | Fast text classification, subword word vectors | From Facebook AI | 5.3 |
| Polyglot | Language detection, tokenization, sentiment | GfG: over 130 languages | GfG only |

## Install and a first try

```bash
pip install nltk spacy textblob gensim vaderSentiment transformers torch
python -m spacy download en_core_web_sm     # spaCy's small English model
python -m textblob.download_corpora         # data that TextBlob needs
```

```python
import re
from gensim.utils import simple_preprocess
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

text = "Contact us at support@gmail.com or call 9876543210"
print(re.findall(r"\S+@\S+", text), re.findall(r"\d{10}", text))
# ['support@gmail.com'] ['9876543210']
print(simple_preprocess("Gensim is useful for topic modeling and NLP."))
# ['gensim', 'is', 'useful', 'for', 'topic', 'modeling', 'and', 'nlp']
print(SentimentIntensityAnalyzer().polarity_scores("This movie was amazing!"))
# {'neg': 0.0, 'neu': 0.423, 'pos': 0.577, 'compound': 0.6239}
```

**Update:** KerasNLP is continued under the name **KerasHub** (`keras_hub`). TextBlob has no translation any more (`translate()` was removed), although GfG lists it. GfG's "FastText" example really uses Gensim's `FastText` class (5.3), not Facebook's own `fasttext` package.

## How to choose

- Learning each step by hand: **NLTK**.
- Fast POS tags, parsing and NER in a real app: **spaCy**.
- Quick sentiment: **TextBlob**, or **VADER** for social media.
- Topics, document similarity, word vectors: **Gensim**.
- Best accuracy with pre-trained deep models: **Transformers**.

## Remember for exams

- NLTK = teaching and research. spaCy = production speed. Transformers = pre-trained transformer models.
- VADER = rule-based sentiment for social media. Gensim = topic models and embeddings.
- Textacy is built on spaCy. TextBlob is built on NLTK and Pattern.

---

Source: [NLP Libraries in Python](https://www.geeksforgeeks.org/nlp/nlp-libraries-in-python/)

[Chapter 2 home](README.md) | Next: [2.2 NLTK](02-nltk.md)
