# 3.5 Stop Word Removal

> **In one line:** **Stop words** are very common words such as "the", "is", "and" and "of". **Stop word removal** drops them so that a model can focus on the words that carry meaning.

## Simple idea

When people sent paid telegrams, they skipped the little words: "Arrive Monday, need money". The message still made sense and cost less. Stop word removal does the same, but it can also cut a word you needed.

## Key points

- Stop words are **high-frequency, low-information** words. They appear in almost every document, so they help little to tell documents apart.
- NLTK has stop word lists for more than 30 languages (`stopwords.fileids()`). The English list has **198** words in the current data (`len(stopwords.words('english'))`). The count can change between data versions.
- The list is lowercase. Lowercase the text first, and turn the list into a `set` for fast lookups.
- spaCy has its own, bigger English list (326 words in spaCy 3.8) and a flag on every token: `token.is_stop`.
- Removing stop words shrinks the data and speeds up search, Bag of Words, TF-IDF (Chapter 4) and topic models.
- It is **task-dependent** (GfG). Keep stop words for sentiment analysis, translation, question answering, language models and any task that needs grammar. Transformer models (Chapter 8) usually read the full text.

## Code (GfG example)

```python
import nltk
nltk.download('stopwords'); nltk.download('punkt_tab')
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

stop_words = set(stopwords.words('english'))
print(len(stop_words))                      # 198

text = "This is a simple example showing how stop word removal works."
tokens = word_tokenize(text.lower())
print([w for w in tokens if w not in stop_words])
# ['simple', 'example', 'showing', 'stop', 'word', 'removal', 'works', '.']
```

The full stop stays, because stop word lists do not contain punctuation (see 3.6).

**Update:** GfG also downloads `punkt`. NLTK 3.10 needs only `punkt_tab` for tokenizing.

## When removal hurts: negations

```python
review = "The movie was not good at all."
print([w for w in word_tokenize(review.lower()) if w not in stop_words])
# ['movie', 'good', '.']

stop_words -= {'not', 'no', 'nor'}          # keep the negations
print([w for w in word_tokenize(review.lower()) if w not in stop_words])
# ['movie', 'not', 'good', '.']
```

"not good" became "good", so a sentiment model would read the review as positive. The NLTK list contains "not", "no", "nor" and contractions such as "don't" and "isn't". For sentiment work, take the negations out of the set first.

A second trap: `word_tokenize` splits "don't" into `do` + `n't`. The list has "don't" but not "n't", so `n't` survives while `do` is removed.

## Good and bad

| Good | Bad |
|---|---|
| Fewer tokens, faster training and search | Can flip meaning ("not good") |
| Keywords stand out in BoW and TF-IDF | Breaks phrases ("to be or not to be" loses every word) |
| Smaller vocabulary | Not every list fits every domain |

## Remember for exams

- Stop words are frequent, low-meaning words. NLTK's English list has 198 lowercase words in the current data.
- Remove them for search, BoW, TF-IDF and topic models. Keep them for sentiment, translation and question answering.
- Removing "not" can turn a negative review into a positive one.

---

Source: [Removing stop words with NLTK in Python](https://www.geeksforgeeks.org/nlp/removing-stop-words-nltk-python/)

Previous: [3.4 Sentence and Word Tokenization in Practice](04-sentence-and-word-tokenization.md) | [Chapter 3 home](README.md) | Next: [3.6 Punctuation Removal](06-punctuation-removal.md)
