# 4.2 Bag of Words (BoW)

> **In one line:** The **Bag of Words (BoW)** model turns a document into a vector of word counts over a fixed vocabulary, ignoring grammar and word order.

## Simple idea

Cut a sentence into words and drop them into a bag. Shake the bag. You can still count how many of each word are inside, but you can no longer tell the order they came in.

## Key points

- Two parts: the **vocabulary** (every unique word in the dataset, one feature each) and the **document vector** (how often each vocabulary word appears in that document).
- Vector length = vocabulary size. Most entries are 0.
- **Count BoW** stores frequencies. **Binary BoW** stores only 1 (present) or 0 (absent).
- Clean the text first: lowercase, remove punctuation and extra spaces, often remove stop words (3.5).
- GfG's pipeline: `sent_tokenize` the text (needs `nltk.download('punkt_tab')`), clean each sentence with regex, count words in a dictionary, keep the top 10 with `heapq.nlargest`, then build a binary sentence-by-word matrix (shown as a heatmap and a word cloud).
- Used as features for text classification (spam, sentiment) and clustering, for example with Naive Bayes ([Chapter 6](../06-Machine-Learning-for-NLP/README.md)).

## Worked example (by hand)

Sentences: (1) "the cat sat on the mat", (2) "the dog sat on the log", (3) "the cat chased the dog".

Step 1, vocabulary (sorted, 8 words): cat, chased, dog, log, mat, on, sat, the.
Step 2, count each word in each sentence:

| Sentence | cat | chased | dog | log | mat | on | sat | the |
|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 0 | 0 | 0 | 1 | 1 | 1 | 2 |
| 2 | 0 | 0 | 1 | 1 | 0 | 1 | 1 | 2 |
| 3 | 1 | 1 | 1 | 0 | 0 | 0 | 0 | 2 |

Each row is a BoW vector. Sentence 1 = [1, 0, 0, 0, 1, 1, 1, 2].

## Code: CountVectorizer

```python
from sklearn.feature_extraction.text import CountVectorizer

docs = ["the cat sat on the mat", "the dog sat on the log",
        "the cat chased the dog"]
cv = CountVectorizer()
X = cv.fit_transform(docs)             # sparse matrix, 3 x 8
print(cv.get_feature_names_out())
# ['cat' 'chased' 'dog' 'log' 'mat' 'on' 'sat' 'the']
print(X.toarray())
# [[1 0 0 0 1 1 1 2]
#  [0 0 1 1 0 1 1 2]
#  [1 1 1 0 0 0 0 2]]
print(cv.transform(["the dog chased the cat"]).toarray())
# [[1 1 1 0 0 0 0 2]]   same vector as sentence 3
print(CountVectorizer(binary=True).fit_transform(docs).toarray()[0])
# [1 0 0 0 1 1 1 1]     binary: "the" is 1, not 2
```

The output matches the hand table. CountVectorizer lowercases, and its default pattern keeps only tokens of 2 or more characters, so "I" and "a" are dropped. `transform` ignores words it did not see during `fit`.

**Update:** older code calls `get_feature_names()`. It was removed in scikit-learn 1.2. Use `get_feature_names_out()`.

## Good and bad

- Good: simple, fast, and easy to read (each column is one word).
- **Order lost**: "the dog chased the cat" and "the cat chased the dog" get the same vector. N-grams (4.4) keep some order.
- **Sparse**: real vocabularies have tens of thousands of words, and each document uses only a few.
- **No meaning**: "good" and "great" are unrelated columns.
- Common words like "the" get the biggest counts. TF-IDF (4.3) fixes this.

## Remember for exams

- BoW = vocabulary + counts. Grammar and word order are thrown away.
- Count BoW counts how often. Binary BoW only marks present (1) or absent (0).
- `fit_transform` learns the vocabulary and counts. `transform` reuses that vocabulary on new text.

---

Source: [Bag of words (BoW) model in NLP](https://www.geeksforgeeks.org/nlp/bag-of-words-bow-model-in-nlp/)

Previous: [4.1 One-Hot Encoding](01-one-hot-encoding.md) | [Chapter 4 home](README.md) | Next: [4.3 TF-IDF](03-tf-idf.md)
