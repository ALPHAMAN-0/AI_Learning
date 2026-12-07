# 4.1 One-Hot Encoding

> **In one line:** **One-hot encoding** turns each word (or category) into a vector of 0s with a single 1 at that word's own position in the vocabulary.

## Simple idea

Picture a long row of light switches, one switch per word in the dictionary. To show a word, you turn on its switch and leave all the others off. Every word gets its own switch, but the switches tell you nothing about what the words mean.

## Key points

- Models need numbers, so text must become vectors first. One-hot is the simplest way.
- Step 1, **vocabulary**: collect every unique word in the corpus and give each one an index.
- Step 2, **vector**: a word becomes a vector as long as the vocabulary, with 1 at its index and 0 everywhere else.
- A sentence becomes a matrix: one one-hot row per word.
- **No ordinal bias**: no word is "bigger" than another (unlike apple = 1, mango = 2, orange = 3).
- Used for class labels and categorical features in ML, and as the input step before an embedding layer.

## Example

GfG's corpus: "The quick brown fox jumps over the lazy dog", "The dog chased the fox", "The fox is quick and smart". After lowercasing, the sorted vocabulary has **12** words, so every vector has length 12.

```python
import numpy as np

corpus = ["The quick brown fox jumps over the lazy dog",
          "The dog chased the fox", "The fox is quick and smart"]
tokens = [s.lower().split() for s in corpus]
vocab = sorted({w for sent in tokens for w in sent})
word_to_index = {w: i for i, w in enumerate(vocab)}
# vocab: and brown chased dog fox is jumps lazy over quick smart the

def one_hot(word):
    vec = np.zeros(len(vocab), dtype=int)
    vec[word_to_index[word]] = 1
    return vec

for w in tokens[1]:                       # "the dog chased the fox"
    print(f"{w:6}", one_hot(w))
```

```text
the    [0 0 0 0 0 0 0 0 0 0 0 1]
dog    [0 0 0 1 0 0 0 0 0 0 0 0]
chased [0 0 1 0 0 0 0 0 0 0 0 0]
the    [0 0 0 0 0 0 0 0 0 0 0 1]
fox    [0 0 0 0 1 0 0 0 0 0 0 0]
```

## Problems

- **Sparse and huge**: 50,000 words give vectors of length 50,000 with a single 1. Memory and cost grow with the vocabulary.
- **No meaning**: the dot product of two different one-hot vectors is always 0 (`one_hot("dog") @ one_hot("fox")` gives 0). "dog" is as far from "fox" as from "smart".
- A word that is not in the vocabulary has no vector at all.

| | One-hot | Word embeddings ([Chapter 5](../05-Word-and-Document-Embeddings/README.md)) |
|---|---|---|
| Vector | Binary, sparse | Real numbers, dense |
| Length | Vocabulary size | Fixed and small (50 to 300) |
| Meaning | Not captured | Similar words get similar vectors |

## One-hot for categories (ML)

In tabular data, each category gets its own 0/1 column:

```python
from sklearn.preprocessing import OneHotEncoder

fruits = [["apple"], ["mango"], ["apple"], ["orange"]]
enc = OneHotEncoder(sparse_output=False)
print(enc.fit_transform(fruits))     # rows: [1. 0. 0.] [0. 1. 0.] [1. 0. 0.] [0. 0. 1.]
print(enc.get_feature_names_out(["fruit"]))
# ['fruit_apple' 'fruit_mango' 'fruit_orange']
```

pandas `pd.get_dummies(df, columns=[...], drop_first=True)` does the same. `drop_first=True` removes one redundant column.

**Update:** older code writes `OneHotEncoder(sparse=False)`. scikit-learn 1.2 renamed it to `sparse_output`, and the old name is gone.

## Remember for exams

- Vector length = vocabulary size, with exactly one 1.
- Any two different one-hot vectors are orthogonal: dot product 0, cosine similarity 0. So one-hot cannot show that two words are similar.
- One-hot encodes one word. Bag of Words (4.2) encodes a whole document by adding up its words.

---

Source: [One-Hot Encoding in NLP](https://www.geeksforgeeks.org/nlp/one-hot-encoding-in-nlp/), [One Hot Encoding in Machine Learning](https://www.geeksforgeeks.org/machine-learning/ml-one-hot-encoding/)

[Chapter 4 home](README.md) | Next: [4.2 Bag of Words (BoW)](02-bag-of-words.md)
