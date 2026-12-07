# 5.2 GloVe

> **In one line:** **GloVe** (Global Vectors for Word Representation) learns word vectors from a **co-occurrence matrix** that counts how often each pair of words appears near each other in the whole corpus.

## Simple idea

Word2Vec reads text through a small moving window, one piece at a time. GloVe first fills in one big table of "who sits next to whom, and how often" for the whole corpus. Then it learns vectors that explain that table, like a teacher who tallies which students always sit together and then draws a seating plan that keeps them close.

## Key points

- **Unsupervised** and **count-based**. It mixes **global statistics** (like LSA, 4.5) with **local context windows** (like Word2Vec, 5.1).
- Goal: the dot product of two word vectors should match how often the words co-occur (GfG: it approximates **Pointwise Mutual Information, PMI**). It captures meaning and grammar relations.
- Pre-trained GloVe vectors come from Stanford, for example trained on 6 billion tokens, in 50, 100, 200 and 300 dimensions.
- Like Word2Vec it is **static** (one vector per word), and an unseen word has no vector.

## How it works

1. Tokenize: "the peon is ringing the bell" -> the, peon, is, ringing, the, bell.
2. Build the vocabulary and count each word.
3. Build the **co-occurrence matrix**. Window = 2 (two words on each side), lowercased:

```text
          the  peon  is  ringing  bell
the        0    1     2     1      1
peon       1    0     1     1      0
is         2    1     0     1      0
ringing    1    1     1     0      1
bell       1    0     0     1      0
```

"the" and "is" are neighbours twice, "peon" and "bell" never. (GfG keeps "The" and "the" apart. Real GloVe also gives nearer neighbours more weight, 1 / distance.)

4. Train the vectors so their dot products fit these counts. The output is an **embedding matrix**: one dense vector per word.

## The objective in plain words

```text
J = sum over pairs (i, j) of  f(X_ij) x (w_i . w~_j + b_i + b~_j - log X_ij)^2
```

X_ij = how often word j appears near word i. w_i, w~_j = the word and context vectors. b_i, b~_j = bias numbers. f = a weight that is 0 when X_ij = 0 and stops growing for very frequent pairs.
In words: make "vector of i . vector of j" close to log(how often i and j meet). Pairs that never meet are skipped, and very common pairs (like "of the") cannot take over.

## Code: pre-trained GloVe with gensim

```python
import gensim.downloader as api

glove = api.load("glove-wiki-gigaword-50")   # downloads once, then cached
print(glove["king"].shape)                    # (50,)
print(glove.most_similar("frog", topn=3))
print(glove.most_similar(positive=["king", "woman"], negative=["man"], topn=1))
```

Not run for these notes (it downloads data). The analogy usually puts "queen" at the top.

GfG's way: download `glove.6B.zip` from Stanford, read `glove.6B.50d.txt` line by line (`word v1 ... v50`), and copy your vocabulary's vectors into an embedding matrix of shape (vocab size + 1, 50), with row 0 left as zeros for padding. It can start a Keras `Embedding` layer.

**Update:** GfG builds its vocabulary with `tensorflow.keras.preprocessing.text.Tokenizer`, which is not in Keras 3. Use `keras.layers.TextVectorization`. gensim can also read the raw GloVe file directly: `KeyedVectors.load_word2vec_format("glove.6B.50d.txt", no_header=True)`.

## Word2Vec vs GloVe

| | Word2Vec | GloVe |
|---|---|---|
| Kind | Predictive (small neural network) | Count-based (co-occurrence matrix) |
| Learns from | Local windows, one at a time | Global counts for the whole corpus |
| Training goal | Predict a word or its context | Fit dot products to log co-occurrence counts |
| From | Google | Stanford |
| Result | One static vector per word | One static vector per word |

## Remember for exams

- GloVe = global co-occurrence matrix + vectors whose dot product is close to the log co-occurrence count.
- Word2Vec is predictive and local. GloVe is count-based and global. Both are static and have no vector for unseen words.
- The weight f(X_ij) is 0 for pairs that never meet and is capped for very frequent pairs.

---

Source: [Glove Word Embedding in NLP](https://www.geeksforgeeks.org/nlp/glove-word-embedding-in-nlp/)

Previous: [5.1 Word Embeddings and Word2Vec](01-word-embeddings-and-word2vec.md) | [Chapter 5 home](README.md) | Next: [5.3 fastText](03-fasttext.md)
