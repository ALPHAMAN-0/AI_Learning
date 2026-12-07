# 5.1 Word Embeddings and Word2Vec

> **In one line:** A **word embedding** is a short, dense vector of real numbers for a word, and **Word2Vec** learns these vectors from the words that appear nearby, so words with similar meanings get similar vectors.

## Simple idea

You can guess a lot about people from the friends they keep. Word2Vec does the same with words: "coffee" and "tea" both keep company with "cup", "drink" and "hot", so they get similar vectors.

## Key points

- It fixes the problems of one-hot vectors (4.1): vectors are short (often 50 to 300 numbers), dense, and similar words sit close together.
- Word2Vec was developed at Google. It is a shallow neural network with one hidden layer, and the learned hidden-layer weights are the word vectors.
- Two architectures: **CBOW** and **skip-gram**.
- **Window**: how many words on each side count as context. With window = 2, the context of "sat" in "the cat sat on the mat" is the, cat, on, the.
- **Negative sampling**: checking the right word against the whole vocabulary is slow. Instead, for each real (word, context) pair the model draws a few random "negative" words (gensim default `negative=5`). It learns to say "yes" to the real pair and "no" to the fakes.
- Closeness is measured with **cosine similarity**, from -1 (opposite) to 1 (same direction).
- Uses: text classification, NER, search, machine translation, question answering.

## CBOW vs skip-gram

| | CBOW | Skip-gram |
|---|---|---|
| Predicts | The center word from its context | The context words from the center word |
| Example | the, cat, on, the -> "sat" | "sat" -> the, cat, on, the |
| Speed | Faster | Slower |
| Best for | Frequent words, big data | Rare words, smaller data |
| gensim | `sg=0` (default) | `sg=1` |

## Worked example: cosine and analogies

```text
cos(A, B) = (A . B) / (|A| x |B|)
A = [1, 2, 0], B = [2, 3, 1]
A . B = 2 + 6 + 0 = 8,  |A| = sqrt(5) = 2.236,  |B| = sqrt(14) = 3.742
cos = 8 / (2.236 x 3.742) = 8 / 8.367 = 0.956   (very similar)
```

Toy 2-number vectors, [royal, male]: king = [0.9, 0.9], man = [0.1, 0.9], woman = [0.1, 0.1], queen = [0.9, 0.1].
king - man + woman = [0.9 - 0.1 + 0.1, 0.9 - 0.9 + 0.1] = [0.9, 0.1] = queen.
Real embeddings learn such directions by themselves from huge text, and the answer lands near "queen".

## Code: gensim 4

```python
from gensim.models import Word2Vec

sentences = [["the", "king", "rules", "the", "kingdom"],
             ["the", "queen", "rules", "the", "kingdom"],
             ["the", "man", "walks", "in", "the", "city"],
             ["the", "woman", "walks", "in", "the", "city"]]
model = Word2Vec(sentences, vector_size=50, window=2, min_count=1,
                 sg=0, epochs=50)              # sg=1 for skip-gram
print(model.wv["king"].shape)                  # (50,)
print(len(model.wv))                           # 10 words
print(model.wv.similarity("king", "queen"))    # noisy, see below
print(model.wv.most_similar(positive=["king", "woman"],
                            negative=["man"], topn=1))
```

**Tiny corpus, noisy results.** Word2Vec needs millions of words. Here king vs queen came out about **-0.26** in our run, and the analogy returned "rules", not "queen". For real results, use a big corpus or pre-trained vectors (5.2).

GfG trains on an *Alice in Wonderland* text: `sent_tokenize` + `word_tokenize` + lowercase, then a CBOW model and a skip-gram model (`vector_size=100, window=5, min_count=1`), and compares `wv.similarity('alice', 'wonderland')` with `('alice', 'machines')`.

**Update:** gensim 4 renamed `size` to `vector_size` and `iter` to `epochs` (GfG's text still says "size"). `model.wv.vocab` is gone: use `model.wv.key_to_index` or `model.wv.index_to_key`. NLTK now needs `punkt_tab`, not `punkt`. The default `min_count=5` drops rare words, so tiny corpora need `min_count=1`.

## Remember for exams

- CBOW: context -> word (faster). Skip-gram: word -> context (better for rare words).
- Negative sampling replaces a huge softmax over the vocabulary with a few yes/no checks.
- Word2Vec is **static**: "bank" has one vector in every sentence, and an unseen word raises a `KeyError` (fastText, 5.3, fixes the second problem).

---

Source: [Word Embedding using Word2Vec](https://www.geeksforgeeks.org/python/python-word-embedding-using-word2vec/)

[Chapter 5 home](README.md) | Next: [5.2 GloVe](02-glove.md)
