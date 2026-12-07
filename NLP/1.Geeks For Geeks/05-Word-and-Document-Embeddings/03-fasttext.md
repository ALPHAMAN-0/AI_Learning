# 5.3 fastText

> **In one line:** **fastText**, from Facebook AI Research (FAIR), builds a word's vector from the vectors of its **character n-grams** (subwords), so even a word it never saw gets a vector.

## Simple idea

When you meet a new word like "unfriendliness", you guess its meaning from its pieces: "un", "friend", "ness". fastText does the same. It learns vectors for word pieces, so rare, new and misspelled words still get a sensible vector.

## Key points

- Each word is split into **character n-grams**. `<` and `>` mark the start and end of the word. gensim uses lengths 3 to 6 by default (`min_n=3, max_n=6`).
- It learns vectors for whole words and for their n-grams, and combines them into the final word vector.
- **Out-of-vocabulary (OOV) words**: an unseen word still has n-grams, so its vector is built from them (in gensim, the average of its n-gram vectors). Word2Vec and GloVe cannot do this.
- It handles **misspellings** and word forms ("computre", "computers"), and works well for **morphologically rich** languages, where one root has many forms.
- Trains with **CBOW** (faster, good for big data) or **skip-gram** (better for small data and rare words), like Word2Vec (5.1).
- Cost: more memory, because n-gram vectors are stored too (gensim hashes them into `bucket=2000000` slots).

## Example: n-grams of "where"

```text
"where" -> <where>
n = 3:  <wh, whe, her, ere, re>        plus the whole word <where>
```

The piece "her" inside "where" is different from the word `<her>`, thanks to the boundary marks. With lengths 3 to 6, "where" has 14 n-grams.

## Code: gensim FastText (GfG's settings)

```python
from gensim.models import FastText
from gensim.test.utils import common_texts   # 9 tiny tokenized sentences

model = FastText(sentences=common_texts, vector_size=100, window=5,
                 min_count=1, workers=4, sg=1)
print(model.wv["computer"].shape)                     # (100,)
print("computers" in model.wv.key_to_index)           # False: never seen
print(model.wv["computers"].shape)                    # (100,) anyway
print(model.wv.similarity("computer", "computers"))   # 0.754
print(model.wv.similarity("computer", "computre"))    # 0.446 (a typo)
print(model.wv.similarity("computer", "tree"))        # -0.012
print(model.wv.most_similar("computer", topn=2))
# [('user', 0.1566...), ('response', 0.1238...)]
```

"computers" was never in the training data, and "computre" is a typo, yet both get a 100-number vector close to "computer". They share n-grams like `<co`, `com`, `omp`, `mpu`, `put`. Word2Vec would raise a `KeyError` here. "tree" shares no n-gram and is far away.

The `most_similar` scores are tiny (about 0.16), and they match GfG's output. Nine short sentences are far too little data for meaningful neighbours.

## fastText vs Word2Vec

| | Word2Vec | fastText |
|---|---|---|
| Unit | Whole word | Word + character n-grams |
| Unseen or misspelled word | No vector (`KeyError`) | Vector from its n-grams |
| Rare words, rich morphology | Weak | Strong |
| Memory | Smaller | Larger (n-gram table) |

## Remember for exams

- fastText = Word2Vec-style training on subwords: a word vector comes from its character n-grams (3 to 6 characters, with `<` and `>` boundary marks).
- Its big win is vectors for OOV words and misspellings.
- It is still **static**: a word form has one vector in every sentence (contextual models are next, 5.4).

---

Source: [Word Embeddings Using FastText](https://www.geeksforgeeks.org/nlp/word-embeddings-using-fasttext/)

Previous: [5.2 GloVe](02-glove.md) | [Chapter 5 home](README.md) | Next: [5.4 ELMo: Contextual Embeddings](04-elmo.md)
