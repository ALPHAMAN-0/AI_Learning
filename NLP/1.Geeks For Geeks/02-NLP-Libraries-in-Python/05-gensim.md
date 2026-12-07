# 2.5 Gensim

> **In one line:** **Gensim** is an open-source Python library for **topic modelling**, **document similarity** and **word embeddings**, built to stream large text collections with little memory.

## Simple idea

Imagine sorting newspapers by subject only by noticing which words keep showing up together: "bat, score, game" or "car, drive, road". Gensim does this with numbers.

## Key points

- Install: `pip install gensim`. Check it with `print(gensim.__version__)`.
- **Corpus** = a collection of documents. **Vector** = text as numbers. **Model** = an algorithm that learns from the corpus.
- **Topic** = a group of words that often appear together. **Topic modelling** finds hidden topics without labels (unsupervised).
- Gensim **streams** data: a corpus can be any iterable, so it need not fit in memory.
- Main models: `TfidfModel`, `Word2Vec`, `Doc2Vec`, `FastText`, `LdaModel`, `LsiModel`, and `Phrases` for bigrams ("new_york").

## Code: Dictionary, BoW, TF-IDF and similarity

```python
from gensim import corpora, models, similarities
from gensim.utils import simple_preprocess

docs = ["The cat sat on the mat.", "The dog sat on the log.", "Cats and dogs are pets."]
texts = [simple_preprocess(d) for d in docs]        # lowercase word lists
dictionary = corpora.Dictionary(texts)              # word <-> id: {'cat': 0, 'mat': 1, ...}
bow = [dictionary.doc2bow(t) for t in texts]        # (id, count) pairs
print(bow[0])                                       # [(0, 1), (1, 1), (2, 1), (3, 1), (4, 2)]
tfidf = models.TfidfModel(bow)                      # learns idf from the corpus
print([(dictionary[i], round(float(w), 3)) for i, w in tfidf[bow[0]]])
# [('cat', 0.596), ('mat', 0.596), ('on', 0.22), ('sat', 0.22), ('the', 0.44)]
index = similarities.MatrixSimilarity(tfidf[bow], num_features=len(dictionary))
query = tfidf[dictionary.doc2bow(simple_preprocess("a cat on a mat"))]
print(index[query].round(3))                        # [0.871 0.056 0.   ]
```

`simple_preprocess` lowercases and drops punctuation and one-letter words ("a"). `doc2bow` gives the Bag of Words (4.2). The query is closest to document 0. Document 2 scores 0: "cat" and "cats" stay different until you lemmatize (3.8).

## Worked numbers (gensim's TF-IDF)

```text
weight = tf x log2(N / df), then each document vector is scaled to length 1
N = 3.  "cat": df = 1, idf = log2(3/1) = 1.585.  "the": df = 2, idf = log2(3/2) = 0.585, tf = 2 -> 1.170
Doc 0 raw: cat 1.585, mat 1.585, on 0.585, sat 0.585, the 1.170
Length = sqrt(1.585^2 + 1.585^2 + 0.585^2 + 0.585^2 + 1.170^2) = sqrt(7.077) = 2.660
cat = 1.585 / 2.660 = 0.596      the = 1.170 / 2.660 = 0.440
```

tf = count in the document, df = number of documents with the word. scikit-learn uses another idf formula, so its numbers differ (4.3).

## Code: Word2Vec, LDA and LSI at a glance

```python
from gensim.models import Word2Vec, LdaModel, LsiModel
sentences = [["i", "love", "nlp"], ["i", "love", "python"],
             ["nlp", "uses", "python"], ["python", "is", "fun"]]
w2v = Word2Vec(sentences, vector_size=10, window=2, min_count=1, sg=0, epochs=50)
print(w2v.wv["nlp"].shape)        # (10,): one vector of 10 numbers per word
print(w2v.wv.index_to_key)        # ['python', 'nlp', 'love', 'i', 'fun', 'is', 'uses']

lda = LdaModel(corpus=bow, id2word=dictionary, num_topics=2, passes=10, random_state=1)
print(lda.print_topics(num_words=3))
# [(0, '0.250*"the" + 0.139*"sat" + 0.139*"on"'), (1, '0.135*"cats" + 0.135*"and" + 0.135*"pets"')]
lsi = LsiModel(corpus=bow, id2word=dictionary, num_topics=2)   # same inputs, SVD inside
```

A topic is a weighted list of words. "the" tops topic 0, so remove stop words first (3.5). `w2v.wv.most_similar("nlp")` lists the closest words, but toy data gives noise. More in LSA (4.5), LDA (4.6), Word2Vec (5.1) and Doc2Vec (5.5).

**Pre-trained vectors:** `import gensim.downloader as api`, then `kv = api.load("glove-wiki-gigaword-50")` downloads once and returns `KeyedVectors`, so call `kv.most_similar("king")` directly. `api.info()` lists the choices.

**Update:** gensim 4 renamed `size` to `vector_size`, `iter` to `epochs`, and `model.wv.vocab` to `model.wv.index_to_key`. GfG's `gensim.summarization` (`summarize`, `keywords`) and `gensim.utils.lemmatize` were **removed in gensim 4.0**: summarize with Sumy (11.2) or Hugging Face (11.1), lemmatize with NLTK or spaCy. `KeyedVectors` has no `.wv`: write `kv.doesnt_match(...)`, not GfG's `kv.wv.doesnt_match(...)`.

## Good for, not good for

- **Good for:** topic models, document similarity and search, word vectors, big corpora.
- **Not good for:** tokenizing, tagging or parsing (use NLTK or spaCy), or transformer models (2.6).

**Used later in:** LDA (4.6), Word2Vec (5.1), fastText (5.3), Doc2Vec (5.5).

## Remember for exams

- Order: `simple_preprocess`, `Dictionary`, `doc2bow`, `TfidfModel`, then a similarity index or a topic model.
- Word vectors live in `model.wv`. Gensim 4 names: `vector_size`, `epochs`, `index_to_key`.
- `gensim.summarization` is gone since gensim 4.0.

---

Source: [NLP Gensim Tutorial](https://www.geeksforgeeks.org/nlp/nlp-gensim-tutorial/)

Previous: [2.4 TextBlob](04-textblob.md) | [Chapter 2 home](README.md) | Next: [2.6 Hugging Face Transformers](06-hugging-face-transformers.md)
