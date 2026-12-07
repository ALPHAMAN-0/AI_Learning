# 4.5 Latent Semantic Analysis (LSA)

> **In one line:** **Latent Semantic Analysis (LSA)** builds a term-document matrix and shrinks it with **Singular Value Decomposition (SVD)** into k hidden topics, so that words and documents with related meaning end up close together.

## Simple idea

A librarian sees that readers who borrow books about "cars" also borrow books about "automobiles", and the two kinds of books sit near the same shelves. Without a dictionary, she learns that the two words mean almost the same thing. LSA learns this from which words appear in similar documents.

## Key points

- Step 1, **term-document matrix**: one row per word, one column per document, each cell a count or a TF-IDF score (4.3). sklearn uses the flipped **document-term matrix** (one row per document). It is large and sparse.
- Step 2, **dimensionality reduction**: truncated SVD keeps only the top k components (topics). This drops noise and gives small dense vectors.
- Step 3, words used in similar contexts land close together in this k-dimensional **semantic space**.
- Step 4, compare documents with **cosine similarity** there. Two documents can match even with no shared word.
- **Synonymy** (different words, same meaning: car, automobile): LSA handles it well.
- **Polysemy** (one word, many meanings: "bank"): only partly. Each word still gets one vector, a blend of its meanings.
- In search engines, LSA is also called **Latent Semantic Indexing (LSI)**.

## Formula

```text
A ≈ U_k x S_k x V_k^T
```

A = term-document matrix (m words x n documents). k = number of topics kept. U_k = word-topic matrix (m x k). S_k = k x k diagonal matrix of singular values (topic strengths, biggest first). V_k^T = topic-document matrix (k x n).

## Example: TruncatedSVD on TF-IDF

```python
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics.pairwise import cosine_similarity

docs = ["I drive my car to work", "the automobile has a new engine",
        "the car engine needs oil", "my cat sleeps on the sofa",
        "the kitten and the cat play", "a cat chased a kitten"]
tfidf = TfidfVectorizer(stop_words="english")
X = tfidf.fit_transform(docs)                  # 6 docs x 14 words
svd = TruncatedSVD(n_components=2, random_state=42)
doc_topics = svd.fit_transform(X)              # 6 docs x 2 topics
words = tfidf.get_feature_names_out()
for comp in svd.components_:
    print(words[comp.argsort()[::-1][:3]])     # top 3 words per topic
print(doc_topics.round(2))
print(cosine_similarity(X[0], X[1]), cosine_similarity(doc_topics)[0, 1])
```

```text
['cat' 'kitten' 'chased']          <- topic 0: pets
['engine' 'car' 'oil']             <- topic 1: cars
[[-0.    0.57]    doc 1  car
 [ 0.    0.57]    doc 2  automobile
 [ 0.    0.81]    doc 3  car engine
 [ 0.52 -0.  ]    doc 4  cat
 [ 0.83 -0.  ]    doc 5  kitten, cat
 [ 0.83 -0.  ]]   doc 6  cat, kitten
[[0.]] 1.0
```

Docs 1 and 2 share no word, so their TF-IDF cosine is **0**. But "engine" links "automobile" (doc 2) with "car" (doc 3), so after SVD both docs sit on the car topic and their cosine is **1.0**. (`-0.` is a tiny number rounded to 0. The signs of SVD components can flip on another machine or version. Only the pattern matters.)

## Good and bad

- Good: finds hidden links, cuts noise, and improves search, clustering, paraphrase detection and question answering.
- Bad: ignores word order (it is still bag of words), SVD is slow and memory-hungry on big data, the space is fixed (it does not adapt to new text or streams), and topics have negative values, so they are hard to read.

## Remember for exams

- LSA = term-document matrix (counts or TF-IDF) + truncated SVD keeping k topics, then cosine similarity.
- It solves synonymy, but only partly polysemy, because each word has one vector.
- sklearn's `TruncatedSVD` works directly on sparse TF-IDF and does not center the data (unlike PCA). LDA (4.6) is the probabilistic way to find topics.

---

Source: [Latent Semantic Analysis](https://www.geeksforgeeks.org/machine-learning/latent-semantic-analysis/)

Previous: [4.4 N-Gram Language Models](04-n-gram-language-models.md) | [Chapter 4 home](README.md) | Next: [4.6 Latent Dirichlet Allocation (LDA) and Topic Modelling](06-latent-dirichlet-allocation.md)
