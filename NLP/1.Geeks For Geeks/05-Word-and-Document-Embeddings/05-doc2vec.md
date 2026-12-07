# 5.5 Doc2Vec

> **In one line:** **Doc2Vec** (Document to Vector, also called Paragraph Vector) extends Word2Vec to learn one fixed-length vector for a whole document, so documents with similar meaning get similar vectors.

## Simple idea

Word2Vec gives every word an ID card. Doc2Vec also gives every document its own ID card and learns it together with the words. Two reports about doctors finding diseases end up with similar cards even when they use different words. A report about football gets a card far away.

## Key points

- Each document gets a unique **tag** (an ID such as `DOC_1`). The model learns a **document vector** for each tag, along with the word vectors.
- Any length of text becomes a vector of the same size.
- GfG's example: "Machine learning improves healthcare diagnosis" and "Artificial intelligence helps doctors diagnose diseases" share almost no words but should get close vectors. "Football is a popular sport" should land far away.
- Steps: input documents, preprocess (lowercase, tokenize), tag each document, train, read the document vectors.
- A new document gets a vector with **`infer_vector`**: a short training run in which the trained word weights stay fixed.
- Uses: document similarity, clustering, classification and search (news, legal cases, medical reports, product reviews).
- Limits: needs a lot of training data, unreliable on small datasets, and its dimensions are hard to interpret.

## PV-DM vs PV-DBOW

| | PV-DM (Distributed Memory) | PV-DBOW (Distributed Bag of Words) |
|---|---|---|
| Input | Document vector + context word vectors (averaged or joined) | Document vector only |
| Predicts | The center (target) word | Words sampled from the document |
| Similar to | CBOW (5.1) | Skip-gram (5.1) |
| Word order | Uses a context window | Ignored |
| Speed | Slower, richer meaning | Faster |
| gensim | `dm=1` (default) | `dm=0` |

In PV-DBOW, gensim trains only the document vectors by default (`dbow_words=0`), which is why it is fast.

## Code: gensim 4

```python
from gensim.models.doc2vec import Doc2Vec, TaggedDocument

docs = ["machine learning improves healthcare diagnosis",
        "artificial intelligence helps doctors diagnose diseases",
        "football is a popular sport"]
tagged = [TaggedDocument(words=d.split(), tags=[f"DOC_{i+1}"])
          for i, d in enumerate(docs)]
model = Doc2Vec(tagged, vector_size=20, window=2, min_count=1,
                dm=1, epochs=100)               # dm=0 for PV-DBOW
print(model.dv["DOC_1"].shape)                  # (20,)
print(model.dv.index_to_key)                    # ['DOC_1', 'DOC_2', 'DOC_3']
new = model.infer_vector("doctors use machine learning".split())
print(model.dv.most_similar([new], topn=1))     # noisy on 3 documents
```

Passing the documents to `Doc2Vec(...)` builds the vocabulary and trains in one step. GfG uses three steps: `Doc2Vec(vector_size=20, min_count=2, epochs=50)`, then `model.build_vocab(tagged_data)`, then `model.train(tagged_data, total_examples=model.corpus_count, epochs=model.epochs)`.

**Tiny data, noisy results.** In three runs of this code, the best match for the new sentence was DOC_1, then DOC_2, then DOC_1, with small scores (0.1 to 0.3). `infer_vector` starts from a random point, and 3 documents are far too few. Real use needs thousands of documents.

**Spot the bug in GfG's example:** its documents are "This is the first / second / third / fourth document" with `min_count=2`. The words first, second, third and fourth appear only once, so they are dropped. The vocabulary becomes just `['document', 'the', 'is', 'this']`, and every document looks the same to the model. Use `min_count=1` for tiny examples.

**Update:** gensim 4 renamed `model.docvecs` to `model.dv` (the old name only gives a deprecation warning now). NLTK's `word_tokenize` needs `punkt_tab`, not `punkt`.

## Remember for exams

- Doc2Vec = Word2Vec + one learned vector per document tag. Input format: `TaggedDocument(words, tags)`.
- **PV-DM** (`dm=1`): document vector + context words predict a word, like CBOW. **PV-DBOW** (`dm=0`): the document vector alone predicts words, like skip-gram, and it is faster.
- Training documents: `model.dv[tag]`. New documents: `model.infer_vector(words)`.

---

Source: [Doc2Vec in NLP](https://www.geeksforgeeks.org/nlp/doc2vec-in-nlp/)

Previous: [5.4 ELMo: Contextual Embeddings](04-elmo.md) | [Chapter 5 home](README.md) | Next: [5.6 Summary and Practice](06-summary-and-practice.md)
