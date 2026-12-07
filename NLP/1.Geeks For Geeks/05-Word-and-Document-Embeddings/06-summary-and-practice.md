# 5.6 Summary and Practice

## Quick summary

- A **word embedding** is a dense vector (often 50 to 300 numbers) in which similar words sit close together. It fixes the size and no-meaning problems of one-hot vectors.
- Closeness is measured with **cosine similarity** = (A . B) / (|A| x |B|), from -1 to 1.
- **Word2Vec** (Google) is a shallow neural network. **CBOW** predicts the center word from its context (faster). **Skip-gram** predicts the context from the word (better for rare words and small data).
- The **window** is how many words on each side count as context. **Negative sampling** replaces a huge softmax with a few yes/no checks against random words.
- Analogies such as king - man + woman ≈ queen only work with vectors trained on big corpora. Tiny corpora give noisy numbers.
- gensim 4: `Word2Vec(sentences, vector_size=..., window=..., min_count=..., sg=..., epochs=...)`, with the vectors in `model.wv`.
- **GloVe** (Stanford) is count-based: it fits word vectors to a global **co-occurrence matrix**, so the dot product is close to the log co-occurrence count. Pre-trained: `gensim.downloader.load("glove-wiki-gigaword-50")`.
- Word2Vec is predictive and local. GloVe is count-based and global. Both are static and have no vector for unseen words.
- **fastText** (Facebook AI Research) builds a word vector from its **character n-grams** (3 to 6 characters), so OOV and misspelled words still get vectors.
- **Static** embeddings give one vector per word. **Contextual** embeddings give a new vector in each sentence ("bank" for money vs "bank" of a river).
- **ELMo** gets contextual vectors from a deep **bidirectional LSTM language model** with character input. It mixes all layers with learned weights and gives 1024 numbers per token. Today **BERT** (8.2) is the usual choice.
- **Doc2Vec** is Word2Vec plus one learned vector per document tag (`TaggedDocument`). **PV-DM** (`dm=1`, like CBOW) and **PV-DBOW** (`dm=0`, like skip-gram, faster). New documents use `infer_vector`.

## Practice questions

1. Find the cosine similarity of A = [1, 0, 1] and B = [1, 1, 0].
   **Answer:** A . B = 1. |A| = |B| = sqrt(2). cos = 1 / (sqrt(2) x sqrt(2)) = 1/2 = **0.5**.
2. Toy vectors [royal, male]: king = [0.8, 0.7], man = [0.2, 0.7], woman = [0.2, 0.1]. Compute king - man + woman. Which word should be closest?
   **Answer:** [0.8 - 0.2 + 0.2, 0.7 - 0.7 + 0.1] = **[0.8, 0.1]**: royal but not male, so **queen**.
3. In "the quick brown fox jumps" with window = 2, which words does skip-gram predict from "brown"? What does CBOW do instead?
   **Answer:** Skip-gram predicts **the, quick, fox, jumps** from "brown". CBOW uses those same four words to predict "brown".
4. You have a small dataset full of rare words. CBOW or skip-gram, and which gensim flag?
   **Answer:** **Skip-gram** (`sg=1`). It handles rare words and small data better. CBOW is faster on big data.
5. Window = 1 (only the next-door words). In "I like deep learning I like NLP", find the co-occurrence counts X(I, like) and X(like, deep).
   **Answer:** "I like" appears twice, so **X(I, like) = 2**. "like deep" appears once, so **X(like, deep) = 1**.
6. List fastText's 3-grams of "cat". Why does fastText give a vector for the typo "recieve" when Word2Vec raises a `KeyError`?
   **Answer:** `<ca`, `cat`, `at>` (plus the whole word `<cat>`). Word2Vec only has whole-word vectors, and "recieve" is not in its vocabulary. fastText builds a vector from the n-grams of "recieve", and some of them (`<re`, `rec`, `ve>`) are shared with "receive".
7. Spot the bug: `Word2Vec(sentences, size=100, iter=10)` fails in gensim 4.
   **Answer:** The arguments were renamed. Use **`vector_size=100, epochs=10`**.
8. True or false: GloVe gives "bank" different vectors in "river bank" and "bank loan".
   **Answer:** **False.** GloVe is static: one vector per word. ELMo or BERT would give two different vectors.
9. The ELMo output shape is (2, 8, 1024). What does each number mean?
   **Answer:** **2** sentences, **8** tokens (the length of the longest sentence, with shorter ones padded), **1024** numbers per token.
10. You need document vectors fast for millions of reviews and do not care about word order. Which Doc2Vec architecture and gensim flag? How do you get a vector for a new review?
    **Answer:** **PV-DBOW**, `dm=0`. For a new review, call `model.infer_vector(tokens)`.

---

Source: [Natural Language Processing (NLP) Tutorial](https://www.geeksforgeeks.org/nlp/natural-language-processing-nlp-tutorial/)

Previous: [5.5 Doc2Vec](05-doc2vec.md) | [Chapter 5 home](README.md) | Next chapter: [Chapter 6: Machine Learning for NLP](../06-Machine-Learning-for-NLP/README.md)
