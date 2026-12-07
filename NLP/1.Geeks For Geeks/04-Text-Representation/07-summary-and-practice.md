# 4.7 Summary and Practice

## Quick summary

- Models need numbers, so **text representation** turns words and documents into vectors.
- **One-hot encoding**: a vector as long as the vocabulary, with a single 1. It is sparse, and any two different words have similarity 0, so it carries no meaning.
- **Bag of Words (BoW)**: a document becomes the counts of each vocabulary word. Order and grammar are lost. **Binary BoW** marks only presence (1) or absence (0).
- scikit-learn's `CountVectorizer`: `fit_transform` learns the vocabulary and counts, `get_feature_names_out()` lists the words, `binary=True` gives 0/1.
- **TF-IDF** = TF x IDF. Textbook: TF = count / document length, IDF = log(N / df). It is high for words that are frequent in one document but rare in the others.
- sklearn's `TfidfVectorizer` uses `idf = ln((1 + N) / (1 + df)) + 1`, raw counts and **L2 normalization**, so its numbers differ from a hand calculation.
- An **n-gram** is a run of n words. A sentence of N words has N - n + 1 n-grams.
- An **n-gram language model** uses the **chain rule** plus the **Markov assumption**. Bigram MLE: P(w2 | w1) = count(w1 w2) / count(w1).
- One unseen n-gram makes a whole sentence's probability 0. **Laplace smoothing** adds 1 to each count and V to the denominator. **Perplexity**: lower is better.
- **LSA**: a term-document matrix (counts or TF-IDF) plus **truncated SVD** into k topics. It handles synonyms, but only partly words with many meanings.
- **LDA**: an unsupervised, probabilistic **topic model**. A document is a mixture of topics, and a topic is a mixture of words. **alpha** controls topics per document, **beta** (eta) controls words per topic.
- All of these are built on word counts, so they miss word meaning. Dense embeddings ([Chapter 5](../05-Word-and-Document-Embeddings/README.md)) fix this.

## Practice questions

1. The vocabulary is [apple, banana, cherry, date]. Write the one-hot vector for "cherry". What is the cosine similarity of "apple" and "banana"?
   **Answer:** [0, 0, 1, 0]. The similarity is **0**: two different one-hot vectors never share a 1, so their dot product is 0.
2. Build count BoW vectors (sorted vocabulary) for "good movie good acting" and "bad movie".
   **Answer:** Vocabulary: acting, bad, good, movie. Vectors: **[1, 0, 2, 1]** and **[0, 1, 0, 1]** (CountVectorizer gives the same).
3. True or false: BoW gives "dog bites man" and "man bites dog" the same vector.
   **Answer:** **True.** BoW ignores order. Bigrams would tell them apart ("dog bites" vs "man bites").
4. A corpus has 10 documents. "neural" appears 3 times in a 100-word document and in 2 of the 10 documents. Find its textbook TF-IDF (log base 10).
   **Answer:** TF = 3/100 = 0.03. IDF = log10(10/2) = 0.699. TF-IDF = 0.03 x 0.699 = **0.021**.
5. A word appears in all 3 of 3 documents. What is its textbook IDF, and its sklearn idf with default settings?
   **Answer:** Textbook: log(3/3) = **0**. sklearn: ln((1 + 3)/(1 + 3)) + 1 = **1**. sklearn weakens such words but never drops them.
6. GfG's sklearn example has d0 = "Geeks for geeks", d1 = "Geeks", d2 = "r2j". Show why d0 gets for = 0.549 and geeks = 0.836.
   **Answer:** idf(for) = ln(4/2) + 1 = 1.693, idf(geeks) = ln(4/3) + 1 = 1.288. Raw: for = 1 x 1.693, geeks = 2 x 1.288 = 2.575 (lowercased, "geeks" appears twice). Length = sqrt(1.693^2 + 2.575^2) = 3.082. So for = 1.693 / 3.082 = **0.549**, geeks = 2.575 / 3.082 = **0.836**.
7. How many bigrams and trigrams does "the cat sat on the mat" have?
   **Answer:** 6 words: 6 - 2 + 1 = **5 bigrams** and 6 - 3 + 1 = **4 trigrams**.
8. Corpus: `<s> I am Sam </s>`, `<s> Sam I am </s>`, `<s> I do not like green eggs </s>`. Find P(am | I) and P(Sam | `<s>`) with MLE. Then find P(like | I) with Laplace smoothing (V = 9 word types, not counting `<s>`).
   **Answer:** P(am | I) = count(I am) / count(I) = **2/3**. P(Sam | `<s>`) = **1/3**. "I like" never appears, so MLE gives 0, but Laplace gives (0 + 1) / (3 + 9) = **1/12 = 0.083**.
9. A manager wants topics as readable shares, like "this review is 80% delivery and 20% price". LSA or LDA?
   **Answer:** **LDA.** It gives each document a probability mix of topics that adds up to 1. LSA values can be negative and are harder to read.
10. Spot the bug: `cv.get_feature_names()` raises `AttributeError` on scikit-learn 1.9.
    **Answer:** The method was removed in scikit-learn 1.2. Use **`cv.get_feature_names_out()`**.

---

Source: [Natural Language Processing (NLP) Tutorial](https://www.geeksforgeeks.org/nlp/natural-language-processing-nlp-tutorial/)

Previous: [4.6 Latent Dirichlet Allocation (LDA) and Topic Modelling](06-latent-dirichlet-allocation.md) | [Chapter 4 home](README.md) | Next chapter: [Chapter 5: Word and Document Embeddings](../05-Word-and-Document-Embeddings/README.md)
