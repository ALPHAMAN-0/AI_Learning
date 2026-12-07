# 11.6 Retrieval-Augmented Generation (RAG)

> **In one line:** **Retrieval-Augmented Generation (RAG)** first **retrieves** the passages that best match a question from an outside knowledge base, then gives them to an LLM, which **generates** an answer grounded in them.

## Simple idea

Think of an open-book exam. Instead of answering from memory (and sometimes making things up), the student first finds the right pages in the textbook, then writes the answer from those pages. The LLM is the student, and the retriever is the index at the back of the book.

## Key points

- Two parts: a **retriever** (search) and a **generator** (the LLM).
- It reduces **hallucination**: the answer is built from real retrieved text, and the prompt tells the model to stay inside it.
- It fixes **outdated knowledge**: update the documents, not the model. No retraining when new data arrives.
- It adds **domain** or private knowledge (medical, legal, company or user data) and is cheaper than fine-tuning. GfG's example: a tutorial site answers from its own articles.
- Challenges: more parts to tune, extra delay (**latency**) from the search, answers only as good as the retrieved chunks, and bias inside the documents.
- Uses: question answering over documents, support chatbots, summaries from many sources, study tools.

## The RAG pipeline

**Indexing (once, offline):**

1. **Collect** documents: files, databases, APIs.
2. **Chunk**: split them into small passages (a few sentences each, often with some overlap) and clean them.
3. **Embed**: turn each chunk into a vector with an **embedding model**.
4. **Store** the vectors and their text in a **vector database** (vector store).

**Answering (for every question):**

5. **Encode the query** with the same embedding model.
6. **Similarity search**: find the top-k chunks whose vectors are closest to the query vector, usually by **cosine similarity**.
7. **Augment the prompt**: put the chunks and the question together, with an instruction such as "answer only from the context".
8. **Generate**: the LLM writes the answer and can cite the chunks it used.
9. **Refresh**: re-embed new or changed documents regularly.

## Tiny retrieval demo (TF-IDF instead of neural embeddings)

```python
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

chunks = ["Stemming cuts words to a root form, so running becomes run.",
          "Lemmatization uses a dictionary to return the base word, so better becomes good.",
          "TF-IDF gives high weight to words that are frequent in one document but rare in others.",
          "Word2Vec learns dense word vectors from the words around each word."]
vectorizer = TfidfVectorizer(stop_words="english")
chunk_vecs = vectorizer.fit_transform(chunks)                       # index the chunks

query = "How does lemmatization find the base word?"
scores = cosine_similarity(vectorizer.transform([query]), chunk_vecs)[0]  # search
print(scores.round(2))                                              # [0.   0.59 0.   0.29]
context = "\n".join(chunks[i] for i in scores.argsort()[::-1][:2])  # top-2 chunks
prompt = f"Answer using only this context.\nContext:\n{context}\nQuestion: {query}"
```

The lemmatization chunk wins (0.59). The Word2Vec chunk comes second (0.29) only because it contains the word "word". TF-IDF matches words, not meaning. Real RAG systems use neural sentence embeddings (for example Sentence-Transformers) so that "find the base form" also matches "lemmatization". The `prompt` string is what goes to the LLM.

## RAG and its alternatives (GfG)

| Method | What it does | When to use |
|---|---|---|
| Prompt engineering | changes only the prompt | quick, simple fixes |
| **RAG** | retrieves outside data, then generates | needs fresh, factual or private data |
| Fine-tuning | retrains the model on a small domain dataset | needs a domain skill or style |
| Pre-training | trains a model from scratch on huge data | building a base model |

## Remember for exams

- RAG = retrieval + generation. The knowledge lives outside the model, so updating it is cheap.
- Embed the chunks and the query with the **same** embedding model.
- RAG reduces hallucination by grounding, but bad retrieval still gives bad answers.

---

Source: [What is Retrieval-Augmented Generation (RAG)](https://www.geeksforgeeks.org/nlp/what-is-retrieval-augmented-generation-rag/)

Previous: [11.5 Text Generation with FNet](05-text-generation-with-fnet.md) | [Chapter 11 home](README.md) | Next: [11.7 Generative QA and Data Management](07-generative-qa-and-data-management.md)
