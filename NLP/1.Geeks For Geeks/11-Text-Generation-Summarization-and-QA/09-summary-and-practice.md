# 11.9 Summary and Practice

## Quick summary

- **Extractive** summarization copies the most important sentences. **Abstractive** summarization writes new sentences and can hallucinate.
- Hugging Face summarization: `AutoTokenizer` + `AutoModelForSeq2SeqLM` + `generate` (`max_new_tokens`, `num_beams`, `length_penalty`). T5 needs the prefix `"summarize: "`, BART-CNN does not.
- transformers 5 **removed** the `summarization`, `translation`, `text2text-generation` and `question-answering` pipelines. Use the model classes directly, or the `text-generation` pipeline with a chat model.
- **Sumy** is extractive only: Luhn (word frequency), Edmundson (bonus / stigma / null words), LSA (SVD), LexRank and TextRank (sentence graph + PageRank), KL-Sum (match the word distribution). Results come back in document order.
- **Text-to-text** (T5, FLAN-T5): one seq2seq model, and the prompt prefix picks the task. FLAN models are instruction-tuned.
- **LSTM text generation**: predict the next character, sample, append, repeat. Training pairs are the text and the same text shifted by one.
- **Temperature** divides the logits before softmax: low = safe and repetitive, high = varied and error-prone.
- **FNet** replaces self-attention with a 2-D Fourier transform: no learned mixing weights, n log n instead of n^2, a little less accurate than BERT.
- **RAG** = retriever + generator. Pipeline: chunk -> embed -> store in a vector DB -> embed the query -> similarity search -> augment the prompt -> generate.
- RAG reduces hallucination and outdated answers without retraining, but it depends on good retrieval and adds latency.
- **Extractive QA** returns a span of the passage. **Generative QA** writes a new answer.
- The **data lifecycle**: collect, clean, preprocess (and label), store, train, serve and retrieve, monitor, update and version. Watch privacy and bias.
- A **rule-based chatbot** (NLTK `Chat` + `reflections`) matches regex patterns in order. The first match wins and `(.*)` is the fallback.

## Practice questions

1. A model gives logits [1.0, 0.0] for two next characters. Find the probabilities at temperature 1 and at temperature 0.5.
   **Answer:** T = 1: softmax([1, 0]) = e / (e + 1) = 2.718 / 3.718 = **[0.731, 0.269]**. T = 0.5: logits become [2, 0], so e^2 / (e^2 + 1) = 7.389 / 8.389 = **[0.881, 0.119]**. Lower temperature makes the top choice even more likely.
2. A query vector is q = [1, 1, 0]. Chunk A = [1, 0, 0] and chunk B = [0, 1, 1]. Which chunk does a RAG retriever return first?
   **Answer:** cos(q, A) = 1 / (sqrt(2) x 1) = **0.707**. cos(q, B) = 1 / (sqrt(2) x sqrt(2)) = **0.5**. Chunk **A** is retrieved first.
3. For a sequence of n = 1,024 tokens, compare the cost of self-attention (n^2) with FNet's FFT (n log2 n).
   **Answer:** n^2 = **1,048,576**. n log2 n = 1,024 x 10 = **10,240**. The FFT needs about **100 times** fewer steps.
4. A summary contains the sentence "Rising costs worry farmers", which appears nowhere in the article. Extractive or abstractive?
   **Answer:** **Abstractive.** An extractive summarizer such as Sumy can only copy sentences that exist in the text.
5. Which Sumy algorithm uses SVD, and which ones rank sentences with PageRank?
   **Answer:** **LSA** uses SVD of the term-sentence matrix. **LexRank** and **TextRank** build a sentence graph and rank it with PageRank.
6. Spot the bug in transformers 5: `summarizer = pipeline("summarization", model="t5-small")`.
   **Answer:** The `summarization` pipeline was removed, so this raises an error. Load `AutoTokenizer` and `AutoModelForSeq2SeqLM`, add `"summarize: "` to the text and call `model.generate(...)`.
7. An LSTM generator always produces "the the the the...". Name two causes or fixes.
   **Answer:** The temperature is too low (or greedy argmax is used), so it always picks the same top token: raise the temperature. It may also be undertrained, or lose context because only one character is fed back to a non-stateful LSTM: feed the last 100 characters each step.
8. A chatbot lists `[r"(.*)", ["Sorry?"]]` first and `[r"hello", ["Hi!"]]` second. What does it answer to "hello", and why?
   **Answer:** **"Sorry?"** Patterns are tried in order and `(.*)` matches everything, so the greeting rule is never reached. Put the fallback last.
9. Pattern `r"i am (.*)"` with reply `"Why are you %1?"` and NLTK's `reflections`. What is the reply to "I am tired of my job"?
   **Answer:** **"Why are you tired of your job?"** `%1` is the caught text "tired of my job", and reflections change "my" to "your".
10. Give two ways RAG reduces hallucination, and one case where it still fails.
    **Answer:** The answer is built from retrieved real text, and the prompt tells the model to answer only from that context. It still fails when retrieval returns the wrong or outdated chunks (bad retrieval, bad answer), or when the model ignores the context.

---

Source: [Natural Language Processing (NLP) Tutorial](https://www.geeksforgeeks.org/nlp/natural-language-processing-nlp-tutorial/)

Previous: [11.8 Building a Rule-Based Chatbot](08-rule-based-chatbot.md) | [Chapter 11 home](README.md) | Next chapter: [Chapter 12: Revision and Practice](../12-Revision-and-Practice/README.md)
