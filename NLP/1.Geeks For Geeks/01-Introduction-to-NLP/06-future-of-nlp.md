# 1.6 The Future of NLP: Trends

> **In one line:** The **future of NLP** points to models that handle more languages and more kinds of data, run at lower cost, and are fairer, safer and easier to explain.

## Simple idea

Think of how phones changed: first only calls, then cameras, maps and payments, and at the same time smaller, faster and more secure. NLP is growing the same way: more abilities, lower cost, and more care about how it is used.

## Key points

- Generative models such as GPT (8.5) write fluent, human-like text. They made NLP visible to everyone and raised the demand for people with NLP skills.
- NLP joins **linguistics** and **computer science** to build models that read the important parts of sentences.
- GfG expects NLP to spread further into **healthcare** (organising medical reports so they are easy to find), **cybersecurity** (handling big data) and **defence** (keeping systems confidential).
- GfG also expects better virtual assistants and translation services, closer links with the rest of AI, and more **ethics rules and regulation**.

## The basic steps GfG lists (corrected)

1. **Segmentation**: split the text into sentences.
2. **Tokenizing**: split sentences into words (3.3).
3. **Stop word removal**: drop common words like "and", "the", "is" (3.5).
4. **Stemming**: cut word endings by rules: "playing" to "play" (3.7).
5. **Lemmatization**: map a word to its dictionary form: "better" to "good" (3.8).
6. **Part-of-speech tagging**: label each word as noun, verb and so on (3.9).
7. **Named entity tagging**: mark names of people, places and organisations (10.1).

**Update:** The GfG article defines stemming and lemmatization wrongly (it says lemmatization "adds emotions and moods" to words). The definitions above are the standard ones. GfG's "speech tagging" means part-of-speech tagging.

## Tools GfG lists

IBM Watson NLP (keywords, emotions, entities), Stanford **CoreNLP** (Java based), **spaCy** (2.3), **AllenNLP** (mostly for research), **NLTK** (2.2), **GPT-3** by OpenAI (text generation), **MonkeyLearn** (text analysis) and **TextBlob** (2.4). GfG's application list (autocorrect, search, assistants, spam filters, translation, question answering) is covered in 1.5.

## Trends to watch

| Trend | What it means |
|---|---|
| **Multilingual models** | One model serves many languages, including languages with little training data |
| **Multimodal models** | One model reads text together with images, audio or video |
| **Efficiency** | Smaller, faster models (for example distilled models like DistilBERT, 8.4) that run on phones and cheap hardware |
| **Grounding in documents** | The model looks facts up before it answers, to cut made-up answers (RAG, 11.6) |
| **Ethics and bias** | Finding and reducing unfair bias learned from data, and protecting private data |
| **Explainability** | Showing why a model gave an answer, so people can check and trust it |

## Remember for exams

- Key trends: **multilingual, multimodal, efficient, grounded, fair, explainable**.
- Lemmatization gives the **dictionary form** of a word. It has nothing to do with emotions.
- **Bias** and **privacy** are the main ethical concerns.

---

Source: [The Future of Natural Language Processing: Trends and Innovations](https://www.geeksforgeeks.org/blogs/the-future-of-natural-language-processing-trends-and-innovations/), [Why is NLP important?](https://www.geeksforgeeks.org/nlp/why-is-nlp-important/)

Previous: [1.5 Applications of NLP](05-applications-of-nlp.md) | [Chapter 1 home](README.md) | Next: [1.7 Summary and Practice](07-summary-and-practice.md)
