# 11.7 Generative QA and Data Management

> **In one line:** **Generative question answering** writes an answer in its own words, often from retrieved context, and it is only as good as its data. **Data management** looks after that data from collection to versioning.

## Simple idea

Two helpers at a library desk. One points to the exact sentence in a book that answers you (extractive). The other reads a few pages and explains the answer in her own words (generative). Both need a library that is well stocked, clean, catalogued, private where needed, and kept up to date. Running that library is data management.

## Key points

- **Extractive QA**: the answer is a span copied from a given passage. BERT-style models predict where the answer starts and ends (`AutoModelForQuestionAnswering`).
- **Generative QA**: the answer is new text from a seq2seq or GPT-style model (T5, BART, an LLM), with or without a passage. It is often paired with RAG (11.6).
- Generative QA can answer open questions and combine facts from several places, but it can **hallucinate**. Extractive QA only answers when the answer is literally in the passage.
- **Update:** transformers 5 removed the `question-answering` pipeline. For extractive QA use `AutoModelForQuestionAnswering` directly. For generative QA use a seq2seq model (11.3) or the `text-generation` pipeline with a chat model.
- Good data management gives better training data, fewer biases and hallucinations, systems that scale, privacy compliance, easier teamwork and long-term upkeep.

## Extractive vs generative QA

```text
Context:  "The Eiffel Tower was completed in 1889 for the World's Fair in Paris."
Question: "When was the Eiffel Tower finished?"
Extractive answer:  "1889"                                          (a span of the context)
Generative answer:  "It was finished in 1889, in time for the World's Fair in Paris."
```

(An illustration of the two styles, not real model output.)

## The data lifecycle in generative AI (GfG)

1. **Collection**: public datasets, company documents, websites, APIs, images, video, audio and user interactions.
2. **Cleaning and filtering**: remove duplicates, missing values, wrong or irrelevant content. Filter out harmful or sensitive data such as personal details.
3. **Preprocessing**: tokenization, normalization and **document chunking** for text, resizing for images, feature extraction for audio. For QA fine-tuning this is also where examples get **labelled** as (question, context, answer).
4. **Storage and organization**: cloud storage, data lakes, databases, and vector databases for RAG.
5. **Training and fine-tuning** on the prepared data.
6. **Inference and retrieval**: the deployed model answers users and may pull facts from a knowledge base (RAG).
7. **Monitoring and feedback**: watch inputs and answers for **data drift**, outdated facts and poor answers.
8. **Update and versioning**: add new data, corrections and feedback. Keep dataset **versions** so results can be reproduced and rolled back.

## Challenges

- **Scale**: huge amounts of text, image and audio data to store and process.
- **Quality**: wrong, duplicate or outdated data gives unreliable answers.
- **Privacy and security**: protect personal data, follow privacy laws, control who can access what.
- **Bias**: unbalanced or unrepresentative data gives unfair answers.
- **Continuous updates**: add new data without breaking the current model, which needs version control.
- **Retrieval data**: knowledge bases and vector stores must stay accurate and fresh.

## Remember for exams

- Extractive QA selects a span. Generative QA writes new text and can hallucinate.
- Lifecycle: collect -> clean -> preprocess -> store -> train -> serve and retrieve -> monitor -> update and version.
- Bad data in, bad answers out: data quality limits every QA system.

---

Source: [Data Management in Generative AI](https://www.geeksforgeeks.org/artificial-intelligence/data-management-in-generative-ai/)

Previous: [11.6 Retrieval-Augmented Generation (RAG)](06-retrieval-augmented-generation.md) | [Chapter 11 home](README.md) | Next: [11.8 Building a Rule-Based Chatbot](08-rule-based-chatbot.md)
