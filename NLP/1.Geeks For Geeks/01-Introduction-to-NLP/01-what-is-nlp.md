# 1.1 What Is NLP?

> **In one line:** **Natural Language Processing (NLP)** is the part of artificial intelligence that helps computers understand, interpret and produce human language, in text or in speech.

## Simple idea

Think of a new student in a foreign country. First she hears the words, then she learns the grammar, then the meaning, and at last she can answer back. NLP takes a computer along the same path: from raw words, to meaning, to a reply.

## Key points

- NLP treats **language as data**. A model studies the structure, the meaning and the context of written or spoken words.
- It mixes **linguistics** (how language works) with **computer science** and **machine learning**.
- It has two sides: **understanding** language (NLU) and **generating** language (NLG). See 1.2.
- Machines only work with numbers, so text must become **vectors** (lists of numbers) before a model can learn from it.
- NLP grew from **rule-based** systems to **statistical** methods, and then to **neural networks** and large pre-trained models.

## Example

GfG's sentence: "Ravi is happy with the new phone." An NLP system can find that:

- **Ravi** is a person (named entity recognition),
- **phone** is an object (the product),
- the **sentiment** is positive,
- the **topic** is a product review.

## How it works (six steps)

| Step | What happens | Covered in |
|---|---|---|
| 1. Input | Takes written text (**text acquisition**). Audio is first turned into text by **speech recognition**. | |
| 2. Preprocessing | Cleans the text: **normalization**, **tokenization** (split into words), **case folding** (same case for all words), **stop word** removal, base forms ("running" to "run"). | [Chapter 3](../03-Text-Preprocessing/README.md) |
| 3. Language analysis | Finds parts of speech, how words connect, the right meaning of a word in context, named entities and sentiment. | 1.3, 3.9, 3.10 |
| 4. Representation | Turns text into numbers: word counts and importance scores (classic), **word embeddings** (dense vectors), **contextual embeddings** (meaning taken from the whole sentence). | [Chapter 4](../04-Text-Representation/README.md), [Chapter 5](../05-Word-and-Document-Embeddings/README.md) |
| 5. Model training | Algorithms learn patterns: older **statistical** models with hand-made features, modern **neural networks**, and **large language models** that are reused and fine-tuned. | Chapters 6 to 8 |
| 6. Output | A text reply, a voice answer, a translation, a summary or a prediction. | Chapters 9 to 11 |

## Common NLP tasks

- **Text classification**: put a label on text, such as spam or a topic ([Chapter 9](../09-Text-Classification-and-Sentiment-Analysis/README.md)).
- **Sentiment analysis**: find a positive, negative or neutral feeling (9.7).
- **Machine translation**: change text from one language to another (10.4, 10.5).
- **Named entity recognition (NER)**: find names of people, places, dates and so on (10.1).
- **Text summarization**: write a shorter version that keeps the key meaning (11.1).
- **Question answering**: read text and return the exact answer to a question (11.6).

Everyday uses (voice assistants, chatbots, spam filters, autocorrect, translation tools) are in 1.5.

## Remember for exams

- NLP = making computers **understand and generate** human language, in text and speech.
- Pipeline order: input, preprocessing, analysis, representation, training, output.
- **Case folding** = putting all words in the same case. **Stop words** = very common words like "is" and "the".
- Text must become **numbers (vectors)** before any model can use it.

---

Source: [Introduction to Natural Language Processing (NLP)](https://www.geeksforgeeks.org/nlp/introduction-to-natural-language-processing-nlp/)

[Chapter 1 home](README.md) | Next: [1.2 NLP vs NLU vs NLG](02-nlp-vs-nlu-vs-nlg.md)
