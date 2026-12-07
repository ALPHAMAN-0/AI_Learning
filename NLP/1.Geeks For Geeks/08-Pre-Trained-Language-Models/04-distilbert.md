# 8.4 DistilBERT

> **In one line:** **DistilBERT** is a smaller and faster BERT made by Hugging Face with **knowledge distillation**: a small **student** model learns to copy a large **teacher** model.

## Simple idea

A senior chef (the teacher) trains a junior cook (the student). The junior does not only copy the final dish. They also learn how sure the chef is: "surely salt, maybe a little pepper, no sugar". These rich hints let the junior learn a lot with less time and fewer tools.

## Key points

- Same Transformer encoder design as BERT (8.2), but **6 layers instead of 12**. It keeps BERT-Base's hidden size of 768 and 12 attention heads.
- GfG gives about **66 million parameters**, against about 110 million for BERT-Base. 66 / 110 = 0.6, so DistilBERT is about **40% smaller**.
- It runs faster and uses less memory. Its accuracy is a little lower, but close to BERT.
- Good for phones, edge devices and real-time apps (chat intent, email filters, review classification).
- Like BERT, it is fine-tuned for each task (8.8).

## How knowledge distillation works

1. The **teacher** is a large, trained BERT. The **student** is the small 6-layer model.
2. Both read the same text. For each masked word, the teacher gives a probability for every word in the vocabulary. These are **soft targets**, for example "sleeping 0.6, sitting 0.3, lying 0.1". A **hard target** is only the one correct word, "sleeping".
3. The student is trained to match the teacher's soft targets, to predict the true masked words, and to make its hidden vectors point the same way as the teacher's.
4. Soft targets carry more information than hard ones: they show which wrong answers are "nearly right".

## Formula: softmax with temperature

```text
p_i = exp(z_i / T) / sum over j of exp(z_j / T)
```

- z_i = the score (logit) for word i, T = temperature, p_i = probability of word i.
- T = 1 is the normal softmax. A larger T makes the probabilities softer (more even), so the small ones carry more signal.

Example with scores z = [2, 1, 0]:

| T | exp(z / T) | Sum | Probabilities |
|---|---|---|---|
| 1 | 7.389, 2.718, 1 | 11.107 | **0.665, 0.245, 0.090** |
| 2 | 2.718, 1.649, 1 | 5.367 | **0.506, 0.307, 0.186** |

## BERT vs DistilBERT (from GfG)

| Feature | BERT-Base | DistilBERT |
|---|---|---|
| Parameters | about 110M | about 66M |
| Layers | 12 | 6 |
| Speed and memory | Slower, more memory | Faster, less memory |
| Accuracy | Higher | Close to BERT |
| Best for | Plenty of compute | Limited devices, real time |

## Code: a ready fine-tuned DistilBERT

```python
# pip install transformers torch
from transformers import pipeline

clf = pipeline("sentiment-analysis",
               model="distilbert/distilbert-base-uncased-finetuned-sst-2-english")
print(clf("This movie was fantastic! I loved every minute of it."))
```

It prints a list with one result, such as `[{'label': 'POSITIVE', 'score': ...}]`, with a score close to 1. This model is also the default for the `sentiment-analysis` pipeline. GfG fine-tunes `distilbert-base-uncased` on IMDb reviews with `Trainer`. The same recipe is in 8.8.

## Remember for exams

- Knowledge distillation: a small student learns from a large teacher's **soft targets** (probabilities), not only from hard labels.
- DistilBERT: 6 layers vs 12, about 66M vs 110M parameters (about 40% smaller), faster, slightly less accurate.
- Higher temperature T gives softer probabilities.

---

Source: [DistilBERT in Natural Language Processing](https://www.geeksforgeeks.org/nlp/distilbert-in-natural-language-processing/)

Previous: [8.3 RoBERTa](03-roberta.md) | [Chapter 8 home](README.md) | Next: [8.5 GPT](05-gpt.md)
