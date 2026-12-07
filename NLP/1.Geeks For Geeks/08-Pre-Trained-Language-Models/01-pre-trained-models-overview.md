# 8.1 Pre-Trained Models: An Overview

> **In one line:** A **pre-trained model** is a large neural network that has already learned language from huge amounts of text, and we adapt it to a new NLP task instead of training a model from scratch.

## Simple idea

A medical student first spends years on general medicine. Then a short residency makes them a heart or eye specialist. Nobody teaches general medicine again for each specialty. Pre-training is the general study. Fine-tuning is the short residency.

## Key points

- Work happens in two stages. **Pre-training**: the model reads huge amounts of unlabeled text and learns by guessing hidden or next words. No human labels are needed (**self-supervised** learning). **Fine-tuning**: the model trains a little more on a small labeled dataset for one task (8.8).
- Pre-trained models save time, data and computing power, because the hard part (learning the language) is already done.
- Almost all of them are built from the **Transformer** (see 7.7). They form three families, by which parts of the Transformer they use.
- They use **subword tokenizers** (WordPiece, BPE, SentencePiece), so rare words are split into known pieces.
- You load them by name from the **Hugging Face Hub** with `from_pretrained()`.

## The three families

| Family | Reads text | Pre-training task | Best at | Examples |
|---|---|---|---|---|
| **Encoder-only** | Both directions at once | Fill in masked words | Understanding: classification, NER, finding answers | BERT, RoBERTa, DistilBERT, ALBERT, ELECTRA, DeBERTa |
| **Decoder-only** | Left to right | Predict the next word | Generation: writing, chat, completion | GPT, GPT-2, LLaMA, Mistral, Gemma |
| **Encoder-decoder** | Encoder reads all, decoder writes left to right | Rebuild hidden spans of text | Text in, text out: translation, summarization | T5, BART, PEGASUS |

## Models GfG lists

- **BERT** (Google): bidirectional encoder (8.2). **RoBERTa** (Facebook AI): BERT with a better training recipe (8.3). **DistilBERT** (Hugging Face): a small, fast BERT made by distillation (8.4).
- **ALBERT** (A Lite BERT): fewer parameters, because the layers share weights and the embedding matrix is split into two smaller ones.
- **ELECTRA**: a small generator swaps some words. ELECTRA learns to spot which words were replaced (**replaced token detection**), so it learns from every token, not only the masked ones.
- **DeBERTa**: **disentangled attention** keeps separate vectors for a word's content and its position.
- **GPT** and **GPT-2** (OpenAI): decoders trained to predict the next token (8.5).
- Others: **T5** (Google, text-to-text, 8.7), **BART** (Meta AI) and **PEGASUS** (Google) for summarization and generation, and the decoder-only families **LLaMA** (Meta), **Mistral** (Mistral AI) and **Gemma** (Google).

## Code: load a pre-trained model by name

```python
# pip install transformers torch
from transformers import AutoTokenizer, AutoModel

name = "google-bert/bert-base-uncased"          # any model name from the Hub
tokenizer = AutoTokenizer.from_pretrained(name)
model = AutoModel.from_pretrained(name)          # downloads the weights once

inputs = tokenizer("Pre-trained models save time.", return_tensors="pt")
outputs = model(**inputs)
print(outputs.last_hidden_state.shape)           # (1, number_of_tokens, 768)
```

The output is one 768-number vector for every token. A task model puts a small layer (a **head**) on top of these vectors.

**Update:** transformers 5 is PyTorch-only. The TensorFlow classes (`TFAutoModel`, `TFBertModel` and so on) were removed.

## Remember for exams

- Encoder-only = understanding (BERT). Decoder-only = generation (GPT). Encoder-decoder = text-to-text (T5, BART).
- Pre-training is self-supervised on unlabeled text. Fine-tuning is supervised, on a small labeled set.
- ALBERT: shared parameters. ELECTRA: replaced token detection. DeBERTa: disentangled attention.

---

Source: [PreTrained Models in Natural Language Processing (NLP)](https://www.geeksforgeeks.org/nlp/pre-trained-models-in-natural-language-processing-nlp/)

[Chapter 8 home](README.md) | Next: [8.2 BERT](02-bert.md)
