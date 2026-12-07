# 8.2 BERT

> **In one line:** **BERT** (Bidirectional Encoder Representations from Transformers) is Google's encoder-only Transformer that reads a sentence in both directions at once and gives every token a vector that depends on its context.

## Simple idea

Think of a fill-in-the-blank exercise: "The cat is ___ on the mat." You look at the words before and after the blank to guess it. BERT practises millions of such blanks, so it learns how words fit their context.

## Key points

- BERT is a stack of Transformer **encoder** layers only: multi-head self-attention and a feed-forward network, each with a residual connection and layer normalization (see 7.7).
- **Bidirectional**: every token looks at the words on its left and on its right.
- Each input token gets three embeddings added together: **token** (which word), **segment** (sentence A or B) and **position** (where it is).
- The vectors are **contextual**: "bank" in "money in the bank" and in "the river bank" gets two different vectors. Word2Vec gives one fixed vector per word (see 5.1).
- BERT is then **fine-tuned** for downstream tasks (classification, NER, question answering) with a small output layer on top (8.8).
- Limits: at most **512 tokens** per input, and it is not built to generate free text.

## Input format and WordPiece

```text
One sentence:  [CLS] The cat is sleeping . [SEP]
Two sentences: [CLS] The cat is sleeping . [SEP] It is on the mat . [SEP]
```

- **[CLS]** comes first. Its final vector stands for the whole input, so it is used for classification.
- **[SEP]** ends a sentence or separates two sentences.
- **WordPiece** splits words that are not in the vocabulary into pieces. `##` marks a piece that continues a word.

## Pre-training tasks

1. **Masked Language Modeling (MLM)**: BERT picks **15%** of the tokens. Of these, 80% become `[MASK]`, 10% become a random token and 10% stay the same. BERT must predict the original token from both sides. Example: "The cat is [MASK] on the mat." gives "sleeping".
2. **Next Sentence Prediction (NSP)**: BERT gets sentences A and B and predicts **IsNext** (B really followed A) or **NotNext** (B was taken from elsewhere). Example: "The student went to the library." then "She borrowed a book." is IsNext.

## BERT-Base vs BERT-Large (numbers from GfG)

| Size | Encoder layers | Attention heads | Hidden size | Parameters |
|---|---|---|---|---|
| BERT-Base | 12 | 12 | 768 | about 110 million |
| BERT-Large | 24 | 16 | 1024 | about 340 million |

## Code: fill the blank and see WordPiece

```python
# pip install transformers torch
from transformers import pipeline, AutoTokenizer

unmasker = pipeline("fill-mask", model="google-bert/bert-base-uncased")
for guess in unmasker("The cat is [MASK] on the mat.", top_k=3):
    print(guess["token_str"], round(guess["score"], 3))

tok = AutoTokenizer.from_pretrained("google-bert/bert-base-cased")
print(tok.tokenize("BERT understands language context."))
```

The first part prints the 3 most likely words for the blank, best first, each with a score between 0 and 1. GfG's run of the tokenizer prints `['B', '##ER', '##T', 'understands', 'language', 'context', '.']`: "BERT" is not in the cased vocabulary, so it is split into three pieces.

GfG also runs `BertModel` on "BERT understands the context of words." and gets `last_hidden_state` of shape `[1, 11, 768]`: 1 sentence, 11 tokens (with [CLS] and [SEP]), 768 numbers per token. (GfG's text says 9 tokens, but its shape shows 11.)

## Remember for exams

- BERT = encoder-only, bidirectional, pre-trained with MLM + NSP. GPT = decoder-only, left to right, next-token prediction (8.5).
- MLM picks 15% of tokens (80% [MASK], 10% random, 10% unchanged). [CLS] is used for classification, [SEP] separates sentences.
- Base: 12 layers, 768 hidden, about 110M parameters. Large: 24 layers, 1024 hidden, about 340M. Both take up to 512 tokens.

---

Source: [BERT Model - NLP](https://www.geeksforgeeks.org/nlp/explanation-of-bert-model-nlp/)

Previous: [8.1 Pre-Trained Models: An Overview](01-pre-trained-models-overview.md) | [Chapter 8 home](README.md) | Next: [8.3 RoBERTa](03-roberta.md)
