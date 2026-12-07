# 8.5 GPT

> **In one line:** **GPT** (Generative Pre-trained Transformer) is OpenAI's family of **decoder-only** Transformers that learn to predict the next token, which lets them write text.

## Simple idea

Think of the word suggestions on a phone keyboard, made far bigger and smarter. It reads what you typed so far and guesses the next word. Then it adds that word and guesses again, and again, until the text is done.

## Key points

- GPT is a stack of Transformer **decoder** blocks (GfG's example: 12 blocks). Each block has **masked (causal) self-attention**: a token can look only at the tokens before it, never ahead.
- Pre-training task: **causal language modeling**, which means predicting the next token from all earlier ones. It is the n-gram idea (see 4.4) with the whole history instead of 1 or 2 words.
- It generates **autoregressively**: predict a token, add it to the input, predict again.
- Two stages (GfG): **pre-training** on huge text, then **fine-tuning**, which can use human feedback so the answers match what people want.
- GPT-2 uses a **byte-level BPE** tokenizer.
- Risks (GfG): it copies bias from its training data, it can write convincing but false text, big models need a lot of compute, and its reasoning is hard to explain.

## Inside one decoder block (as GfG lists it)

```text
tokens -> embeddings + positions
  -> [ LayerNorm -> masked multi-head self-attention -> add & norm
       -> feed-forward (Linear -> GELU -> Linear) -> add & norm ]  x N blocks
  -> final LayerNorm -> Linear (vocabulary size) -> softmax -> next-token probabilities
```

## How GPT grew (as GfG describes)

| Version | Year | What it added |
|---|---|---|
| GPT | 2018 | Pre-training + fine-tuning for language tasks |
| GPT-2 | 2019 | Larger, more coherent text generation |
| GPT-3 | 2020 | Much larger. **Few-shot** and **zero-shot** learning from the prompt alone |

GfG's timeline goes on with later versions (better reasoning, longer context, images). These change fast, so check current sources for them.

## Zero-shot and few-shot prompting

- **Zero-shot**: only an instruction, no examples.
- **Few-shot**: a few worked examples in the prompt. The model copies the pattern. Its weights do not change.

```text
Translate English to French:
sea otter => loutre de mer
peppermint => menthe poivrée
cheese =>
```

A good model continues the pattern with "fromage".

## Code: text generation with GPT-2

```python
# pip install transformers torch
from transformers import pipeline

generator = pipeline("text-generation", model="openai-community/gpt2")
outputs = generator("Natural language processing is", max_new_tokens=20,
                    do_sample=True, num_return_sequences=2)
for out in outputs:
    print(out["generated_text"])
```

It prints two different continuations of the prompt. With `do_sample=True` the text is random, so it changes on every run. With `do_sample=False` (and one sequence) the model always takes the most likely next token (greedy), so the output is the same each time, but it often repeats itself.

## BERT vs GPT

| Feature | BERT | GPT |
|---|---|---|
| Architecture | Transformer encoder | Transformer decoder |
| Reads | Both directions | Left to right (autoregressive) |
| Pre-training | MLM + NSP | Next-token prediction |
| Main use | Understanding | Generation |
| Typical tasks | Classification, NER, QA | Writing, dialogue, summarization |

## Remember for exams

- GPT = decoder-only + causal mask + next-token prediction. It generates one token at a time.
- Few-shot learning (GPT-3): examples in the prompt, no weight updates.
- BERT understands (bidirectional encoder). GPT generates (left-to-right decoder).

---

Source: [Introduction to Generative Pre-trained Transformer (GPT)](https://www.geeksforgeeks.org/artificial-intelligence/introduction-to-generative-pre-trained-transformer-gpt/)

Previous: [8.4 DistilBERT](04-distilbert.md) | [Chapter 8 home](README.md) | Next: [8.6 Transformer-XL](06-transformer-xl.md)
