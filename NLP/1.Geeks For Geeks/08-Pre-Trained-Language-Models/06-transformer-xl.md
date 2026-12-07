# 8.6 Transformer-XL

> **In one line:** **Transformer-XL** (extra long) is a Transformer language model that keeps the hidden states of the previous text segment as **memory**, so it can use context beyond a fixed length.

## Simple idea

You read a long novel one chapter at a time. When chapter 2 says "she", you still remember from chapter 1 that "she" is Alice. A plain Transformer reads each chapter with no memory of the last one. Transformer-XL carries its notes from the last chapter into the next.

## Key points

- A plain Transformer language model cuts long text into **fixed-length segments** and reads each one alone. Words cannot use context from an earlier segment. This is called **context fragmentation**.
- The plain model is also slow at evaluation: it recomputes earlier text again for each new segment.
- Fix 1: **segment-level recurrence**. The hidden states of the previous segment are stored as memory and reused while reading the current segment.
- A **stop-gradient** is put on the memory: training does not backpropagate into the old segment, so training stays affordable.
- Fix 2: **relative positional encoding**. Attention uses the distance between two tokens (i - j), not their absolute positions. Absolute positions would clash, because the memory and the current segment would both have positions 1, 2, 3...
- Gains (GfG): longer-range dependencies, less fragmentation and faster evaluation. Costs: extra memory for the stored states and a more complex model.

## Example (from GfG)

```text
Segment 1: "Alice visited the library yesterday. She borrowed a book."
Segment 2: "Later, she started reading it."
```

In segment 2, "she" means Alice and "it" means the book. A plain Transformer cannot see segment 1 here. Transformer-XL can, through its memory.

## How the memory works

```text
h_ext = concat( SG(h_prev), h_curr )     joined along the sequence length
Q = h_curr x Wq        K = h_ext x Wk        V = h_ext x Wv
```

- h_prev, h_curr = hidden states (L x D) of the previous and the current segment, from layer n - 1.
- L = segment length, D = hidden size, SG = stop-gradient (no training signal flows back into the memory).
- Wq, Wk, Wv = learned weight matrices for queries, keys and values.
- **Queries** come only from the current segment. **Keys and values** come from memory + current segment.
- During training, the memory holds one earlier segment. During evaluation, the memory is reused from segment to segment, so nothing is recomputed.

**Update:** GfG's formula puts SG on both parts. Only the memory (the previous segment) gets the stop-gradient. The current segment is trained as usual.

## Relative positions: four parts of the attention score

The score between token i and token j adds up four terms:

1. **Content-based addressing**: how related the two words' meanings are.
2. **Content-dependent positional bias**: the meaning of word i combined with the distance i - j.
3. **Global content bias** (a learned vector u): some words are worth attending to anywhere.
4. **Global positional bias** (a learned vector v): some distances are worth attending to for any word.

**Update:** Transformer-XL was removed from the Hugging Face transformers library, so this note has no library code. Its two ideas live on: for example, XLNet (still in the library) reuses both.

## Remember for exams

- Two ideas: **segment-level recurrence** (memory with stop-gradient) and **relative positional encoding**.
- It solves context fragmentation and the fixed-length context limit, and it evaluates faster.
- Queries come from the current segment only. Keys and values come from memory + current segment.

---

Source: [Transformer XL Beyond a Fixed-Length Context](https://www.geeksforgeeks.org/nlp/trasformer-xl-beyond-a-fixed-length-context/)

Previous: [8.5 GPT](05-gpt.md) | [Chapter 8 home](README.md) | Next: [8.7 T5 (Text-to-Text Transfer Transformer)](07-t5.md)
