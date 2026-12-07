# 8.3 RoBERTa

> **In one line:** **RoBERTa** (Robustly Optimized BERT Pretraining Approach) keeps BERT's architecture but trains it with a better recipe. It was made by Facebook AI (now Meta AI).

## Simple idea

Same student, same brain, better study habits. The student studies longer, from many more books, gets fresh practice questions every time, and skips an exercise that did not help. The brain did not change. The results did.

## Key points

- RoBERTa is an **encoder-only** Transformer with the **same layers as BERT** (8.2). Only the pre-training changed.
- **Dynamic masking**: a new random mask is chosen each time a sentence is shown. BERT used **static masking**: the masks were fixed once, during data preparation.
- **No NSP**: the Next Sentence Prediction task was dropped. RoBERTa trains with **MLM only**.
- **More data**: BERT used BookCorpus and Wikipedia. RoBERTa adds much more text, such as Common Crawl news and OpenWebText.
- **Bigger batches, longer training**: more steps with larger batches.
- **Byte-level BPE** tokenizer (the GPT-2 style), instead of BERT's WordPiece. Its special tokens are `<s>`, `</s>` and `<mask>`, instead of `[CLS]`, `[SEP]` and `[MASK]`.
- Result: usually higher accuracy than BERT on benchmarks, but pre-training costs more compute. Like BERT, it cannot generate free text.

## Static vs dynamic masking

```text
Static (BERT)        pass 1: The [MASK] sat on the mat.   pass 2: The [MASK] sat on the mat.
Dynamic (RoBERTa)    pass 1: The [MASK] sat on the mat.   pass 2: The cat sat on the [MASK].
```

With dynamic masking the model sees many different blanks in the same sentence, so it learns more from the same data.

## BERT vs RoBERTa

| Feature | BERT | RoBERTa |
|---|---|---|
| Architecture | Transformer encoder | Same encoder |
| Training tasks | MLM + NSP | MLM only |
| Masking | Static | Dynamic |
| Data | BookCorpus + Wikipedia | Much larger (adds Common Crawl news, OpenWebText) |
| Batches and steps | Smaller, fewer | Larger, more |
| Tokenizer | WordPiece | Byte-level BPE |
| Pre-training cost | Lower | Higher |

## Code: sentiment with a RoBERTa model

```python
# pip install transformers torch
from transformers import pipeline

classifier = pipeline("sentiment-analysis",
                      model="cardiffnlp/twitter-roberta-base-sentiment")
print(classifier("The movie was absolutely fantastic!"))
```

GfG's run prints `[{'label': 'LABEL_2', 'score': 0.99...}]`. This model was fine-tuned on tweets and has **three** labels: `LABEL_0` = negative, `LABEL_1` = neutral, `LABEL_2` = positive.

**Update:** GfG says LABEL 0 is negative and LABEL 1 is positive. For this model, the positive label is `LABEL_2`, as GfG's own output shows.

Uses (GfG): sentiment analysis, text classification, NER, question answering and natural language inference (does sentence A imply sentence B, contradict it, or neither?).

## Remember for exams

- RoBERTa did **not** change BERT's architecture. It changed the training: dynamic masking, no NSP, more data, bigger batches, longer training, byte-level BPE.
- Static masking: masks fixed once. Dynamic masking: new masks each time.
- RoBERTa's mask token is `<mask>`, not `[MASK]`.

---

Source: [Introduction of RoBERTa Model](https://www.geeksforgeeks.org/machine-learning/overview-of-roberta-model/)

Previous: [8.2 BERT](02-bert.md) | [Chapter 8 home](README.md) | Next: [8.4 DistilBERT](04-distilbert.md)
