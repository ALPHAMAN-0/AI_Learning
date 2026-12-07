# 11.1 Text Summarization with Hugging Face

> **In one line:** **Text summarization** turns a long text into a short one that keeps the key points. With Hugging Face you load a pre-trained seq2seq model (T5, BART) and let it **generate** the summary.

## Simple idea

Two students summarize a chapter. One copies the three most important sentences with a highlighter: that is **extractive**. The other closes the book and writes the main idea in her own words: that is **abstractive**. Hugging Face models such as T5 and BART work like the second student.

## Key points

- **Extractive**: pick important sentences from the text as they are (Sumy, 11.2). **Abstractive**: write new sentences with the same meaning (this note).
- GfG uses **T5** (`t5-small`). T5 treats every task as text in, text out (8.7), and the prefix `"summarize: "` tells it which task to do. Without the prefix it does not clearly know it should summarize.
- Flow: tokenize (text -> ids, cut at 512 tokens) -> `generate` (new ids) -> `decode` (ids -> text, skipping special tokens).
- `facebook/bart-large-cnn` is BART fine-tuned on news summaries. It needs no prefix.
- Install: `pip install transformers torch`. transformers 5 runs on PyTorch only.

## Extractive vs abstractive

| | Extractive | Abstractive |
|---|---|---|
| Output | sentences copied from the text | new sentences |
| Tools | Sumy: Luhn, LSA, LexRank (11.2) | T5, BART |
| Grammar | always real sentences, may read choppy | fluent |
| Risk | may miss links between ideas | may add facts that are not in the text (**hallucination**) |
| Cost | cheap, no GPU | needs a large model |

## Code (transformers 5)

```python
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

model_name = "t5-small"            # or "facebook/bart-large-cnn" (then drop the prefix)
tokenizer = AutoTokenizer.from_pretrained(model_name)      # downloads on first use
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

text = ("Artificial Intelligence is transforming industries across the globe. From healthcare "
        "to finance, AI systems are automating processes, analyzing data and improving decision "
        "making. Organizations are investing heavily in AI research, though ethical and privacy "
        "challenges remain.")
inputs = tokenizer("summarize: " + text, return_tensors="pt", max_length=512, truncation=True)
ids = model.generate(**inputs, max_new_tokens=60, min_new_tokens=20,
                     num_beams=4, length_penalty=2.0, early_stopping=True)
print(tokenizer.decode(ids[0], skip_special_tokens=True))
```

GfG's run prints a two-sentence summary built from the input's key phrases: AI automating processes and analyzing data, heavy investment in AI research, and the ethical and privacy challenges. GfG's own classes, `T5Tokenizer` and `T5ForConditionalGeneration`, still work. The `Auto` classes simply pick the right class from the model name.

## Generation options

- `max_new_tokens` / `min_new_tokens`: the longest and shortest summary, in tokens. GfG uses `max_length=60, min_length=20`, which also still work.
- `num_beams=4`: **beam search**. At each step keep the 4 best partial summaries, not just the single best word.
- `length_penalty=2.0`: with beam search, values above 0 favour longer outputs, values below 0 favour shorter ones.
- `early_stopping=True`: stop as soon as 4 finished candidates exist.

**Update:** Many older tutorials use the one-line `pipeline("summarization")`. transformers 5 **removed** that pipeline: it now raises an error that says to use the `text-generation` pipeline with a chat model. Load the model with `AutoModelForSeq2SeqLM` and call `generate`, as above, or ask a chat model to "Summarize: ...".

## Remember for exams

- Extractive = select sentences. Abstractive = generate new sentences.
- T5 needs a task prefix (`"summarize: "`). BART-CNN does not.
- `num_beams` = beam width. `max_new_tokens` = cap on the output length.

---

Source: [Text Summarization using HuggingFace Model](https://www.geeksforgeeks.org/nlp/text-summarizations-using-huggingface-model/)

[Chapter 11 home](README.md) | Next: [11.2 Text Summarization with Sumy](02-summarization-with-sumy.md)
