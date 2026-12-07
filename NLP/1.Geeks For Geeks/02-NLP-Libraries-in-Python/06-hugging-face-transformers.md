# 2.6 Hugging Face Transformers

> **In one line:** **Hugging Face Transformers** is an open-source Python library that downloads **pre-trained transformer models** (BERT, GPT-2, T5 and many more) from the **Hugging Face Hub** and runs them with a few lines of code.

## Simple idea

Building a large language model yourself is like building a car from raw metal. Hugging Face is a car rental shop: ready models wait on the shelf (the Hub), and `pipeline()` hands you the keys. You can also tune a car for your own road (fine-tuning, 8.8).

## Key points

- Install: `pip install transformers torch`. Models download on first use and are then cached.
- **Tokenizers** turn text into token ids, with padding, truncation and **attention masks**. Each model needs its own tokenizer.
- **`pipeline()`** joins tokenizer, model and post-processing in one call. **Auto classes** (`AutoTokenizer`, `AutoModel`, `AutoModelFor...`) load the right class for any model name.
- **Model Hub**: a shared store of pre-trained and fine-tuned models for text, vision and audio. **Datasets** is a sister library for data. **Spaces** host model demos.
- A free account (sign up on the website) is needed to upload models or make Spaces, not to download public models.

**Update:** GfG says the library supports PyTorch, TensorFlow and JAX. Since transformers 5 it is **PyTorch only**: classes such as `TFAutoModel` are gone.

## Code: a pipeline

```python
from transformers import pipeline
clf = pipeline("sentiment-analysis",
               model="distilbert/distilbert-base-uncased-finetuned-sst-2-english")
print(clf(["I love this phone.", "The battery is terrible."]))
```

It prints one dict per text with a `label` (POSITIVE or NEGATIVE) and a `score` (the model's confidence, 0 to 1). Naming the model fixes which one you get. Without it, the pipeline picks a default and warns you.

| Pipeline task (transformers 5) | Does |
|---|---|
| `text-classification` (alias `sentiment-analysis`) | Label a whole text |
| `token-classification` (alias `ner`) | Label each token, such as entities |
| `fill-mask` | Guess a hidden word (BERT style) |
| `text-generation` | Continue text or chat (GPT style) |
| `zero-shot-classification` | Pick a label you name at run time |
| `feature-extraction` | Return the vectors |

**Update:** The `summarization`, `translation` (including `translation_en_to_fr`), `text2text-generation` and `question-answering` pipelines were **removed** in transformers 5. The error says to use `text-generation` with a chat model instead. Seq2seq models (T5, BART, MarianMT) still work through `AutoModelForSeq2SeqLM` (below).

## Code: AutoTokenizer and AutoModel

```python
from transformers import AutoTokenizer, AutoModel
name = "google-bert/bert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(name)
model = AutoModel.from_pretrained(name)
inputs = tokenizer("NLP is fun.", return_tensors="pt")      # ids + attention mask
print(tokenizer.convert_ids_to_tokens(inputs["input_ids"][0]))
print(model(**inputs).last_hidden_state.shape)             # (1, number of tokens, 768)
```

The tokens start with `[CLS]` and end with `[SEP]`. BERT-base gives one **768-number vector** per token: a contextual embedding (8.2).

## Code: seq2seq without the removed pipelines

```python
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
name = "google-t5/t5-small"
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForSeq2SeqLM.from_pretrained(name)
ids = tok("summarize: " + long_text, return_tensors="pt").input_ids   # long_text = your article
out = model.generate(ids, max_new_tokens=40)
print(tok.decode(out[0], skip_special_tokens=True))      # a short summary
```

T5 picks the task from a text prefix such as "summarize: " (8.7).

## Good for, not good for

- **Good for:** top accuracy on classification (sentiment, spam), NER, question answering, generation and summarization (GfG names GPT-2, GPT-Neo, GPT-J and T5), and fine-tuning on your own data.
- **Not good for:** weak hardware. Big models need a lot of memory and compute, and scaling them is costly. Community models vary in quality, so check the model card first.

**Used later in:** [Chapter 8](../08-Pre-Trained-Language-Models/README.md) (BERT, RoBERTa, DistilBERT, T5, fine-tuning), relation extraction (10.3), translation (10.5), summarization and generation (11.1, 11.3, 11.5).

## Remember for exams

- `pipeline()` = quickest start. Auto classes = full control.
- Transformers 5 is PyTorch only, and the summarization, translation, text2text and question-answering pipelines are gone.
- Seq2seq models: `AutoModelForSeq2SeqLM` + `model.generate()`.

---

Source: [Introduction to Hugging Face Transformers](https://www.geeksforgeeks.org/artificial-intelligence/introduction-to-hugging-face-transformers/)

Previous: [2.5 Gensim](05-gensim.md) | [Chapter 2 home](README.md) | Next: [2.7 Summary and Practice](07-summary-and-practice.md)
