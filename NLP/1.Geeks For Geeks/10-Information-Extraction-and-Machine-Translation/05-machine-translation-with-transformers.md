# 10.5 Machine Translation with Transformers

> **In one line:** **Neural machine translation (NMT)** with a Transformer uses an **encoder** to read the whole source sentence and a **decoder** to write the translation one token at a time, looking back at the source at every step.

## Simple idea

Two interpreters work as a team. The first listens to the whole English sentence and writes detailed notes (the encoder). The second writes the Hindi sentence word by word, and checks the notes before each word (the decoder with cross-attention).

## Key points

- **Encoder**: self-attention over the whole source sentence, so each word's vector knows its context (see 7.7).
- **Decoder**: masked self-attention over the words written so far, plus **cross-attention** to the encoder's vectors. It predicts the next token and stops at an end token.
- It reads the whole sentence at once, so it trains faster than an RNN seq2seq model (see 7.6) and handles words that are far apart.
- Output is chosen with greedy search or **beam search** (`num_beams`).
- Ready-made models: **Helsinki-NLP opus-mt** (MarianMT models), one model per language pair: `opus-mt-en-de` (English to German), `opus-mt-en-hi` (English to Hindi), `opus-mt-fr-en` (French to English).
- Quality is measured with **BLEU** (10.4). GfG uses the sacreBLEU version.
- A ready model can be **fine-tuned** on your own parallel data (GfG uses the IITB English-Hindi dataset).

## SMT vs NMT

| | Statistical MT (10.4) | Neural MT (Transformer) |
|---|---|---|
| Model | Separate parts: translation model, language model, reordering, decoder | One network trained end to end |
| Unit | Words and phrases | Subword tokens, with the whole sentence as context |
| Output | Often choppy | Much more fluent |
| Needs | Parallel + plain target text | Large parallel corpus and GPUs |

## Code: translate English to German with MarianMT

```python
# pip install transformers torch sentencepiece
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

name = "Helsinki-NLP/opus-mt-en-de"                       # English -> German
tokenizer = AutoTokenizer.from_pretrained(name)
model = AutoModelForSeq2SeqLM.from_pretrained(name)       # loads a MarianMTModel

batch = tokenizer(["I am a small frog.", "Where is the bus stop?"],
                  return_tensors="pt", padding=True)
out = model.generate(**batch, max_new_tokens=60, num_beams=4)
print(tokenizer.batch_decode(out, skip_special_tokens=True))
```

It prints a list of two German sentences. (The transformers docs give "Ich bin ein kleiner Frosch." as the reference German for the first one.) For English to Hindi, change the name to `Helsinki-NLP/opus-mt-en-hi`, as GfG does.

GfG's test sentence shows why fine-tuning helps. The ready model writes fluent Hindi, but it garbles the person's name and translates "President" (of an association) with the word for a country's president.

## Fine-tuning (GfG's steps, in short)

1. Load the parallel data: `load_dataset("cfilt/iitb-english-hindi")` from the `datasets` library.
2. Tokenize the pairs: `tokenizer(english, text_target=hindi, max_length=256, truncation=True)`.
3. `DataCollatorForSeq2Seq(tokenizer, model=model)` pads the inputs and the labels in each batch.
4. Optionally freeze the lower encoder and decoder layers (8.8).
5. Train with `Seq2SeqTrainingArguments(..., predict_with_generate=True)` and `Seq2SeqTrainer`, scoring with `evaluate.load("sacrebleu")`.
6. Translate with `model.generate()`. GfG wraps this in a small Gradio web app.

**Update:** GfG tokenizes the Hindi targets like normal input. Pass them as `text_target=...` so Marian uses its target-language vocabulary.

## Old code you may still see

```python
from transformers import pipeline
translator = pipeline("translation_en_to_de")       # old: works only before transformers 5
```

**Update:** transformers 5 removed the `translation` pipelines (including `translation_xx_to_yy`), so this line now raises an error. The error suggests the `text-generation` pipeline with a chat model. For a translation model like MarianMT, use `AutoTokenizer` + `AutoModelForSeq2SeqLM` + `generate()` as above. Old TensorFlow code (`TFAutoModelForSeq2SeqLM`, `TFMarianMTModel`) fails too: the library is PyTorch-only.

## Remember for exams

- NMT = encoder (reads the source) + decoder (writes the target) + cross-attention (the link between them).
- MarianMT / opus-mt: one ready model per language pair, loaded with `AutoModelForSeq2SeqLM`.
- The translation pipeline is gone in transformers 5. Use `model.generate()`. Evaluate with BLEU.

---

Source: [Machine Translation with Transformer in Python](https://www.geeksforgeeks.org/nlp/machine-translation-with-transformer-in-python/)

Previous: [10.4 Statistical Machine Translation](04-statistical-machine-translation.md) | [Chapter 10 home](README.md) | Next: [10.6 Summary and Practice](06-summary-and-practice.md)
