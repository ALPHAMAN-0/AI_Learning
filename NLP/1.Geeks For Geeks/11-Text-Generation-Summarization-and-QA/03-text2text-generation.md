# 11.3 Text-to-Text Generation with Hugging Face

> **In one line:** **Text-to-text generation** treats every task as "text in, text out": a seq2seq model such as **T5** or **FLAN-T5** reads a prompt like `"summarize: ..."` and writes the answer as text.

## Simple idea

An office has one clever assistant. Each note you hand her has a sticky label on top: "translate", "summarize", "make a question". She reads the label, then writes the result. One model, many jobs, and the instruction picks the job.

## Key points

- Tasks: translation, summarization, paraphrasing, answering questions from a context, sentiment labels, question generation, grammar correction.
- The model is an **encoder-decoder** (seq2seq, 7.6): the encoder reads the prompt, the decoder writes the output token by token.
- **FLAN** models (FLAN-T5, FLAN-UL2) are **instruction-tuned**: they were fine-tuned on many tasks written as instructions, so they follow plain prompts better than the original T5.
- GfG uses `google/flan-ul2`, a very large all-purpose model. Other models GfG lists: `t5-base`, `google/flan-t5-small`, `google/flan-t5-xxl`, `facebook/bart-large`, `facebook/bart-large-cnn` (summaries), `facebook/mbart-large-50-many-to-many-mmt` (many languages), `Vamsi/T5_Paraphrase_Paws` (paraphrases), `pszemraj/grammar-correction`. On a laptop, start with `google/flan-t5-small` or `flan-t5-base`.
- Move the model to a GPU when there is one: it is much faster.

## Code (transformers 5)

```python
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

model_name = "google/flan-t5-small"          # GfG: "google/flan-ul2" (much larger)
device = "cuda" if torch.cuda.is_available() else "cpu"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(device)

def generate_text(task_prefix, input_text, max_new_tokens=64, num_beams=4):
    inputs = tokenizer(f"{task_prefix}: {input_text}", return_tensors="pt").to(device)
    out = model.generate(**inputs, max_new_tokens=max_new_tokens, num_beams=num_beams,
                         early_stopping=True, no_repeat_ngram_size=2)
    return tokenizer.decode(out[0], skip_special_tokens=True)

print(generate_text("paraphrase", "This library makes advanced AI accessible to everyone."))
```

- `num_beams=4`: beam search keeps the 4 best partial outputs at each step.
- `no_repeat_ngram_size=2`: no pair of words may appear twice, which stops loops like "the the the".
- `skip_special_tokens=True`: drops markers such as `</s>` and the padding token from the text.

## Prompts and GfG's outputs (flan-ul2)

| Task | Prefix | Input (short) | GfG's output |
|---|---|---|---|
| Summarization | `summarize` | "Natural language processing is a rapidly growing field..." | "Natural language processing enables machines to understand human language." |
| Translation | `translate French to English` | "La bibliothèque HuggingFace Transformers..." | "The HuggingFace Transformers library offers powerful AI models, allowing rapid experimentation and deployment." |
| Paraphrase | `paraphrase` | "This library makes advanced AI accessible to everyone." | "This library allows everyone to use advanced AI." |
| Question generation | `generate question` | "The mitochondria is the powerhouse of the cell." | "What is the powerhouse of the cell?" |
| Sentiment | `sst2 sentence` | "I had an amazing experience with the new smartphone" | "positive" |

(GfG's printed translation also starts with an echo of the prefix.) `sst2 sentence:` is the prefix T5 was trained with for the SST-2 sentiment task. A small model such as `flan-t5-small` gives weaker answers than flan-ul2.

**Update:** transformers 5 **removed** `pipeline("text2text-generation")`, together with the `summarization`, `translation` and `question-answering` pipelines. The library now says to use the `text-generation` pipeline with a chat model instead. Loading the model with `AutoModelForSeq2SeqLM` and calling `generate`, as GfG does here, still works.

## Remember for exams

- Text-to-text = one seq2seq model, and the prompt prefix chooses the task.
- Instruction-tuned (FLAN) models follow new kinds of prompts better than plain T5.
- `no_repeat_ngram_size` blocks repeated phrases. `num_beams` sets the beam width.

---

Source: [Text2Text Generations using HuggingFace Model](https://www.geeksforgeeks.org/nlp/text2text-generations-using-huggingface-model/)

Previous: [11.2 Text Summarization with Sumy](02-summarization-with-sumy.md) | [Chapter 11 home](README.md) | Next: [11.4 Text Generation with an LSTM](04-text-generation-with-lstm.md)
