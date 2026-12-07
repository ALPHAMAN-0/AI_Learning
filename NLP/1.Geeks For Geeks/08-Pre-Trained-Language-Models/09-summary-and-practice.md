# 8.9 Summary and Practice

## Quick summary

- A **pre-trained model** learns language from huge unlabeled text (**self-supervised**), then is **fine-tuned** on a small labeled set for one task.
- Three families: **encoder-only** (BERT: understanding), **decoder-only** (GPT: generation), **encoder-decoder** (T5, BART: text in, text out).
- **BERT**: bidirectional encoder, pre-trained with **MLM** (15% of tokens chosen) and **NSP**. Uses [CLS], [SEP] and WordPiece. Base: 12 layers, 768 hidden, about 110M parameters. Large: 24 layers, 1024 hidden, about 340M. Max 512 tokens.
- BERT's vectors are **contextual**: the same word gets a different vector in a different sentence.
- **RoBERTa**: same architecture as BERT, better training: **dynamic masking**, no NSP, more data, bigger batches, longer training, byte-level BPE.
- **DistilBERT**: **knowledge distillation** from a BERT teacher into a 6-layer student. About 66M parameters vs 110M (GfG), faster, slightly less accurate.
- Distillation uses the teacher's **soft targets**. A higher softmax **temperature** makes them softer.
- **GPT**: decoder-only, **causal (masked) self-attention**, next-token prediction, generates one token at a time.
- GPT (2018) -> GPT-2 (2019) -> GPT-3 (2020, **few-shot** and **zero-shot** learning from the prompt).
- **Transformer-XL**: **segment-level recurrence** (memory of the previous segment, with stop-gradient) and **relative positional encoding**. It fixes context fragmentation. It was removed from the transformers library.
- **T5**: encoder-decoder, every task is **text-to-text** with a **prefix** ("summarize:", "translate English to German:"). Pre-trained on **C4** with **span corruption**.
- In transformers 5, run T5, BART and MarianMT with `AutoModelForSeq2SeqLM` + `generate()`. The summarization and translation pipelines were removed. The library is PyTorch-only.
- **Feature extraction** freezes the body and trains only the head. **Full fine-tuning** trains every layer. Use a small learning rate (about 2e-5).

## Practice questions

1. A BERT input has 200 tokens. How many tokens are chosen for MLM, and how many of those become `[MASK]`, a random token, or stay unchanged?
   **Answer:** 15% of 200 = **30** tokens. Of these, 80% = **24** become [MASK], 10% = **3** become a random token, and 10% = **3** stay unchanged.
2. Using GfG's numbers (BERT-Base 110M, DistilBERT 66M parameters), how much smaller is DistilBERT?
   **Answer:** (110 - 66) / 110 = 44 / 110 = **40% smaller**. DistilBERT keeps 60% of the parameters.
3. A teacher gives logits z = [2, 1, 0]. Find the soft targets at temperature T = 2.
   **Answer:** exp(1) = 2.718, exp(0.5) = 1.649, exp(0) = 1. Sum = 5.367. Probabilities = **0.506, 0.307, 0.186**. (At T = 1 they are 0.665, 0.245, 0.090, so T = 2 is softer.)
4. BERT-Base reads one sentence that becomes 11 tokens with [CLS] and [SEP]. What is the shape of `last_hidden_state`?
   **Answer:** **(1, 11, 768)**: 1 sentence, 11 tokens, 768 numbers per token.
5. True or false: RoBERTa adds new layers to BERT.
   **Answer:** **False.** RoBERTa keeps BERT's architecture. It only changes the training (dynamic masking, no NSP, more data, bigger batches).
6. Which model would you pick: (a) sentiment on a phone, (b) continuing a story, (c) "summarize:" and "translate:" with one model, (d) a language model that must use very long context?
   **Answer:** (a) **DistilBERT** (small and fast). (b) **GPT** (decoder, generates text). (c) **T5** (text-to-text with prefixes). (d) **Transformer-XL** (memory across segments).
7. Spot the bug in transformers 5: `pipeline("translation_en_to_de", model="google-t5/t5-small")`.
   **Answer:** The translation pipeline was **removed**, so this raises an error. Load `AutoTokenizer` and `AutoModelForSeq2SeqLM`, add the prefix "translate English to German:", and call `model.generate()`.
8. In Transformer-XL, why is a stop-gradient put on the memory?
   **Answer:** So training does not backpropagate into earlier segments. The memory gives context, but training cost and memory use stay bounded.
9. What does T5 learn from the input "The <extra_id_0> walks in <extra_id_1> park"?
   **Answer:** To write the missing spans: "<extra_id_0> cute dog <extra_id_1> the <extra_id_2>". This is **span corruption**.
10. You have 300 labeled legal emails and little GPU time. Feature extraction or full fine-tuning? What learning rate?
    **Answer:** Start with **feature extraction** (freeze the body, train only the head) or freeze just the lower layers, because the data and compute are small. Keep the learning rate small, about **2e-5**, for any pre-trained layers you do train, so the model does not forget what it learned.

---

Source: [Natural Language Processing (NLP) Tutorial](https://www.geeksforgeeks.org/nlp/natural-language-processing-nlp-tutorial/)

Previous: [8.8 Transfer Learning and Fine-Tuning](08-transfer-learning-and-fine-tuning.md) | [Chapter 8 home](README.md) | Next chapter: [Chapter 9: Text Classification and Sentiment Analysis](../09-Text-Classification-and-Sentiment-Analysis/README.md)
