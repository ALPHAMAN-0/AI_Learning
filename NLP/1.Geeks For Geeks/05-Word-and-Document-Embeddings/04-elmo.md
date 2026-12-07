# 5.4 ELMo: Contextual Embeddings

> **In one line:** **ELMo** (Embeddings from Language Models) gives each word a **contextual embedding**: a vector computed from the whole sentence by a deep **bidirectional LSTM language model**, so the same word gets different vectors in different sentences.

## Simple idea

"Bank" means one thing in "The bank approved the loan" and another in "He sat on the bank of the river". A static embedding (5.1 to 5.3) is like a dictionary that prints only one meaning per word. ELMo reads the whole sentence first, the way a person does, and then decides what "bank" means here.

## Key points

- Static embeddings (Word2Vec, GloVe, fastText) give one fixed vector per word, so they cannot separate the meanings of a **polysemous** word.
- In ELMo, a word's vector depends on the words before and after it.
- The pre-trained ELMo model gives **1024** numbers per word. Uses: NER, sentiment, question answering, classification.
- Downsides: LSTMs read word by word (slow), it needs more memory than static vectors, it struggles with very long sentences, and Transformer models like BERT do better on most benchmarks.

## How it works

1. **Character-based word representation**: a character CNN turns each word's letters into a first vector (prefixes, suffixes), so rare and unseen words still work.
2. **Bidirectional language model (biLM)**: stacked BiLSTM layers (LSTM: see 7.4). The **forward LSTM** reads left to right and predicts the next word. The **backward LSTM** reads right to left and predicts the previous word.
3. **Mix the layers**: ELMo takes a learned weighted sum of all layers, not just the top one. Lower layers hold more grammar (syntax), higher layers more meaning (semantics).
4. **Use in a task**: the vectors feed a task model. The task model learns the layer weights, and the biLM stays frozen or is fine-tuned.

```text
ELMo(word k) = gamma x (s0 x h(k,0) + s1 x h(k,1) + s2 x h(k,2))
```

h(k, j) = the vector of word k at layer j (0 = character layer, 1 and 2 = the two BiLSTM layers of the original model). s_j = learned layer weights that add up to 1. gamma = a learned scale.

## Code (old TensorFlow Hub code, from GfG)

```python
# pip install tensorflow tensorflow_hub
import tensorflow as tf
import tensorflow_hub as hub

elmo = hub.load("https://tfhub.dev/google/elmo/3")   # old TF1-format module
sentences = ["The bank approved the loan.",
             "He sat on the bank of the river."]
emb = elmo.signatures["default"](tf.constant(sentences))["elmo"]
print(emb.shape)            # GfG's output: (2, 8, 1024)
# emb[0, 1] ("bank", money) and emb[1, 4] ("bank", river) are different vectors
```

The shape is 2 sentences x 8 tokens (the length of the longest sentence, with the shorter one padded) x 1024 numbers per token.

**Warning:** this is old TensorFlow Hub code and was not run for these notes. The ELMo module uses the TF1 Hub format, tfhub.dev links now redirect to Kaggle Models, and the code may not run on current TensorFlow. For contextual embeddings today, use **BERT** (8.2, in [Chapter 8](../08-Pre-Trained-Language-Models/README.md)) with Hugging Face transformers.

**Correction:** GfG's text says the middle size is 7, but its own output shows (2, 8, 1024). "He sat on the bank of the river." has 8 space-separated tokens, so 8 is right.

## Static vs contextual embeddings

| | Static (Word2Vec, GloVe, fastText) | Contextual (ELMo, BERT) |
|---|---|---|
| Vectors per word | One, fixed | A new one in every sentence |
| "bank" (money) vs "bank" (river) | Same vector | Different vectors |
| Polysemy | Not handled | Handled |
| Model | Shallow network or counts | Deep BiLSTM (ELMo), Transformer (BERT) |
| How to get a vector | Look it up in a table (cheap) | Run the model on the sentence (costly) |

## Remember for exams

- ELMo = contextual embeddings from a **bidirectional LSTM language model** with character-level input. Forward LSTM predicts the next word, backward LSTM predicts the previous word.
- The final vector is a learned weighted sum of all layers: low layers = syntax, high layers = semantics.
- ELMo joins two one-direction LSTMs. BERT (8.2) reads both sides at once with self-attention and is trained with masked language modelling.

---

Source: [Overview of Word Embedding using Embeddings from Language Models (ELMo)](https://www.geeksforgeeks.org/python/overview-of-word-embedding-using-embeddings-from-language-models-elmo/)

Previous: [5.3 fastText](03-fasttext.md) | [Chapter 5 home](README.md) | Next: [5.5 Doc2Vec](05-doc2vec.md)
