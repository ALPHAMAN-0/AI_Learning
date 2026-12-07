# 7.1 NLP with Deep Learning: An Overview

> **In one line:** **Deep learning for NLP** uses neural networks with many layers that learn their own features from text, instead of hand-made features like word counts.

## Simple idea

Classic machine learning is a cook who follows a recipe someone else wrote: the features are chosen by hand. A deep learning model is a cook who tastes thousands of dishes and works out by itself which flavours matter. It needs more food (data) and more time, but it learns finer tastes, such as word order and context.

## Key points

- Deep learning learns rich representations, needs little manual feature engineering, handles large amounts of raw text and can be trained **end to end**.
- Text must become numbers first: words become integer ids, then **embeddings**, dense vectors that carry meaning ([Chapter 5](../05-Word-and-Document-Embeddings/README.md)).
- **Recurrent networks** (RNN, LSTM, GRU) read words in order and keep a **hidden state** as memory.
- **Attention** lets a model weigh every word. The **Transformer** uses only attention and reads all words in parallel.
- **Seq2Seq** (encoder-decoder) models turn one sequence into another, as in translation.
- **Pre-trained models** (BERT, GPT) are trained once on huge text, then **fine-tuned** for a task ([Chapter 8](../08-Pre-Trained-Language-Models/README.md)).
- Workflow (GfG): preprocessing, representation, model choice, training, fine-tuning, evaluation (accuracy, F1, BLEU), prediction.
- Uses: translation, chatbots, summarization, sentiment analysis, question answering. Costs: lots of data and compute, overfitting on small data, privacy risks with sensitive text.

## The path from ANN to Transformer

| Step | Model | What it added | Main limit |
|---|---|---|---|
| 1 | ANN (7.2) | Learns weights from data | Sees the input as one fixed vector, no word order |
| 2 | RNN (7.3) | Hidden state carries the past | Vanishing gradients, short memory |
| 3 | LSTM (7.4), GRU (7.5) | Gates keep long-term memory | Still one word at a time, slow |
| 4 | Seq2Seq (7.6) | Encoder-decoder, sequence in and out | One fixed context vector (bottleneck) |
| 5 | Attention (7.6) | Decoder looks back at every input word | Still built on slow RNNs |
| 6 | Transformer (7.7) | Attention only, fully parallel | Cost grows fast with text length |

## Code: text to ids to embeddings (Keras 3)

```python
from keras import layers

texts = ["I love this movie", "I hate this movie"]
vectorize = layers.TextVectorization(output_sequence_length=6)  # needs TensorFlow installed
vectorize.adapt(texts)                       # builds the vocabulary
print(vectorize.get_vocabulary())
# ['', '[UNK]', 'this', 'movie', 'i', 'love', 'hate']

ids = vectorize(["I love this film"])        # [[4, 5, 2, 1, 0, 0]]
embed = layers.Embedding(input_dim=7, output_dim=4)
vectors = embed(ids)                         # shape (1, 6, 4): 6 words, 4 numbers each
```

The layer lowercases, strips punctuation and splits on spaces. Index 0 is **padding** and 1 is **[UNK]** (unknown word, here *film*). Frequent words come first. The embedding numbers are random until the model is trained.

**Update:** many GfG deep learning articles use `keras.preprocessing.text.Tokenizer`. It is **not in Keras 3** (TensorFlow 2.16 and later), so use the `TextVectorization` layer. `Embedding` no longer takes `input_length` ("Just remove it"), and `pad_sequences` now lives in `keras.utils`.

## Remember for exams

- Deep learning learns features. Classic ML ([Chapter 6](../06-Machine-Learning-for-NLP/README.md)) needs hand-made ones such as TF-IDF.
- The usual stack: ids, then embeddings, then a sequence model (RNN, LSTM, GRU) or attention (Transformer), then an output layer.
- RNNs read in order, one word at a time. Transformers read all words at once.

---

Source: [NLP with Deep Learning](https://www.geeksforgeeks.org/nlp/nlp-with-deep-learning/)

[Chapter 7 home](README.md) | Next: [7.2 Artificial Neural Networks (ANN)](02-artificial-neural-networks.md)
