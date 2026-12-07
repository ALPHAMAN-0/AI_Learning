# 7.8 Summary and Practice

## Quick summary

- **Deep learning** learns its own features from text. The usual stack: word ids, then **embeddings**, then a sequence model or attention, then an output layer.
- A **neuron** computes a weighted sum plus a **bias**, then an **activation**. Networks have input, hidden and output layers.
- Activations: **sigmoid** (0 to 1, binary output), **tanh** (-1 to 1), **ReLU** = max(0, z) (hidden layers), **softmax** (class probabilities that add up to 1).
- Training: **forward pass**, **loss** (cross-entropy for classes), **backpropagation** (chain rule gives the gradients), **gradient descent** w = w - α x gradient, repeated for many **epochs**.
- **RNN**: h_t = tanh(W_hh x h_(t-1) + W_xh x x_t + b). The same weights at every step. Trained with **BPTT** on the unrolled chain.
- RNN problems: **vanishing gradients** (short memory) and **exploding gradients** (unstable, use clipping).
- RNN types: one-to-many (captioning), **many-to-one** (sentiment), **many-to-many** (tagging, translation).
- **LSTM**: a **cell state** plus **forget, input and output gates**. C_t = f_t * C_(t-1) + i_t * C~_t. The additive path keeps gradients alive.
- **GRU**: **update and reset gates**, no cell state, 3 weight blocks instead of 4, so it is faster with similar accuracy.
- **Seq2Seq**: **encoder**, then a fixed **context vector**, then **decoder**. **Teacher forcing** feeds the true previous word during training.
- One context vector is a **bottleneck**. **Attention** lets the decoder weigh all encoder states. **Beam search** keeps the k best partial outputs.
- **Transformer**: **self-attention**, Attention(Q, K, V) = softmax(Q x K^T / sqrt(d_k)) x V, plus **multi-head attention**, **positional encoding**, feed-forward layers and Add & Norm. It trains in parallel, unlike RNNs.
- Families: **encoder-only** (BERT), **decoder-only** (GPT), **encoder-decoder** (T5, BART). See [Chapter 8](../08-Pre-Trained-Language-Models/README.md).
- Keras 3: use `TextVectorization` (there is no `Tokenizer`), drop `input_length` from `Embedding`, and start models with `keras.Input(shape=...)`.

## Practice questions

1. A neuron has inputs x = [1, 1, 0], weights w = [0.5, -1.0, 2.0], bias b = 0.2 and a sigmoid output. Find z, the output and the class.
   **Answer:** z = 0.5 - 1.0 + 0 + 0.2 = -0.3. Output = sigmoid(-0.3) = **0.426**, below 0.5, so **class 0**.
2. An RNN has W_xh = 1.0, W_hh = 0.5, b = 0 and h_0 = 0. The inputs are x = [1, 1]. Find h_1 and h_2.
   **Answer:** h_1 = tanh(1.0) = **0.762**. h_2 = tanh(0.5 x 0.762 + 1.0) = tanh(1.381) = **0.881**.
3. An LSTM cell has C_(t-1) = 1.0, f = 0.2, i = 1.0, C~ = 0.5 and o = 1.0. Find C_t and h_t. What did the cell do?
   **Answer:** C_t = 0.2 x 1.0 + 1.0 x 0.5 = **0.7**. h_t = 1.0 x tanh(0.7) = **0.604**. It forgot most of the old memory (f = 0.2) and stored the new candidate fully (i = 1).
4. How many weights do these layers have on 50-number embeddings with 32 units: a simple RNN, an LSTM, and a GRU (classic formula)?
   **Answer:** One block = 32 x (50 + 32) + 32 = 2,656. Simple RNN **2,656**. LSTM 4 x 2,656 = **10,624**. GRU 3 x 2,656 = **7,968** (Keras with `reset_after=True` adds 3 x 32 more biases: 8,064).
5. In self-attention with d_k = 64, a query-key dot product is 16. What score goes into softmax, and why scale it?
   **Answer:** 16 / sqrt(64) = 16 / 8 = **2**. Large raw scores make softmax put almost all the weight on one word, and its gradients become tiny. Scaling keeps the scores in a good range.
6. Which RNN type fits each task: (a) sentiment of a tweet, (b) a NER tag for every word, (c) English to Hindi translation, (d) a caption for a photo?
   **Answer:** (a) many-to-one, (b) many-to-many with equal lengths, (c) many-to-many with an encoder-decoder (lengths differ), (d) one-to-many.
7. True or false: teacher forcing is used when a trained Seq2Seq model translates new sentences.
   **Answer:** **False.** It is used only in training. At inference there is no true answer, so the decoder feeds back its own predictions.
8. Why does a Transformer need positional encoding when an RNN does not?
   **Answer:** An RNN reads words in order, so order is built in. Self-attention alone treats the input like a bag of words: "dog" would get the same output in "dog bites man" and in "man bites dog". Adding position vectors to the embeddings puts the order back.
9. Spot the two problems in this Keras 3 code:
   ```python
   from keras.preprocessing.text import Tokenizer
   model.add(layers.Embedding(10000, 64, input_length=100))
   ```
   **Answer:** (1) `Tokenizer` is not in Keras 3. Use `layers.TextVectorization`. (2) `input_length` is deprecated in `Embedding`. Remove it, and give the shape with `keras.Input(shape=(100,))` if needed.
10. Pick a Transformer family for each: (a) sorting support tickets into topics, (b) continuing a story, (c) summarizing news articles.
    **Answer:** (a) **encoder-only** such as BERT (understanding), (b) **decoder-only** such as GPT (generation), (c) **encoder-decoder** such as T5 or BART (text to text).

---

Source: [Natural Language Processing (NLP) Tutorial](https://www.geeksforgeeks.org/nlp/natural-language-processing-nlp-tutorial/)

Previous: [7.7 The Transformer](07-transformers.md) | [Chapter 7 home](README.md) | Next chapter: [Chapter 8: Pre-Trained Language Models](../08-Pre-Trained-Language-Models/README.md)
