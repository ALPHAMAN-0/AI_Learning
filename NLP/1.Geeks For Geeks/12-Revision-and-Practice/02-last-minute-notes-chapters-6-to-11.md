# 12.2 Last-Minute Notes: Chapters 6-11

Read this the night before an exam. If a line is not clear, open its chapter (the link is in each heading).

## Machine Learning for NLP ([Chapter 6](../06-Machine-Learning-for-NLP/README.md))

- Classic ML for text: turn text into **BoW or TF-IDF** vectors (Chapter 4), then a classifier learns from labelled examples.

| Model | Core idea | Key formula or setting |
|---|---|---|
| Naive Bayes | Bayes' theorem + words independent given the class | pick the y with the largest P(y) x P(x1 \| y) x ... x P(xn \| y) |
| Logistic regression | Weighted sum squashed into a probability | p = sigmoid(w · x + b) = 1 / (1 + e^(-(w · x + b))); class 1 if p >= 0.5 |
| SVM | Widest margin between the classes | margin width = 2 / \|\|w\|\|; soft margin pays for errors with the hinge loss |
| Random forest | Many trees on random rows (bagging) and random features | each split on Gini = 1 - sum of p squared |

- NB types: **Multinomial** (word counts, the one for text), **Bernoulli** (word present or not), **Gaussian** (continuous values).
- **Laplace smoothing:** P(w | c) = (count + 1) / (words in c + |V|), so one unseen word cannot make a whole class impossible.
- Logistic regression learns by minimizing **log loss** (cross-entropy), not squared error. The boundary z = 0 is linear. More than two classes use **softmax**.
- **C** is an inverse: small C = strong regularization (and a wider, softer SVM margin). Large C = harder, narrower margin.
- **Support vectors** are the closest points and the only ones that decide the SVM boundary. **Kernels** (linear, polynomial, RBF) give non-linear boundaries through the kernel trick; sparse text usually needs only a linear kernel (`LinearSVC`).
- Random forest: about sqrt(features) per split, then voting. Gini 0 = pure, 0.5 = worst for two classes. For sparse TF-IDF text, linear models are usually faster and better.
- **Update (scikit-learn):** `get_feature_names_out()`; in logistic regression `penalty=` is deprecated (use `l1_ratio` and `C`), and `multi_class` is gone; `SVC(probability=True)` is deprecated in 1.9 (use `CalibratedClassifierCV`); `RandomForestClassifier` accepts NaN since 1.4 and averages the trees' probabilities (soft voting).
- GfG slip: its logistic formula prints e^(-w·X + b); the minus must cover the bias too.

## Deep Learning for NLP ([Chapter 7](../07-Deep-Learning-for-NLP/README.md))

- Deep learning learns its own features. Usual stack: word ids -> **embeddings** -> sequence model or attention -> output layer.
- **Neuron** = weighted sum + bias + activation. Without a non-linear activation, stacked layers are no better than one linear layer.

| Activation | Range | Use |
|---|---|---|
| sigmoid | 0 to 1 | binary output, gates |
| tanh | -1 to 1 | RNN hidden state, LSTM candidate |
| ReLU = max(0, z) | 0 and up | hidden layers |
| softmax | probabilities that add up to 1 | multi-class output |

- Training: forward pass -> loss (cross-entropy for classes) -> **backpropagation** (chain rule) -> **gradient descent** w = w - α x gradient, repeated for many epochs.
- **RNN:** h_t = tanh(W_hh x h_(t-1) + W_xh x x_t + b), the same weights at every step, trained with **BPTT**. **Vanishing gradients** = short memory (fixed by LSTM and GRU); **exploding gradients** = unstable training (fixed by **gradient clipping**).
- RNN types: one-to-many (captioning), **many-to-one** (sentiment), **many-to-many** (tagging, translation).

| | Simple RNN | LSTM | GRU |
|---|---|---|---|
| Gates | none | 3: forget, input, output | 2: update, reset |
| States | h_t | h_t and cell C_t | h_t |
| Weight blocks | 1 | 4 | 3 |
| Parameters (input 100, 64 units) | 10,560 | 42,240 | 31,680 (Keras: 31,872) |
| Long-term memory | poor | best | good |

- Parameters = blocks x (units x (input + units) + units). LSTM cell: C_t = f_t * C_(t-1) + i_t * C~_t; the **additive** path keeps gradients alive.
- **Seq2Seq:** encoder -> one fixed **context vector** -> decoder. **Teacher forcing** feeds the true previous word during training only. The single vector is a **bottleneck**; **attention** lets the decoder look at all encoder states. Greedy keeps 1 candidate, **beam search** keeps k.
- **Transformer:** Attention(Q, K, V) = softmax(Q x K^T / sqrt(d_k)) x V (dividing by sqrt(d_k) stops softmax from saturating), **multi-head attention**, **positional encoding** (attention ignores order), FFN(v) = ReLU(v x W1 + b1) x W2 + b2, and **Add & Norm** after each sub-layer. It trains in parallel, but cost grows with the square of the text length.
- Families: **encoder-only** (BERT), **decoder-only** (GPT), **encoder-decoder** (T5, BART).
- **Update (Keras 3):** no `keras.preprocessing.text.Tokenizer` (use the `TextVectorization` layer), drop `input_length` from `Embedding`, start models with `keras.Input(shape=...)` instead of `input_shape=`, and `pad_sequences` is in `keras.utils`.
- GfG slip: "I am learning" is "J'apprends", not "Je suis apprenant" ("I am a learner").

## Pre-Trained Language Models ([Chapter 8](../08-Pre-Trained-Language-Models/README.md))

- **Pre-training** on huge unlabeled text is **self-supervised**; **fine-tuning** on a small labelled set is supervised.

| Family | Reads text | Pre-training task | Best at | Examples |
|---|---|---|---|---|
| Encoder-only | both directions at once | fill in masked words | understanding: classification, NER, finding answers | BERT, RoBERTa, DistilBERT |
| Decoder-only | left to right | predict the next word | generation: writing, chat | GPT, GPT-2, LLaMA |
| Encoder-decoder | encoder reads all, decoder writes left to right | rebuild hidden spans | text in, text out: translation, summarization | T5, BART |

- **BERT:** bidirectional encoder; **MLM** picks 15% of tokens (80% [MASK], 10% random, 10% unchanged) + **NSP**. [CLS] for classification, [SEP] between sentences, WordPiece. Base: 12 layers, 768 hidden, about 110M parameters. Large: 24 layers, 1024 hidden, about 340M. Max 512 tokens. Its vectors are **contextual**.
- **RoBERTa:** the same architecture, better training: **dynamic masking**, no NSP, more data, bigger batches, longer training, byte-level BPE. Mask token `<mask>`.
- **DistilBERT:** **knowledge distillation** from a BERT teacher into a 6-layer student; about 66M vs 110M parameters, faster, slightly less accurate. The student learns the teacher's **soft targets**; a higher **temperature** makes them softer.
- **GPT:** decoder-only, **causal (masked) self-attention**, next-token prediction, one token at a time. GPT (2018) -> GPT-2 (2019) -> GPT-3 (2020, **few-shot** and **zero-shot** learning from the prompt, no weight updates).
- **Transformer-XL:** **segment-level recurrence** (memory of the previous segment, with stop-gradient on the memory only) + **relative positional encoding**; fixes context fragmentation. Queries come from the current segment; keys and values from memory + current segment.
- **T5:** encoder-decoder, every task is **text-to-text** with a **prefix** ("summarize:", "translate English to German:"). Pre-trained on **C4** with **span corruption** (`<extra_id_0>`, ...).
- Others: ALBERT (shared parameters), ELECTRA (replaced token detection), DeBERTa (disentangled attention).
- **Feature extraction** freezes the body (`requires_grad = False`) and trains only the head. **Full fine-tuning** trains every layer. Use a small learning rate (about 2e-5) and few epochs.
- **Update (transformers 5):** PyTorch only (no `TFAutoModel`, no `return_tensors="tf"`); summarization, translation and text2text pipelines removed, so use `AutoModelForSeq2SeqLM` + `generate()`; Transformer-XL removed from the library; `evaluation_strategy` -> `eval_strategy`, `Trainer(tokenizer=)` -> `processing_class=`, `AdamW` -> `torch.optim.AdamW`.
- GfG slip: for its RoBERTa sentiment model the positive label is `LABEL_2`, not `LABEL_1`.

## Text Classification and Sentiment Analysis ([Chapter 9](../09-Text-Classification-and-Sentiment-Analysis/README.md))

- Pipeline: load -> clean -> vectorize (BoW or TF-IDF) -> split -> train -> evaluate -> predict new text. `fit_transform` on training text, only `transform` on test text.

| Metric | Formula | Matters when |
|---|---|---|
| Accuracy | (TP + TN) / total | classes are balanced (misleads on imbalanced data) |
| Precision | TP / (TP + FP) | false alarms are costly (spam filter) |
| Recall | TP / (TP + FN) | misses are costly (disease screening) |
| F1 | 2 x P x R / (P + R) | you need one balanced number |

- scikit-learn `confusion_matrix`: rows = actual, columns = predicted: `[[TN, FP], [FN, TP]]` for labels 0 and 1. `classification_report` prints the metrics per class.
- **MultinomialNB** + CountVectorizer: fast, good with little data, `alpha=1.0` = Laplace smoothing. **Logistic regression**: one weight per word, readable via `coef_` and `predict_proba`.
- **RNN / BiLSTM**: keeps word order ("not bad, good" vs "not good, bad"); Bidirectional doubles the output (LSTM(64) -> 128). **CNN**: Conv1D filters = learned n-gram detectors (n = `kernel_size`), GlobalMaxPooling1D keeps the strongest match anywhere.
- **Fake news:** frozen GloVe (`trainable=False`) + Conv1D + LSTM on headlines. GfG shows 97% training vs 75% validation accuracy = **overfitting**; the model learns style, not truth.
- **VADER:** lexicon + rules, no training. `polarity_scores` gives neg, neu, pos and **compound** (-1 to +1): >= 0.05 positive, <= -0.05 negative, else neutral. CAPS, "!" and boosters raise the score, "not" multiplies by -0.74, "but" moves the weight to the part after it.
- **RNN sentiment:** Embedding + SimpleRNN + sigmoid, threshold 0.5; supervised, so it needs labels. Use `stratify=y` for imbalanced classes.
- **Update (Keras 3):** `TextVectorization` (still needs TensorFlow installed) replaces `Tokenizer`; `pad_sequences` pads at the **front** by default, `TextVectorization` at the **end**.
- GfG bugs fixed: swapped spam/ham labels (9.3), a logit compared with 0.5 (9.4: compare a logit with 0), and the reversed label note (9.6: `LabelEncoder` gives FAKE = 0, REAL = 1).

## Information Extraction and Machine Translation ([Chapter 10](../10-Information-Extraction-and-Machine-Translation/README.md))

- **NER** finds entity spans and labels their type; context decides (Amazon the company vs the rainforest). It is **sequence labeling** with **BIO** tags: "New York" = B-LOC I-LOC, other words O.
- NER methods, in order of history: **lexicon** -> **rules** -> **machine learning** (classifiers, **CRF**) -> **deep learning** (BiLSTM, CNN, Transformers).
- NLTK: `ne_chunk(pos_tag(word_tokenize(text)))` returns a tree; `tree2conlltags` gives BIO tags. **Update:** NLTK 3.10 needs `maxent_ne_chunker_tab`, `words`, `punkt_tab` and `averaged_perceptron_tagger_eng`.
- spaCy: `doc.ents` with `ent.text`, `ent.label_`, `ent.start_char`, `ent.end_char`; `spacy.explain()` for label meanings, `displacy` to draw them. `en_core_web_sm` knows **18 labels**: GPE = countries, cities, states; LOC = other places; ORG = companies, agencies. Models are case-sensitive and can miss names (add a `Span` or train).
- **Relationship extraction** (after NER) gives **(subject, relation, object)** triples. Approaches: **patterns** (e.g. nsubj -> verb -> dobj), **supervised**, **distant supervision** (labels from a knowledge base: cheap but noisy), **joint** entity + relation models. Closed RE uses a fixed relation list; open RE takes the relation words from the text.

| | Statistical MT | Neural MT (Transformer) |
|---|---|---|
| Model | Separate parts: translation model, language model, reordering, decoder | One network trained end to end |
| Unit | Words and phrases | Subword tokens, whole sentence as context |
| Output | Often choppy | Much more fluent |

- **SMT (noisy channel):** e* = argmax over e of P(f | e) x P(e). P(f | e) = translation model (faithful), P(e) = language model (fluent).
- **IBM models** learn word alignment with EM: Model 1 = word translation only, Model 3 adds fertility. **Phrase-based SMT** = phrase table + distortion (reordering) + language model, searched by a decoder (beam search).
- **BLEU** = clipped n-gram precision (1 to 4 words) x **brevity penalty**, from 0 to 1.
- **NMT** = encoder + decoder + cross-attention. MarianMT (`Helsinki-NLP/opus-mt-xx-yy`): `AutoModelForSeq2SeqLM` + `generate()`; pass targets as `text_target=` when fine-tuning. **Update:** the translation pipelines were removed in transformers 5.

## Text Generation, Summarization and QA ([Chapter 11](../11-Text-Generation-Summarization-and-QA/README.md))

- **Extractive** summarization copies the most important sentences. **Abstractive** summarization writes new sentences and can hallucinate.
- Hugging Face: `AutoTokenizer` + `AutoModelForSeq2SeqLM` + `generate` (`max_new_tokens` caps the length, `num_beams` = beam width, `length_penalty`, `no_repeat_ngram_size`). T5 needs the prefix `"summarize: "`, BART-CNN does not.
- **Update (transformers 5):** the `summarization`, `translation`, `text2text-generation` and `question-answering` pipelines were **removed**. Use the model classes (extractive QA: `AutoModelForQuestionAnswering`) or the `text-generation` pipeline with a chat model. `gensim.summarization` is also gone.

| Sumy algorithm | Scores a sentence by |
|---|---|
| Luhn | frequent "significant" words close together |
| Edmundson | bonus (+), stigma (-) and null words you supply |
| LSA | SVD of the term-sentence matrix |
| LexRank / TextRank | sentence graph + PageRank |
| KL-Sum | keeping the summary's word distribution close to the document's |

- Sumy is extractive only, and returns sentences in document order. Needs `punkt_tab`.
- **Text-to-text** (T5, FLAN-T5): one seq2seq model, the prefix picks the task. FLAN models are instruction-tuned and follow new prompts better.
- **LSTM text generation:** predict the next character, sample, append, repeat; training pairs are the text and the same text shifted by one. **Temperature** divides the logits before softmax: low = safe and repetitive, high = varied and error-prone, near 0 = greedy. GfG slip: its loop feeds back only the last character to a non-stateful LSTM, so the context is lost.
- **FNet:** replaces self-attention with a 2-D Fourier transform (real part): no learned mixing weights, n log n instead of n^2, a little less accurate than BERT.
- **RAG** = retriever + generator: chunk -> embed -> vector DB -> embed the query (same embedding model) -> similarity search -> augment the prompt -> generate. It reduces hallucination and outdated answers without retraining, but bad retrieval still gives bad answers and it adds latency.
- **Extractive QA** returns a span of the passage; **generative QA** writes a new answer (and can hallucinate).
- Data lifecycle: collect -> clean -> preprocess (and label) -> store -> train -> serve and retrieve -> monitor -> update and version. Watch privacy and bias.
- **Rule-based chatbot:** NLTK `Chat(pairs, reflections)` tries regex patterns in order, the first match wins, `(.*)` is the fallback, and `reflections` turns "my exam" into "your exam". `Chat` needs no NLTK data. Easy to control, hard to scale.

---

Source: [Natural Language Processing (NLP) Tutorial](https://www.geeksforgeeks.org/nlp/natural-language-processing-nlp-tutorial/)

Previous: [12.1 Last-Minute Notes: Chapters 1-5](01-last-minute-notes-chapters-1-to-5.md) | [Chapter 12 home](README.md) | Next: [12.3 Formula Sheet](03-formula-sheet.md)
