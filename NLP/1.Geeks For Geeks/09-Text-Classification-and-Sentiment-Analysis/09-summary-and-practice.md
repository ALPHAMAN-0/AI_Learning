# 9.9 Summary and Practice

## Quick summary

- **Text classification** gives each document one label from a fixed set: spam, topic, sentiment, fake or real.
- The classic pipeline: load -> clean -> vectorize (BoW or TF-IDF) -> split -> train -> evaluate -> predict new text. `fit_transform` on training text, `transform` on test text.
- **Accuracy** = (TP + TN) / total, **precision** = TP / (TP + FP), **recall** = TP / (TP + FN), **F1** = 2 x P x R / (P + R). `classification_report` prints them per class.
- Accuracy misleads on imbalanced data. Precision matters when false alarms are costly, recall when misses are costly.
- **MultinomialNB** + CountVectorizer: fast, good with little data, assumes words are independent. Laplace smoothing (`alpha=1.0`) avoids zero probabilities.
- **Logistic regression**: one weight per word, sigmoid gives P(class). Interpretable via `coef_` and `predict_proba`.
- **RNN / BiLSTM** classifiers read words in order and keep a hidden state. Bidirectional layers read both ways.
- **CNN** classifiers: Conv1D filters are learned n-gram detectors, and GlobalMaxPooling1D keeps the strongest match anywhere in the text. Fast and parallel.
- **Fake news** model: frozen GloVe embeddings + Conv1D + LSTM on headlines. GfG shows 97% training vs 75% validation accuracy: overfitting.
- **VADER**: lexicon + rules, no training. Compound >= 0.05 positive, <= -0.05 negative, else neutral. CAPS, "!", boosters, "not" and "but" change the score.
- **RNN sentiment**: Embedding + SimpleRNN + sigmoid, trained on labelled reviews. Stratify the split.
- Keras 3 updates: `TextVectorization` replaces `Tokenizer`, `Embedding` has no `input_length`, `pad_sequences` is in `keras.utils`.
- Bugs fixed from GfG: swapped spam/ham labels (9.3), a logit compared with 0.5 (9.4), and the reversed FAKE/REAL label note (9.6).

## Practice questions

1. A spam filter sees 1,000 emails: 50 spam and 950 ham. It flags 50 emails, and 40 of them are really spam. Find accuracy, precision, recall and F1.
   **Answer:** TP = 40, FP = 10, FN = 50 - 40 = 10, TN = 950 - 10 = 940. Accuracy = (40 + 940) / 1000 = **0.98**. Precision = 40 / 50 = **0.80**. Recall = 40 / 50 = **0.80**. F1 = 2 x 0.8 x 0.8 / 1.6 = **0.80**.
2. Out of 1,000 emails, 20 are spam. A lazy model always says "ham". What are its accuracy and spam recall, and what does this show?
   **Answer:** Accuracy = 980 / 1000 = **98%**, but spam recall = 0 / 20 = **0**. On imbalanced data, accuracy alone hides a useless model. Check recall, precision and F1.
3. VADER gives "great" a score of 3.1. Compute the compound score of "The movie is great." and of "The movie is not great."
   **Answer:** 3.1 / sqrt(3.1^2 + 15) = 3.1 / 4.961 = **0.6249** (positive). With "not": x = 3.1 x -0.74 = -2.294, so -2.294 / sqrt(5.262 + 15) = **-0.5096** (negative). Both match VADER's real output.
4. A Conv1D layer with 64 filters and `kernel_size=3` runs over 100 word vectors of size 50. Give the output shape, the number of weights, and the size after GlobalMaxPooling1D.
   **Answer:** Length = 100 - 3 + 1 = 98, so **98 x 64**. Weights = 3 x 50 x 64 + 64 = **9,664**. After global max pooling: **64** numbers (one per filter).
5. Spot the bug: labels are mapped ham = 0, spam = 1, and the code says `return "spam" if prediction[0] == 0 else "ham"`.
   **Answer:** The labels are swapped: every spam message would be called ham. It must be `"spam" if prediction[0] == 1`.
6. Your model ends with `Dense(1)` and is trained with `BinaryCrossentropy(from_logits=True)`. Is `prediction > 0.5` the right test for "positive"?
   **Answer:** **No.** The output is a logit, so the cut-off is 0 (sigmoid(0) = 0.5). Either compare with 0 or use `Dense(1, activation="sigmoid")` and compare with 0.5.
7. True or false: VADER needs a labelled training set before you can use it.
   **Answer:** **False.** VADER is rule-based. It uses a ready-made lexicon and fixed rules, so it works out of the box.
8. You have 300 labelled support tickets in 5 topics and need a quick, explainable model today. NB/LR or a BiLSTM? Why?
   **Answer:** **Naive Bayes or logistic regression** on TF-IDF. They train in seconds, work with little data and are easy to explain. A BiLSTM needs much more data and training time.
9. A fake-news model reaches 97% training accuracy but 75% validation accuracy. What is happening? Give two fixes.
   **Answer:** **Overfitting**: it memorizes the training headlines. Fixes: more data (use the article text too), more dropout, early stopping, or a smaller model.
10. Why can a CNN text classifier spot "waste of time" equally well at the start or at the end of a review?
    **Answer:** The same Conv1D filter slides over every position, so the phrase gets the same score wherever it is. **GlobalMaxPooling1D** then keeps only the maximum over all positions, so the location is thrown away.

---

Source: [Natural Language Processing (NLP) Tutorial](https://www.geeksforgeeks.org/nlp/natural-language-processing-nlp-tutorial/)

Previous: [9.8 Sentiment Analysis with an RNN](08-sentiment-analysis-with-rnn.md) | [Chapter 9 home](README.md) | Next chapter: [Chapter 10: Information Extraction and Machine Translation](../10-Information-Extraction-and-Machine-Translation/README.md)
