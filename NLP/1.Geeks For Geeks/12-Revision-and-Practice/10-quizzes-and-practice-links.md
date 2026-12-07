# 12.10 Quizzes and Practice Links

GfG practice for NLP comes in three kinds: two MCQ quizzes, the interview questions page, and hands-on project articles that build a full model.
The quizzes test facts and library names; the projects test whether you can make the code run. Do both.

- The quizzes are short (20 and 25 questions), so take each one twice: once after the matching chapter, once timed at the end.
- Many project articles use older library versions. Before you run one, read the **Update** lines in the matching note and [12.4](04-code-cheat-sheet.md).

## Quizzes

| Quiz | Good for | Take it after |
|---|---|---|
| [NLP Quiz](https://www.geeksforgeeks.org/quizzes/nlp-quiz/) | 20 MCQs, mostly on preprocessing with NLTK: the NER module, lemmatization and POS tags, stemmers (over-stemming, multi-language stemmers), stop-word lists, tokenization methods | [Chapter 3](../03-Text-Preprocessing/README.md) |
| [Natural Language Processing Quiz Questions](https://www.geeksforgeeks.org/quizzes/natural-language-processing-quiz/) | 25 mixed MCQs: pre-trained models (BERT, GPT-3), Transformers and attention, NLTK, spaCy and scikit-learn functions (stop words, `nlp()`, `fit_transform`), epochs, embedding layers | [Chapter 8](../08-Pre-Trained-Language-Models/README.md), and again at the end |

- The tutorial's top menu links the second quiz under the name "NLP Quiz", so the two names are easy to mix up.

## Tutorial and Interview Pages

| Page | Good for |
|---|---|
| [Natural Language Processing (NLP) Tutorial](https://www.geeksforgeeks.org/nlp/natural-language-processing-nlp-tutorial/) | The full topic list. Chapters 1-11 of these notes follow its order |
| [Natural Language Processing Interview Question](https://www.geeksforgeeks.org/nlp/advanced-natural-language-processing-interview-question/) | Oral and interview practice: 64 questions, from tokenization to LLM agents. [12.5](05-interview-questions-basics-and-preprocessing.md) to [12.8](08-interview-questions-tasks-and-applications.md) answer every one |

## Practice Projects

| Project article | What you build | Note | Read first |
|---|---|---|---|
| [N-Gram Language Modelling with NLTK](https://www.geeksforgeeks.org/nlp/n-gram-language-modelling-with-nltk/) | A trigram model on the Reuters corpus that predicts the next word | needs `nltk.download('reuters')` | [4.4](../04-Text-Representation/04-n-gram-language-models.md) |
| [Word Embedding using Word2Vec](https://www.geeksforgeeks.org/python/python-word-embedding-using-word2vec/) | CBOW and skip-gram vectors with gensim | gensim 4 names: `vector_size`, `epochs` | [5.1](../05-Word-and-Document-Embeddings/01-word-embeddings-and-word2vec.md) |
| [Text Classification using scikit-learn in NLP](https://www.geeksforgeeks.org/nlp/text-classification-using-scikit-learn-in-nlp/) | A TF-IDF classifier on the 20 Newsgroups data | | [9.1](../09-Text-Classification-and-Sentiment-Analysis/01-text-classification-with-scikit-learn.md) |
| [Classification of Text Documents using Naive Bayes](https://www.geeksforgeeks.org/machine-learning/classification-of-text-documents-using-the-approach-of-naive-bayes/) | A `CountVectorizer` + `MultinomialNB` document classifier | | [9.2](../09-Text-Classification-and-Sentiment-Analysis/02-naive-bayes-text-classification.md) |
| [Text Classification using Logistic Regression](https://www.geeksforgeeks.org/machine-learning/text-classification-using-logistic-regression/) | A `CountVectorizer` + `LogisticRegression` text classifier | | [9.3](../09-Text-Classification-and-Sentiment-Analysis/03-logistic-regression-text-classification.md) |
| [RNN for Text Classifications in NLP](https://www.geeksforgeeks.org/nlp/rnn-for-text-classifications-in-nlp/) | An LSTM classifier on IMDB movie reviews | Keras 3: no `Tokenizer`, no `input_length` | [9.4](../09-Text-Classification-and-Sentiment-Analysis/04-rnn-text-classification.md) |
| [Text classification using CNN](https://www.geeksforgeeks.org/nlp/text-classification-using-cnn/) | A 1-D CNN classifier on IMDB movie reviews | Keras 3 names | [9.5](../09-Text-Classification-and-Sentiment-Analysis/05-cnn-text-classification.md) |
| [Fake News Detection Model using TensorFlow in Python](https://www.geeksforgeeks.org/nlp/fake-news-detection-model-using-tensorflow-in-python/) | A fake-news classifier with GloVe embeddings, Conv1D and LSTM layers | Keras 3 names | [9.6](../09-Text-Classification-and-Sentiment-Analysis/06-fake-news-detection.md) |
| [Sentiment Analysis using VADER - Using Python](https://www.geeksforgeeks.org/python/python-sentiment-analysis-using-vader/) | Rule-based sentiment scores for sentences | no training needed | [9.7](../09-Text-Classification-and-Sentiment-Analysis/07-sentiment-analysis-with-vader.md) |
| [Sentiment Analysis with an Recurrent Neural Networks (RNN)](https://www.geeksforgeeks.org/python/sentiment-analysis-with-an-recurrent-neural-networks-rnn/) | An RNN sentiment model on Swiggy customer reviews | Keras 3 names | [9.8](../09-Text-Classification-and-Sentiment-Analysis/08-sentiment-analysis-with-rnn.md) |
| [Named Entity Recognition (NER) using spaCy](https://www.geeksforgeeks.org/python/python-named-entity-recognition-ner-using-spacy/) | Entity extraction with `doc.ents` and entity labels | download `en_core_web_sm` first | [10.2](../10-Information-Extraction-and-Machine-Translation/02-ner-with-spacy.md) |
| [Machine Translation with Transformer in Python](https://www.geeksforgeeks.org/nlp/machine-translation-with-transformer-in-python/) | Fine-tuning a MarianMT English-to-Hindi model (`Helsinki-NLP/opus-mt-en-hi`), scored with SacreBLEU | uses `generate()`, which still works in transformers 5 | [10.5](../10-Information-Extraction-and-Machine-Translation/05-machine-translation-with-transformers.md) |
| [Text Summarization using HuggingFace Model](https://www.geeksforgeeks.org/nlp/text-summarizations-using-huggingface-model/) | Abstractive summaries with T5 (`t5-small`) and `generate()` | still works in transformers 5 (the `summarization` pipeline does not) | [11.1](../11-Text-Generation-Summarization-and-QA/01-summarization-with-hugging-face.md) |
| [Text Summarization with Sumy](https://www.geeksforgeeks.org/nlp/mastering-text-summarization-with-sumy-a-python-library-overview/) | Extractive summaries with Luhn, Edmundson and LSA | needs `punkt_tab` | [11.2](../11-Text-Generation-Summarization-and-QA/02-summarization-with-sumy.md) |
| [Text Generation using Recurrent Long Short Term Memory Network](https://www.geeksforgeeks.org/machine-learning/text-generation-using-recurrent-long-short-term-memory-network/) | A character-level LSTM that writes text | slow on a CPU: train a few epochs only | [11.4](../11-Text-Generation-Summarization-and-QA/04-text-generation-with-lstm.md) |
| [Text Generation using Fnet](https://www.geeksforgeeks.org/nlp/text-generation-using-fnet/) | A text generator on WikiText that mixes tokens with Fourier transforms | | [11.5](../11-Text-Generation-Summarization-and-QA/05-text-generation-with-fnet.md) |
| [Building a Rule-Based Chatbot with Natural Language Processing](https://www.geeksforgeeks.org/nlp/building-a-rule-based-chatbot-with-natural-language-processing/) | A pattern-matching chatbot | | [11.8](../11-Text-Generation-Summarization-and-QA/08-rule-based-chatbot.md) |

## Practise After Each Chapter

| After | Do this | Quiz |
|---|---|---|
| [Chapter 1](../01-Introduction-to-NLP/README.md) | [1.7](../01-Introduction-to-NLP/07-summary-and-practice.md); interview Q1, Q10, X1 | |
| [Chapter 2](../02-NLP-Libraries-in-Python/README.md) | [2.7](../02-NLP-Libraries-in-Python/07-summary-and-practice.md); run the one-liners of each library in [12.4](04-code-cheat-sheet.md) | |
| [Chapter 3](../03-Text-Preprocessing/README.md) | [3.11](../03-Text-Preprocessing/11-summary-and-practice.md); Problems 12-14; Q2-Q9, X2-X5 | NLP Quiz |
| [Chapter 4](../04-Text-Representation/README.md) | [4.7](../04-Text-Representation/07-summary-and-practice.md); Problems 1-3 and 5-7; Q11-Q15; the n-gram project | |
| [Chapter 5](../05-Word-and-Document-Embeddings/README.md) | [5.6](../05-Word-and-Document-Embeddings/06-summary-and-practice.md); Problem 4; Q16-Q22; the Word2Vec project | |
| [Chapter 6](../06-Machine-Learning-for-NLP/README.md) | [6.5](../06-Machine-Learning-for-NLP/05-summary-and-practice.md); Problems 8-9; X12-X14 | |
| [Chapter 7](../07-Deep-Learning-for-NLP/README.md) | [7.8](../07-Deep-Learning-for-NLP/08-summary-and-practice.md); Problems 16-17; Q23-Q33 | |
| [Chapter 8](../08-Pre-Trained-Language-Models/README.md) | [8.9](../08-Pre-Trained-Language-Models/09-summary-and-practice.md); Q34-Q45 | Natural Language Processing Quiz Questions |
| [Chapter 9](../09-Text-Classification-and-Sentiment-Analysis/README.md) | [9.9](../09-Text-Classification-and-Sentiment-Analysis/09-summary-and-practice.md); Problem 10; Q49-Q50; one classification project | |
| [Chapter 10](../10-Information-Extraction-and-Machine-Translation/README.md) | [10.6](../10-Information-Extraction-and-Machine-Translation/06-summary-and-practice.md); Problems 11 and 15; Q46-Q48, Q51 | |
| [Chapter 11](../11-Text-Generation-Summarization-and-QA/README.md) | [11.9](../11-Text-Generation-Summarization-and-QA/09-summary-and-practice.md); Q52-Q64; the Sumy or chatbot project | |

## Suggested Order

1. Finish a chapter and its Summary and Practice file.
2. The same day, do the solved problems and interview questions listed for it above. Write down every mistake and its reason.
3. After Chapter 3, take the NLP Quiz without a timer.
4. After Chapter 8, take the Natural Language Processing Quiz Questions without a timer.
5. After Chapter 9, build one classification project end to end (scikit-learn first, then a Keras one).
6. After Chapter 11, build one generation or summarization project, using the transformers 5 notes.
7. At the end, take both quizzes again with a timer, and redo every solved problem without looking.
8. Before an interview, answer [12.5](05-interview-questions-basics-and-preprocessing.md) to [12.8](08-interview-questions-tasks-and-applications.md) aloud, each in under a minute.

---

Source: [Natural Language Processing (NLP) Tutorial](https://www.geeksforgeeks.org/nlp/natural-language-processing-nlp-tutorial/), [NLP Quiz](https://www.geeksforgeeks.org/quizzes/nlp-quiz/), [Natural Language Processing Quiz Questions](https://www.geeksforgeeks.org/quizzes/natural-language-processing-quiz/), [Natural Language Processing Interview Question](https://www.geeksforgeeks.org/nlp/advanced-natural-language-processing-interview-question/)

Previous: [12.9 Solved Problems](09-solved-problems.md) | [Chapter 12 home](README.md) | Next: [12.11 Study Plan](11-study-plan.md)
