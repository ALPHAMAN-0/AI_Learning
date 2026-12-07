# 12.4 Code Cheat Sheet: Libraries

The one-liners the chapters use, with current API names (NLTK 3.10, spaCy 3.8, scikit-learn 1.9, gensim 4.4, Keras 3, transformers 5, TextBlob 0.20, vaderSentiment 3.3, sumy 0.14).
Each table ends with the old names that no longer work, because GfG articles still use some of them.

- `t` = a spaCy token, `doc` = a processed text, `docs` / `texts` = a list of strings, `tokens` = a list of words.

## NLTK ([2.2](../02-NLP-Libraries-in-Python/02-nltk.md), [Chapter 3](../03-Text-Preprocessing/README.md))

```python
import nltk
for pkg in ["punkt_tab", "stopwords", "wordnet", "omw-1.4", "averaged_perceptron_tagger_eng",
            "maxent_ne_chunker_tab", "words", "vader_lexicon"]:
    nltk.download(pkg)   # one time only
```

| Task | Code | Output / note |
|---|---|---|
| Sentences | `sent_tokenize(text)` (from `nltk.tokenize`) | `['NLP is fun.', "It's evolving fast!"]` |
| Words | `word_tokenize(text)` | `['NLP', 'is', 'fun', '.', 'It', "'s", ...]` |
| Words, no punctuation | `RegexpTokenizer(r'\w+').tokenize(text)` | punctuation is dropped |
| Stop words | `set(stopwords.words('english'))` (from `nltk.corpus`) | 198 English words |
| Stem | `PorterStemmer().stem('running')` | `'run'`. Also `SnowballStemmer('english')`, `LancasterStemmer()` |
| Lemma | `WordNetLemmatizer().lemmatize('running', pos='v')` | `'run'`. Without `pos` it treats the word as a noun |
| POS tags | `nltk.pos_tag(word_tokenize(text))` | `[('I', 'PRP'), ('love', 'VBP'), ...]` |
| NER | `nltk.ne_chunk(nltk.pos_tag(tokens))` | a tree with `PERSON`, `ORGANIZATION`, `GPE` chunks |
| n-grams | `list(nltk.ngrams(tokens, 2))` | `[('I', 'love'), ('love', 'NLP')]` |
| Word counts | `nltk.FreqDist(tokens).most_common(5)` | `[('the', 2), ...]` |
| Sentiment (VADER) | `from nltk.sentiment import SentimentIntensityAnalyzer` then `.polarity_scores(text)` | `neg`, `neu`, `pos`, `compound` |
| Edit distance | `nltk.edit_distance('kitten', 'sitting')` | `3` |
| BLEU | `sentence_bleu([ref_tokens], cand_tokens)` (from `nltk.translate.bleu_score`) | 1.0 for a perfect match |
| **Gone** | `nltk.download('punkt')` and `averaged_perceptron_tagger` / `maxent_ne_chunker` | use the `_tab` / `_eng` names above |

## spaCy ([2.3](../02-NLP-Libraries-in-Python/03-spacy.md), [10.2](../10-Information-Extraction-and-Machine-Translation/02-ner-with-spacy.md))

```bash
pip install spacy
python -m spacy download en_core_web_sm
```

| Task | Code | Output / note |
|---|---|---|
| Load and run | `nlp = spacy.load("en_core_web_sm")`, then `doc = nlp(text)` | `nlp(text)` does the tokenizing |
| Tokens | `[t.text for t in doc]` | |
| Lemma, POS, tag | `t.lemma_`, `t.pos_` (`VERB`), `t.tag_` (`VBZ`) | the `_` gives the string, without it an id |
| Dependencies | `t.dep_`, `t.head.text` | `nsubj`, `dobj`, `ROOT`, ... |
| Stop word / punctuation | `t.is_stop`, `t.is_punct` | `True` / `False` |
| Sentences | `[s.text for s in doc.sents]` | |
| Entities | `[(e.text, e.label_) for e in doc.ents]` | `[('Apple', 'ORG'), ('U.K.', 'GPE'), ('$1 billion', 'MONEY')]` |
| BIO tags | `t.ent_iob_`, `t.ent_type_` | `B`, `I` or `O`, and the label |
| Noun chunks | `list(doc.noun_chunks)` | |
| Explain a label | `spacy.explain("GPE")` | `'Countries, cities, states'` |
| Draw | `displacy.render(doc, style="ent")` or `style="dep"` | in Jupyter; use `displacy.serve(doc)` in a script |
| Rule-based sentences | `nlp = spacy.blank("en")`, then `nlp.add_pipe("sentencizer")` | pipes are added by string name |
| **Gone** | `nlp.add_pipe(nlp.create_pipe(...))`, `spacy.load("en")` | spaCy 2 style |

## scikit-learn ([Chapter 4](../04-Text-Representation/README.md), [Chapter 6](../06-Machine-Learning-for-NLP/README.md), [9.1](../09-Text-Classification-and-Sentiment-Analysis/01-text-classification-with-scikit-learn.md))

| Task | Code | Output / note |
|---|---|---|
| Bag of Words | `cv = CountVectorizer()`, `X = cv.fit_transform(docs)` | sparse count matrix |
| Vocabulary | `cv.get_feature_names_out()` | sorted words |
| Options | `ngram_range=(1, 2)`, `stop_words='english'`, `binary=True`, `max_features=5000`, `min_df=2` | the default pattern drops 1-letter words |
| TF-IDF | `tv = TfidfVectorizer()`, `X = tv.fit_transform(docs)`, `tv.idf_` | idf = ln((1+n)/(1+df)) + 1, rows L2-normalized |
| New text | `tv.transform(new_docs)` | fit on training data only |
| Similarity | `cosine_similarity(X)` (from `sklearn.metrics.pairwise`) | n x n matrix |
| Split | `train_test_split(X, y, test_size=0.2, random_state=42)` | |
| Models | `MultinomialNB()`, `LogisticRegression(max_iter=1000)`, `LinearSVC()`, `SVC(kernel='linear')`, `RandomForestClassifier(n_estimators=100)` | `.fit(X, y)`, `.predict(X)`, `.predict_proba(X)` |
| Pipeline | `make_pipeline(TfidfVectorizer(), MultinomialNB())` | fit and predict on raw text |
| Metrics | `accuracy_score`, `classification_report`, `confusion_matrix`, `f1_score(y, p, average='macro')` | from `sklearn.metrics` |
| Topics | `TruncatedSVD(n_components=2)` (LSA), `LatentDirichletAllocation(n_components=5)` | from `sklearn.decomposition` |
| Labels | `LabelEncoder().fit_transform(labels)`, `OneHotEncoder()` | from `sklearn.preprocessing` |
| **Gone** | `get_feature_names()` | removed in 1.2, use `get_feature_names_out()` |

```python
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

texts = ["free money now", "win a free prize", "meeting at noon", "lunch with the team"]
labels = ["spam", "spam", "ham", "ham"]
clf = make_pipeline(TfidfVectorizer(), MultinomialNB()).fit(texts, labels)
print(clf.predict(["free prize money"]))   # ['spam']
```

## gensim 4 ([2.5](../02-NLP-Libraries-in-Python/05-gensim.md), [Chapter 5](../05-Word-and-Document-Embeddings/README.md))

| Task | Code | Output / note |
|---|---|---|
| Word2Vec | `Word2Vec(sentences, vector_size=100, window=5, min_count=1, sg=0, epochs=5)` | `sentences` = list of token lists; `sg=1` is skip-gram |
| A vector | `model.wv['king']` | numpy array of length `vector_size` |
| Neighbours | `model.wv.most_similar('king', topn=5)`, `model.wv.similarity('king', 'queen')` | cosine scores |
| Analogy | `model.wv.most_similar(positive=['king', 'woman'], negative=['man'])` | ideally `queen` first |
| Vocabulary | `model.wv.index_to_key`, `model.wv.key_to_index` | |
| fastText | `FastText(sentences, vector_size=100, window=5, min_count=1)` | `ft.wv['unseenword']` still works (subwords) |
| Doc2Vec | `Doc2Vec([TaggedDocument(words, [i]), ...], vector_size=50, min_count=1, epochs=20)` | `model.dv[0]`, `model.infer_vector(tokens)` |
| Pre-trained | `import gensim.downloader as api`, `api.load('glove-wiki-gigaword-50')` | downloads once |
| BoW corpus | `d = corpora.Dictionary(texts)`, `d.doc2bow(tokens)` | `[(word_id, count), ...]` |
| LDA | `LdaModel(corpus, num_topics=2, id2word=d, passes=10)`, `lda.print_topics()` | |
| WMD | `model.wv.wmdistance(tokens1, tokens2)` | needs the `POT` package |
| **Gone** | `size=`, `iter=`, `model.wv.vocab`, `gensim.summarization` | now `vector_size=`, `epochs=`, `key_to_index`; summarization was removed in 4.0 |

## Keras 3 ([Chapter 7](../07-Deep-Learning-for-NLP/README.md), [Chapter 9](../09-Text-Classification-and-Sentiment-Analysis/README.md))

| Task | Code | Output / note |
|---|---|---|
| Text to ids | `vec = layers.TextVectorization(max_tokens=10000, output_sequence_length=100)`, `vec.adapt(train_texts)`, `vec(texts)` | needs TensorFlow installed; `vec.get_vocabulary()` |
| Padding | `keras.utils.pad_sequences(seqs, maxlen=100, padding='post')` | default padding and truncating are `'pre'` |
| Embedding | `layers.Embedding(input_dim=10000, output_dim=64)` | params = 10000 x 64 |
| Recurrent | `layers.SimpleRNN(64)`, `layers.LSTM(64, return_sequences=True)`, `layers.GRU(64)`, `layers.Bidirectional(layers.LSTM(64))` | `return_sequences=True` to stack layers |
| CNN | `layers.Conv1D(128, 5, activation='relu')`, `layers.GlobalMaxPooling1D()` | |
| Attention | `layers.MultiHeadAttention(num_heads=2, key_dim=32)` | call as `mha(query, value)` |
| Output | `layers.Dense(1, activation='sigmoid')` or `layers.Dense(n, activation='softmax')` | binary or n classes |
| Loss | `'binary_crossentropy'`, `'categorical_crossentropy'` (one-hot labels), `'sparse_categorical_crossentropy'` (integer labels) | |
| Train | `model.compile(optimizer='adam', loss=..., metrics=['accuracy'])`, `model.fit(X, y, epochs=5, validation_split=0.2)` | `model.summary()`, `model.evaluate()`, `model.predict()` |
| **Gone** | `keras.preprocessing.text.Tokenizer`, `Embedding(..., input_length=...)` | Tokenizer is only in the legacy `tf_keras` package; `input_length` is deprecated |

```python
import keras
from keras import layers

model = keras.Sequential([
    keras.Input(shape=(100,), dtype="int32"),        # 100 word ids per text
    layers.Embedding(input_dim=10000, output_dim=64),
    layers.Bidirectional(layers.LSTM(32)),
    layers.Dropout(0.5),
    layers.Dense(1, activation="sigmoid"),
])
model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
# model.fit(X_train, y_train, epochs=5, validation_split=0.2)
```

## Hugging Face transformers 5 ([2.6](../02-NLP-Libraries-in-Python/06-hugging-face-transformers.md), [Chapter 8](../08-Pre-Trained-Language-Models/README.md))

```bash
pip install transformers torch      # PyTorch only in version 5
```

| Task | Code | Output / note |
|---|---|---|
| Sentiment | `pipeline("sentiment-analysis")(text)` | `[{'label': 'POSITIVE', 'score': ...}]`, alias of `text-classification` |
| NER | `pipeline("ner", aggregation_strategy="simple")(text)` | alias of `token-classification`; groups word pieces |
| Fill mask | `pipeline("fill-mask", model="google-bert/bert-base-uncased")("Paris is the [MASK] of France.")` | top 5 guesses |
| Generate | `pipeline("text-generation", model="openai-community/gpt2")(prompt, max_new_tokens=30)` | `[{'generated_text': ...}]` |
| Zero-shot | `pipeline("zero-shot-classification")(text, candidate_labels=["sports", "politics"])` | labels with scores |
| Embeddings | `pipeline("feature-extraction")(text)` | one vector per token |
| Tokenizer | `tok = AutoTokenizer.from_pretrained(name)`, `tok.tokenize(text)`, `tok(texts, padding=True, truncation=True, return_tensors="pt")` | word pieces, then `input_ids` and `attention_mask` |
| Classifier head | `AutoModelForSequenceClassification.from_pretrained(name, num_labels=2)` | for fine-tuning |
| Seq2seq | `AutoModelForSeq2SeqLM.from_pretrained("google-t5/t5-small")`, `model.generate(**inputs, max_new_tokens=60)`, `tok.decode(out[0], skip_special_tokens=True)` | summaries (`facebook/bart-large-cnn`), translation (`Helsinki-NLP/opus-mt-en-fr`) |
| Fine-tune | `Trainer(model=model, args=TrainingArguments(output_dir="out", eval_strategy="epoch"), train_dataset=..., eval_dataset=...)` | `trainer.train()` |
| **Gone** | `summarization`, `translation_en_to_fr`, `text2text-generation` and `question-answering` pipelines; `TFAutoModel`, `TFBertModel`; Transformer-XL | use a seq2seq model with `generate()`, or `text-generation` with a chat model |

## TextBlob ([2.4](../02-NLP-Libraries-in-Python/04-textblob.md))

| Task | Code | Output / note |
|---|---|---|
| Setup | `pip install textblob`, then `python -m textblob.download_corpora` | one time |
| Words, sentences | `b = TextBlob(text)`, `b.words`, `b.sentences` | punctuation is dropped from `words` |
| Sentiment | `b.sentiment` | `Sentiment(polarity=..., subjectivity=...)`: polarity -1 to 1, subjectivity 0 to 1 |
| POS, noun phrases | `b.tags`, `b.noun_phrases` | |
| n-grams | `b.ngrams(n=2)` | list of `WordList` |
| Word forms | `Word('running').lemmatize('v')`, `Word('cat').pluralize()` | `'run'`, `'cats'` |
| Spelling | `TextBlob("I havv goood speling").correct()` | `I have good spelling` |

## VADER ([9.7](../09-Text-Classification-and-Sentiment-Analysis/07-sentiment-analysis-with-vader.md))

| Task | Code | Output / note |
|---|---|---|
| Setup | `pip install vaderSentiment` | lexicon included |
| Score | `from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer`, then `SentimentIntensityAnalyzer().polarity_scores("I love this movie!")` | `{'neg': 0.0, 'neu': 0.4, 'pos': 0.6, 'compound': 0.6696}` |
| Decide | compound >= 0.05 positive, <= -0.05 negative, else neutral | the common rule |
| NLTK copy | `from nltk.sentiment import SentimentIntensityAnalyzer` + `vader_lexicon` | same idea; `neu`/`pos` can differ a little (same compound here) |

## sumy ([11.2](../11-Text-Generation-Summarization-and-QA/02-summarization-with-sumy.md))

| Task | Code | Output / note |
|---|---|---|
| Setup | `pip install sumy`, plus `nltk.download('punkt_tab')` | sumy uses NLTK to split sentences |
| Parse | `parser = PlaintextParser.from_string(text, Tokenizer("english"))` | from `sumy.parsers.plaintext` and `sumy.nlp.tokenizers` |
| Summarize | `LsaSummarizer()(parser.document, 2)` | the 2 best sentences, copied from the text (extractive) |
| Other methods | `LexRankSummarizer`, `LuhnSummarizer`, `TextRankSummarizer`, `EdmundsonSummarizer`, `KLSummarizer`, `SumBasicSummarizer`, `ReductionSummarizer` | in `sumy.summarizers.<name>`, e.g. `sumy.summarizers.lex_rank` |
| Stemmer, stop words | `s = LsaSummarizer(Stemmer("english"))`, `s.stop_words = get_stop_words("english")` | from `sumy.nlp.stemmers` and `sumy.utils` |
| Edmundson | set `bonus_words`, `stigma_words`, `null_words` first | needs your own keyword lists |

---

Source: [NLP Libraries in Python](https://www.geeksforgeeks.org/nlp/nlp-libraries-in-python/), [NLTK - NLP](https://www.geeksforgeeks.org/python/nltk-nlp/), [Tokenization Using Spacy](https://www.geeksforgeeks.org/nlp/tokenization-using-spacy-library/), [NLP Gensim Tutorial](https://www.geeksforgeeks.org/nlp/nlp-gensim-tutorial/), [Introduction to Hugging Face Transformers](https://www.geeksforgeeks.org/artificial-intelligence/introduction-to-hugging-face-transformers/), [TextBlob.sentiment() method](https://www.geeksforgeeks.org/python/python-textblob-sentiment-method/), [Sentiment Analysis using VADER - Using Python](https://www.geeksforgeeks.org/python/python-sentiment-analysis-using-vader/), [Text Summarization with Sumy](https://www.geeksforgeeks.org/nlp/mastering-text-summarization-with-sumy-a-python-library-overview/)

Previous: [12.3 Formula Sheet](03-formula-sheet.md) | [Chapter 12 home](README.md) | Next: [12.5 Interview Questions: Basics and Preprocessing](05-interview-questions-basics-and-preprocessing.md)
