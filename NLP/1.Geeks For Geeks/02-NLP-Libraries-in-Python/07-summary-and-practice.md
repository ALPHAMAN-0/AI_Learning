# 2.7 Summary and Practice

## Quick summary

- GfG lists 15 Python NLP libraries. The five used most are **NLTK**, **spaCy**, **TextBlob**, **Gensim** and **Hugging Face Transformers** (2.1).
- Pick by the job: NLTK to learn, spaCy for fast pipelines, TextBlob or **VADER** for quick sentiment, Gensim for topics and vectors, Transformers for pre-trained deep models.
- **NLTK**: `word_tokenize`, `sent_tokenize`, `PorterStemmer`, `WordNetLemmatizer`, `pos_tag`, `ne_chunk`. Data comes from `nltk.download('punkt_tab')` and friends (2.2).
- **Stemming** cuts endings by rules ("communication" to "commun"). **Lemmatization** gives the dictionary form and needs the POS.
- **spaCy**: `spacy.blank("en")` is a tokenizer only. `spacy.load("en_core_web_sm")` adds tok2vec, tagger, parser, attribute_ruler, lemmatizer and ner (2.3).
- spaCy tokens: `token.pos_`, `token.tag_`, `token.dep_`, `token.lemma_`. Entities: `doc.ents`, `ent.label_`.
- **TextBlob**: `.sentiment` gives **polarity** (-1 to 1) and **subjectivity** (0 to 1). `.words` drops punctuation, `.sentences` splits sentences (2.4).
- **Gensim**: `Dictionary`, `doc2bow`, `TfidfModel`, `MatrixSimilarity`, `Word2Vec`, `LdaModel`, `LsiModel`, `gensim.downloader` (2.5).
- Gensim 4 names: `vector_size`, `epochs`, `model.wv.index_to_key`. `gensim.summarization` was removed in 4.0.
- **Transformers**: `pipeline()` for quick tasks, `AutoTokenizer` + `AutoModel` for control, models from the **Hub** (2.6).
- Transformers 5 is **PyTorch only**. The summarization, translation, text2text-generation and question-answering pipelines are gone: use `AutoModelForSeq2SeqLM` + `generate()`.

## Practice questions

1. Which library would you pick? (a) Sentiment of tweets full of emojis. (b) NER on a million news articles in a web app. (c) Find 10 topics in 50,000 forum posts. (d) Learn how a Porter stemmer behaves.
   **Answer:** (a) **VADER**: rule-based and made for social media. (b) **spaCy**: fast production pipeline with NER (or a transformer model if accuracy matters most). (c) **Gensim** LDA. (d) **NLTK**.
2. Spot the bug (gensim 4): `Word2Vec(sentences, size=100, iter=10)`.
   **Answer:** gensim 4 renamed the arguments: `Word2Vec(sentences, vector_size=100, epochs=10)`.
3. Gensim TF-IDF with 4 documents: a word appears in 1 of them, twice. What is its weight before normalization?
   **Answer:** idf = log2(4/1) = **2**, tf = 2, so weight = 2 x 2 = **4**. (Gensim then scales the document vector to length 1.)
4. A word appears in all 4 documents. What is its gensim idf, and what does that mean?
   **Answer:** log2(4/4) = **0**. A word found everywhere carries no information, so its weight is 0 and gensim drops it.
5. TextBlob returns `Sentiment(polarity=-0.8, subjectivity=0.9)`. Describe the sentence.
   **Answer:** Strongly **negative** (close to -1) and highly **opinion-based** (close to 1), like "I hate bugs in my code."
6. How many tokens does `spacy.blank("en")` make from "Let's go!"?
   **Answer:** **4**: `['Let', "'s", 'go', '!']`. "Let's" splits by an exception rule, and "!" is cut off as a suffix.
7. True or false: `nlp.pipe_names` for `en_core_web_sm` includes the tokenizer.
   **Answer:** **False.** The tokenizer always runs first but is not listed. The list is `['tok2vec', 'tagger', 'parser', 'attribute_ruler', 'lemmatizer', 'ner']`.
8. What happens with `pipeline("summarization")` in transformers 5, and what do you use instead?
   **Answer:** It raises a `KeyError` saying the task was removed. Load a seq2seq model such as T5 with `AutoTokenizer` + `AutoModelForSeq2SeqLM`, add the "summarize: " prefix and call `model.generate()`, or use `text-generation` with a chat model.
9. Why does `from gensim.summarization import summarize` fail today?
   **Answer:** The `gensim.summarization` module was **removed in gensim 4.0**. Use Sumy (11.2) or a Hugging Face model (11.1).
10. NLTK stems "studies" to "studi". What does the WordNet lemmatizer give, and why is it different?
    **Answer:** "study". The stemmer only cuts endings by rules. The lemmatizer looks the word up in WordNet and returns a real dictionary word.

---

Source: [Natural Language Processing (NLP) Tutorial](https://www.geeksforgeeks.org/nlp/natural-language-processing-nlp-tutorial/)

Previous: [2.6 Hugging Face Transformers](06-hugging-face-transformers.md) | [Chapter 2 home](README.md) | Next chapter: [Chapter 3: Text Preprocessing](../03-Text-Preprocessing/README.md)
