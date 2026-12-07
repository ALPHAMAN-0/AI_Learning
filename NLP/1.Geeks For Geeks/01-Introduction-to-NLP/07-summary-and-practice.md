# 1.7 Summary and Practice

## Quick summary

- **NLP** helps computers understand, interpret and produce human language, in text and speech (1.1).
- The NLP pipeline: input, preprocessing, language analysis, representation (text to **vectors**), model training, output.
- Common tasks: text classification, sentiment analysis, machine translation, NER, summarization, question answering.
- **NLU** = understanding (intent, slots, context). **NLG** = writing text from data. Both are parts of **NLP** (1.2).
- NLU's risk is a wrong intent. NLG's risk is unsupported facts, and NLG is the hardest to evaluate (BLEU, ROUGE, humans).
- The five phases: **lexical and morphological**, **syntactic**, **semantic**, **discourse integration**, **pragmatic** (1.3).
- Lexical = tokens and POS tags. Morphological = stems and lemmas. Syntactic = grammar and the parse tree. Semantic = meaning, NER and word sense disambiguation.
- Discourse = links across sentences (pronouns, **anaphora**). Pragmatic = intended meaning ("Can you pass the salt?" is a request).
- NLP matters for talking to computers, information extraction, automation, translation, healthcare, content, security and research (1.4).
- Its four building blocks are syntax, semantics, pragmatics and discourse. Its main challenges are **ambiguity**, many languages, privacy and **bias**.
- Applications: chatbots, autocomplete, voice assistants, translation, sentiment analysis, grammar checkers, email filtering (1.5).
- Trends: multilingual, multimodal, efficient, grounded (RAG), fair and explainable models (1.6).

## Practice questions

1. Which phase handles each case? (a) "She" refers to "Taylor". (b) "Apple eats a John." is rejected as meaningless. (c) "Apple eats John an." is rejected. (d) "Can you open the window?" is read as a request.
   **Answer:** (a) Discourse integration. (b) Semantic analysis. (c) Syntactic analysis. (d) Pragmatic analysis.
2. How many tokens does NLTK's `word_tokenize` give for "I am reading a book."?
   **Answer:** **6**: `['I', 'am', 'reading', 'a', 'book', '.']`. The full stop is a token too.
3. Text: "Riya left her phone at the bank. Can you bring it to her?" How many words of the second sentence must be linked back to the first sentence, and to what?
   **Answer:** **2**: "it" = the phone and "her" = Riya. "you" is the listener, not someone in the text. This is anaphora resolution (discourse integration).
4. A stemmer and a lemmatizer read "studies" and "better". What does each give?
   **Answer:** The Porter stemmer gives "studi" and "better" (rules only). The WordNet lemmatizer gives "study" and, told that "better" is an adjective, "good". A lemmatizer always gives a real dictionary word.
5. NLU or NLG? (a) Find the intent `book_flight`. (b) Write a weather report from temperature data. (c) Fill the slot `city = Paris`. (d) Write a match report from a score sheet.
   **Answer:** (a) NLU. (b) NLG. (c) NLU. (d) NLG.
6. True or false: NLU and NLG are separate fields outside NLP.
   **Answer:** **False.** Both are subsets of NLP.
7. Put the pipeline steps in order: training, output, preprocessing, input, representation, analysis.
   **Answer:** Input, preprocessing, analysis, representation, training, output.
8. "I saw the man with the telescope." What problem does this show?
   **Answer:** **Ambiguity**: did I use the telescope, or did the man have it? Two parse trees fit the grammar (syntactic ambiguity), so the system needs context to choose.
9. Which core task is behind (a) a spam filter, (b) a dashboard of review opinions, (c) search autocomplete?
   **Answer:** (a) Text classification. (b) Sentiment analysis. (c) Language modelling: predicting the next words.
10. Why is a generated summary harder to evaluate than an intent classifier? Name one metric for each.
    **Answer:** An intent has one right label, so you can use accuracy. Many different summaries can be good, so scores like **ROUGE** need help from human judgement.

---

Source: [Natural Language Processing (NLP) Tutorial](https://www.geeksforgeeks.org/nlp/natural-language-processing-nlp-tutorial/)

Previous: [1.6 The Future of NLP: Trends](06-future-of-nlp.md) | [Chapter 1 home](README.md) | Next chapter: [Chapter 2: NLP Libraries in Python](../02-NLP-Libraries-in-Python/README.md)
