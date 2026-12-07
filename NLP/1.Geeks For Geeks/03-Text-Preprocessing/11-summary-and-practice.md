# 3.11 Summary and Practice

## Quick summary

- **Regular expressions** (`re`) find, replace, split and check text: `*` 0 or more, `+` 1 or more, `?` 0 or 1, `^` and `$` anchors, `\d \w \s` classes, `( )` groups. `re.match` checks only the start. `re.search` scans everything.
- **Text normalization** makes text consistent: lowercase, remove numbers, punctuation and extra spaces, expand contractions, strip accents, fix spelling. It shrinks the vocabulary but can lose meaning.
- **Tokenization** splits text into tokens: word, character, subword, sentence or n-gram. Word tokens have the **OOV** problem. Subwords (**BPE**, **WordPiece**, **SentencePiece**) keep a small vocabulary with few or no OOV words.
- **BPE** keeps merging the most frequent neighbouring pair of symbols. WordPiece (BERT) marks inner pieces with `##`.
- **NLTK tokenizers** need `punkt_tab`: `sent_tokenize` (Punkt), `word_tokenize` ("Don't" to "Do" + "n't"), `TreebankWordTokenizer`, `WordPunctTokenizer` (splits at every symbol) and `RegexpTokenizer`. spaCy keeps "U.S." and "a.m." whole.
- **Stop words** are frequent, low-meaning words. NLTK's English list has 198 words in the current data. Remove them for search and BoW. Keep them (especially "not") for sentiment.
- **Punctuation removal**: `isalnum()`, `string.punctuation` with `translate`, or regex. Split sentences first, and watch "n't", decimals and emoticons.
- **Stemming** cuts suffixes by rules: fast, but stems may not be words. Porter, Snowball (Porter2, many languages), Lancaster (most aggressive), RegexpStemmer. Errors: **over-stemming** and **under-stemming**.
- **Lemmatization** gives the dictionary form using POS: `WordNetLemmatizer` (default `pos='n'`) and spaCy `lemma_`. Real words, slower.
- **POS tagging** labels each word (Penn Treebank: NN, VB, JJ...). NLTK `pos_tag` uses a perceptron. Backoff chain: Bigram -> Unigram -> Default. spaCy `pos_` (Universal) vs `tag_` (Penn).
- **Parsing** builds a tree from a grammar. Top-down (recursive descent, LL) vs bottom-up (shift-reduce, LR). Constituency (phrases) vs dependency (word -> head, spaCy `dep_`).
- A common order: regex clean-up -> split sentences -> split words -> POS tag -> lemmatize (or stem) -> lowercase and remove stop words and punctuation. The exact steps depend on the task.

## Practice questions

1. Write a regex that finds all hashtags in "Loving #NLP and #Python3 today".
   **Answer:** `re.findall(r'#\w+', text)` gives `['#NLP', '#Python3']`. `\w+` takes letters, digits and `_` after the `#`.
2. Tokenize "Don't stop!" with `word_tokenize` and with `WordPunctTokenizer`.
   **Answer:** `['Do', "n't", 'stop', '!']` and `['Don', "'", 't', 'stop', '!']`. Treebank rules keep the negation `n't`. WordPunct splits at every symbol.
3. A BPE learner sees the word counts {"h u g": 10, "p u g": 5, "h u g s": 5}. Which pair is merged first, and how often does it appear?
   **Answer:** `u g`, with 10 + 5 + 5 = **20**. The next best pair is `h u` with 10 + 5 = 15. After the merge the words are "h ug", "p ug" and "h ug s".
4. After NLTK stop word removal, how many tokens are left in "The movie was not good at all." (lowercased, with `word_tokenize`)? What is the problem?
   **Answer:** **3** tokens: `['movie', 'good', '.']`. "not" was removed, so the negative review now looks positive. Remove "not", "no" and "nor" from the stop set for sentiment tasks.
5. Give the Porter stem and the WordNet lemma (`pos='v'`) of "studies" and "went".
   **Answer:** "studies": stem `studi`, lemma `study`. "went": stem `went`, lemma `go`. Rules cannot handle irregular forms. The dictionary can.
6. True or false: `WordNetLemmatizer().lemmatize("better")` returns "good".
   **Answer:** **False.** It returns "better", because the default `pos` is `'n'` (noun). `lemmatize("better", pos="a")` returns "good".
7. Porter gives "univers" for both "university" and "universe". Which stemming error is this?
   **Answer:** **Over-stemming**: two words with different meanings get the same stem. Under-stemming is the opposite (alumnus to "alumnu", alumni to "alumni").
8. A tagger tags 1,000 test tokens and gets 874 right. A `DefaultTagger('NN')` gets 143 right on the same tokens. Give both accuracies. Why keep the default tagger?
   **Answer:** 874 / 1000 = **87.4 %** and 143 / 1000 = **14.3 %**. The default tagger is weak alone, but it is the last step of a backoff chain: it tags the words that the unigram tagger has never seen.
9. Spot the bug: a pipeline removes all punctuation and then calls `sent_tokenize` on "hello world. this is nlp. it is fun."
   **Answer:** With the full stops gone, Punkt finds no sentence ends and returns one sentence: `['hello world this is nlp it is fun']`. Split sentences first, then remove punctuation.
10. Is a shift-reduce parser top-down or bottom-up? Which NLTK parser fails on the rule `VP -> VP PP`?
    **Answer:** Shift-reduce is **bottom-up** (rightmost derivation in reverse). `RecursiveDescentParser` (top-down) fails, because the left-recursive rule makes it expand VP forever.

---

Source: [Natural Language Processing (NLP) Tutorial](https://www.geeksforgeeks.org/nlp/natural-language-processing-nlp-tutorial/)

Previous: [3.10 Parsing](10-parsing.md) | [Chapter 3 home](README.md) | Next chapter: [Chapter 4: Text Representation](../04-Text-Representation/README.md)
