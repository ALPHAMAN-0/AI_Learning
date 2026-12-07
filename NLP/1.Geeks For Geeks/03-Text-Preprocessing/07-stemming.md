# 3.7 Stemming

> **In one line:** **Stemming** cuts suffixes (and sometimes prefixes) off a word by fixed rules to get a rough root, the **stem**, such as "running" to "run". The stem may not be a real word.

## Simple idea

A hedge trimmer cuts every bush to the same shape, fast, without looking closely at each plant. Most cuts are fine. Some cut too much, and some too little. Stemming trims words the same way.

## Key points

- Rule-based and fast. It uses no dictionary, no context and no part of speech.
- Purpose: group word forms, so "connect", "connected" and "connection" count as one feature. Used in search engines and information retrieval, text classification, document clustering and sentiment analysis.
- Stems need not be words: "happily" gives "happili", "studies" gives "studi".
- Irregular forms are not handled: "went" and "children" stay as they are. That needs lemmatization (3.8).
- NLTK's stemmers lowercase the word first ("Running" gives "run").
- **Over-stemming**: different words get the same stem. "university" and "universe" both give "univers".
- **Under-stemming**: related words get different stems. Porter gives "alumnu" for "alumnus" but "alumni" for "alumni".

## Types of stemmers (NLTK)

1. **Porter**: the classic English stemmer, a series of suffix rules. GfG's sample rule: "EED becomes EE" turns "agreed" into "agree" in the first step. A later step drops the final "e", so NLTK's full stemmer returns **"agre"**.
2. **Snowball** (Porter2): an improved Porter by the same author. It supports many languages (`SnowballStemmer.languages`: English, French, German, Spanish, Russian, Arabic and more).
3. **Lancaster**: applies its rules again and again. It is the most aggressive and gives very short stems ("organization" gives "org").
4. **RegexpStemmer**: removes whatever suffix your regex matches. `RegexpStemmer('ing$')` turns "running" into "runn".
5. **Krovetz**: a gentle, dictionary-aware stemmer ("children" to "child"). It is not in NLTK.

## Code and real outputs

```python
from nltk.stem import PorterStemmer, LancasterStemmer, SnowballStemmer, RegexpStemmer

porter, lancaster = PorterStemmer(), LancasterStemmer()
snowball = SnowballStemmer('english')
for w in ["running", "happily", "studies", "fairly", "generously",
          "caring", "organization", "university", "better", "went"]:
    print(w, porter.stem(w), lancaster.stem(w), snowball.stem(w))

print(RegexpStemmer('ing$').stem('running'))   # runn
```

| Word | Porter | Lancaster | Snowball |
|---|---|---|---|
| running | run | run | run |
| happily | happili | happy | happili |
| studies | studi | study | studi |
| fairly | fairli | fair | fair |
| generously | gener | gen | generous |
| caring | care | car | care |
| organization | organ | org | organ |
| university | univers | univers | univers |
| better | better | bet | better |
| went | went | went | went |

- Lancaster over-stems most: "caring" becomes "car" and "organization" becomes "org", which mean other things.
- Snowball fixes some odd Porter stems ("fairly" to "fair", "generously" to "generous").
- No stemmer turns "went" into "go".

**Update:** GfG calls Snowball "more aggressive" than Porter. In these real outputs it is often gentler. Lancaster is the aggressive one.

**Update:** GfG's table says stemming turns "better" into "bet". Only Lancaster does that. Porter and Snowball leave "better" unchanged.

## Remember for exams

- Stemming = rules, fast, may give non-words. Lemmatization (3.8) = dictionary + part of speech, slower, real words.
- Over-stemming merges unrelated words (university, universe). Under-stemming splits related words (alumnus, alumni).
- Lancaster is the most aggressive. Snowball (Porter2) is the improved, multi-language Porter.

---

Source: [Introduction to Stemming](https://www.geeksforgeeks.org/machine-learning/introduction-to-stemming/)

Previous: [3.6 Punctuation Removal](06-punctuation-removal.md) | [Chapter 3 home](README.md) | Next: [3.8 Lemmatization](08-lemmatization.md)
