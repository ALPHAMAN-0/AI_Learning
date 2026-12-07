# 3.1 Regular Expressions for Text

> **In one line:** A **regular expression (regex)** is a short pattern that describes a set of strings. We use it to find, replace, split or check text.

## Simple idea

A regex is like a "wanted" poster for text. It does not name one word. It describes a shape: "some letters, then an @, then a dot and more letters". Python reads the text and points at every piece that fits the poster.

## Key points

- Python's regex module is **`re`**. Write patterns as raw strings, `r'...'`, so that a backslash such as `\d` reaches the regex unchanged.
- Main functions: `re.findall` (every match, as a list), `re.search` (first match anywhere), `re.match` (match only at the start), `re.sub` (replace), `re.split` (split) and `re.compile` (save a pattern to reuse).
- Why it matters (GfG): fast **pattern matching**, **data validation** (emails, phone numbers, URLs, passwords), **search and replace**, tools such as Google Analytics, and support in almost every language and editor.
- In NLP, regex is the first cleaning tool: remove digits, URLs or HTML tags, pull out emails or hashtags, and build tokenizers (`RegexpTokenizer`, 3.4). It sees only characters, never meaning.

## Building blocks

| Pattern | Meaning | Example | Matches |
|---|---|---|---|
| `*` | previous item 0 or more times | `ab*c` | ac, abc, abbc |
| `+` | previous item 1 or more times | `ab+c` | abc, abbc (not ac) |
| `?` | previous item 0 or 1 time | `colou?r` | color, colour |
| `{m}`, `{m,}`, `{m,n}` | exactly m, at least m, m to n times | `\d{2,4}` | 22, 333, 4444 |
| `.` | any one character except a newline | `.*` | any text |
| `^`, `$` | **anchors**: start and end of the string | `^\d{3}`, `\d{3}$` on "901-333" | 901, 333 |
| `[abc]`, `[^abc]` | one of a, b, c; any character except a, b, c | `[^aeiou ]` | non-vowels: n, l, p in "nlp" |
| `\d`, `\w`, `\s` | digit; word character (letter, digit, `_`); whitespace | `\w+` | one word |
| `\D`, `\W`, `\S` | the opposites: non-digit, non-word, non-space | `\W+` | runs of symbols |
| `\b` | word boundary | `\bcat\b` | "cat", not "category" |
| `( )`, `\|` | **group**; OR | `(jpg\|png\|gif)` | one of the three |

GfG's example `^[a-zA-Z0-9_-]+\.(jpg|png|gif)$` checks a filename: letters, digits, `_` or `-`, then `.jpg`, `.png` or `.gif`, and nothing else (`file123.jpg` passes).

## Example: cleaning a message

```python
import re

text = "Contact: ali_99@mail.com, sara.k@uni.edu! Call 555-0199 by 5 PM."

print(re.findall(r'[\w.]+@\w+\.\w+', text))     # find emails
# ['ali_99@mail.com', 'sara.k@uni.edu']
print(re.sub(r'\d+', '', text))                  # remove digits
# Contact: ali_@mail.com, sara.k@uni.edu! Call - by  PM.
print(re.split(r'[^A-Za-z]+', "Hi!! NLP, 2024: fun & easy"))   # split on non-letters
# ['Hi', 'NLP', 'fun', 'easy']
print(re.sub(r'<[^>]+>', '', "<p>Hello <b>world</b></p>"))    # strip HTML tags
# Hello world
```

Removing digits also broke the first email (`ali_@mail.com`). Extract what you need first, then clean.

## Groups, match vs search, greedy vs lazy

```python
m = re.search(r'([\w.]+)@(\w+)\.(\w+)', text)
print(m.group(0), m.group(1), m.group(2))   # ali_99@mail.com ali_99 mail
print(re.match(r'\d+', "abc 123"))          # None: match() looks only at the start
print(re.search(r'\d+', "abc 123").group()) # 123
print(re.findall(r'<.*>', "<p>Hi</p>"))     # greedy: ['<p>Hi</p>']
print(re.findall(r'<.*?>', "<p>Hi</p>"))    # lazy:   ['<p>', '</p>']
```

Each pair of brackets is a **group**: `group(0)` is the whole match, `group(1)` the first bracket, and so on.

## Remember for exams

- `*` is 0 or more, `+` is 1 or more, `?` is 0 or 1. Inside brackets `[^...]` means NOT. Outside brackets, `^` means the start of the string.
- `re.match` checks only the start of the string. `re.search` scans the whole string. `re.findall` returns every match.
- `.*` is **greedy** (takes as much as it can). `.*?` is lazy (takes as little as it can).
- `\w` matches letters, digits and the underscore, not only letters.

---

Source: [Regex Tutorial - How to write Regular Expressions](https://www.geeksforgeeks.org/dsa/write-regular-expressions/)

[Chapter 3 home](README.md) | Next: [3.2 Text Normalization](02-text-normalization.md)
