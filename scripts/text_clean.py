"""Shared headline cleanup, used on Potrika and reusable on newly scraped headlines.

Cleanup, in order:
  1. csebuetnlp's Bangla normalizer with its default settings, as BanglaBERT expects
     (install: pip install git+https://github.com/csebuetnlp/normalizer).
  2. Collapse whitespace: any run of spaces, tabs, newlines or non-breaking spaces
     becomes one space, with none at either end.
A headline is kept only if the result contains at least one character in the
Bengali Unicode block, U+0980 to U+09FF.

Word tokens: TOKEN_PATTERN keeps whole Bangla words, as runs of Bengali-block
characters, zero-width (non-)joiners and \\w. scikit-learn's default pattern
uses \\w alone, which does not match Bangla vowel signs and so cuts words into
fragments. Use TOKEN_PATTERN as token_pattern in TfidfVectorizer, or tokenize().

Usage:
    from text_clean import clean_headline, has_bangla, clean_headlines, tokenize, TOKEN_PATTERN
    clean_headline(" ঢাকা   আন্তর্জাতিক বাণিজ্য মেলা ")   # one string
    df["headline"] = clean_headlines(df["Heading"])       # a pandas Series
    df = df[df["headline"].map(has_bangla)]
    tokenize("রোজার আগেই ২ লাখ টন পেঁয়াজ আমদানি")          # ['রোজার', 'আগেই', '২', ...]
"""
import re

from normalizer import normalize

TOKEN_PATTERN = r"[ঀ-৿‌‍\w]+"
_TOKEN = re.compile(TOKEN_PATTERN)
_WHITESPACE = re.compile(r"\s+")
_BANGLA_CHAR = re.compile(r"[ঀ-৿]")


def tokenize(text: str) -> list:
    """Split a headline into word tokens exactly as the TF-IDF word features do."""
    return _TOKEN.findall(text)


def clean_headline(text) -> str:
    """Normalize one headline and collapse its whitespace. Missing values become ""."""
    if text is None or text != text:  # None or NaN
        return ""
    return _WHITESPACE.sub(" ", normalize(str(text))).strip()


def has_bangla(text) -> bool:
    """True if the text contains at least one character in U+0980 to U+09FF."""
    return isinstance(text, str) and _BANGLA_CHAR.search(text) is not None


def clean_headlines(series):
    """Apply clean_headline to a pandas Series.

    Each distinct value is normalized once and the results are mapped back,
    because the normalizer is slow and headlines repeat.
    """
    unique = series.drop_duplicates()
    lookup = dict(zip(unique, (clean_headline(t) for t in unique)))
    return series.map(lookup)
