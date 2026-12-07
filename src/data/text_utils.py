"""Shared text cleaning and tokenization for FAQ retrieval and matching."""

import re
import string
import unicodedata

import jieba


_PRICE = re.compile(r"[¥￥]\s*[0-9]+(?:,[0-9]{3})*(?:\.[0-9]+)?|[0-9]+(?:,[0-9]{3})*(?:\.[0-9]+)?\s*元")
_TRACKING = re.compile(
    r"((?:快递单号|物流单号|运单号|快递号|运单|面单号)\s*(?:是|为)?\s*[:：]?\s*)"
    r"(?<![A-Z0-9])[A-Z0-9]{8,30}(?![A-Z0-9])",
    re.IGNORECASE,
)
_TRACKING_PREFIX = re.compile(r"(?<![A-Z0-9])(?:SF|YT|JD|JT|STO|ZTO|EMS)[0-9]{8,24}(?![A-Z0-9])", re.IGNORECASE)
_PHONE = re.compile(r"(?<![0-9])(?:(?:\+?86)[ -]?)?1[3-9][0-9](?:[ -]?[0-9]{4}){2}(?![0-9])")
_ORDER = re.compile(r"[0-9]{10,}")
_REPEAT = re.compile(r"([!?.,;:~。！？、，；：…])\1+")
_SPACE = re.compile(r"\s+")
_ENTITY = re.compile(r"(<(?:ORDER_ID|PHONE|PRICE|TRACKING_ID)>)")


def normalize_text(text: str) -> str:
    """Normalize width, whitespace and punctuation, then mask transactional entities."""
    text = unicodedata.normalize("NFKC", text)
    text = "".join(
        char for char in text
        if char.isspace() or unicodedata.category(char) not in {"Cc", "Cf", "Cs"}
    )
    text = _SPACE.sub(" ", text).strip()
    text = _PRICE.sub("<PRICE>", text)
    text = _TRACKING.sub(r"\1<TRACKING_ID>", text)
    text = _TRACKING_PREFIX.sub("<TRACKING_ID>", text)
    text = _PHONE.sub("<PHONE>", text)
    text = _ORDER.sub("<ORDER_ID>", text)
    return _REPEAT.sub(r"\1", text)


def normalized_key(text: str) -> str:
    """Ignore case, punctuation and whitespace when checking text overlap."""
    text = normalize_text(text).casefold()
    return "".join(
        char for char in text
        if not (char.isspace() or char in string.punctuation or unicodedata.category(char).startswith("P"))
    )


def tokenize(text: str) -> list[str]:
    """Segment Chinese with jieba and keep each entity placeholder as one token."""
    tokens = []
    for chunk in _ENTITY.split(normalize_text(text)):
        if _ENTITY.fullmatch(chunk):
            tokens.append(chunk)
        else:
            tokens.extend(token.casefold() for token in jieba.cut(chunk) if any(char.isalnum() for char in token))
    return tokens


def char_ngrams(text: str, min_n: int = 2, max_n: int = 3) -> list[str]:
    """Extract overlapping character n-grams in ascending length order."""
    if not 1 <= min_n <= max_n:
        raise ValueError("expected 1 <= min_n <= max_n")
    key = normalized_key(text)
    return [key[start:start + n] for n in range(min_n, max_n + 1) for start in range(len(key) - n + 1)]

