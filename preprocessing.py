"""
Text preprocessing for the AI Fake News Detector.

This module is used in TWO places:
  1. train_model.py  -> to clean the training data
  2. app.py          -> inside the saved pipeline, to clean the user's input

Because the same function is stored inside the trained pipeline, the text a
user pastes into the app is cleaned in exactly the same way as the training
data. That consistency matters: a model only works well on input that looks
like the data it was trained on.

Shortcut removal (important for an honest model)
------------------------------------------------
While inspecting the ISOT dataset we found that about 99% of the REAL articles
contain the "(Reuters)" dateline, e.g. "WASHINGTON (Reuters) - ...".
If we keep it, the model can simply learn "contains 'Reuters' -> REAL" and still
get a high score without learning anything about the writing itself.
We therefore remove source signatures from BOTH classes:
  * the "CITY (Reuters) -" dateline and every remaining mention of "Reuters"
  * URLs, Twitter handles and "pic.twitter.com" links
  * image-credit lines such as "Featured image via ..." and "Getty Images"
"""

from __future__ import annotations

import re
from typing import Iterable

import numpy as np

# --- Source signatures that would let the model "cheat" ---------------------
_DATELINE = re.compile(
    r"^\s*[A-Za-z][A-Za-z .,/'\-]{0,80}\(\s*Reuters\s*\)\s*[-–—]\s*",
    flags=re.IGNORECASE,
)
_REUTERS = re.compile(r"\breuters?\b", flags=re.IGNORECASE)
_URL = re.compile(r"(https?://\S+|www\.\S+|\S+\.(com|org|net|co)/\S*)", re.IGNORECASE)
_PIC_TWITTER = re.compile(r"pic\.twitter\.com/\S+", re.IGNORECASE)
_HANDLE = re.compile(r"@\w+")
_IMAGE_CREDIT = re.compile(
    r"(featured image via|image via|photo by|photo via|getty images?)[^.\n]*",
    re.IGNORECASE,
)

# --- General normalisation ---------------------------------------------------
_APOSTROPHES = re.compile(r"[’‘'`´]")
_NON_LETTERS = re.compile(r"[^a-z\s]")
_SPACES = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Clean one news text and return a normalised lowercase string.

    Steps:
      1. remove source signatures (Reuters dateline, URLs, handles, image credits)
      2. turn apostrophes into spaces ("couldn't" -> "couldn t") so both
         classes are written the same way (the fake files already use spaces)
      3. lowercase
      4. keep letters only (numbers and punctuation are removed)
      5. collapse repeated whitespace
    Stop-word removal happens later, inside the TF-IDF vectorizer.
    """
    if not isinstance(text, str):
        text = "" if text is None else str(text)

    text = _DATELINE.sub(" ", text)
    text = _PIC_TWITTER.sub(" ", text)
    text = _URL.sub(" ", text)
    text = _HANDLE.sub(" ", text)
    text = _IMAGE_CREDIT.sub(" ", text)
    text = _REUTERS.sub(" ", text)

    text = _APOSTROPHES.sub(" ", text)
    text = text.lower()
    text = _NON_LETTERS.sub(" ", text)
    text = _SPACES.sub(" ", text).strip()
    return text


def clean_texts(texts: Iterable[str]) -> np.ndarray:
    """Vectorised version used as the first step of the scikit-learn Pipeline."""
    return np.array([clean_text(t) for t in texts], dtype=object)


def raw_light_clean(texts: Iterable[str]) -> np.ndarray:
    """Lowercase only, NO shortcut removal.

    Used exclusively by the 'shortcut audit' in train_model.py to show how much
    the score is inflated when the Reuters signature is left in the data.
    It is never used by the deployed model.
    """
    return np.array([str(t).lower() for t in texts], dtype=object)


def word_count(text: str) -> int:
    """Number of words in a (raw) text."""
    return len(str(text).split())
