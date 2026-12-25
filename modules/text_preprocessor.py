"""NLP text preprocessing utilities for ResumeIQ.

Handles Unicode normalization, bullet cleanup, technical-token-aware tokenization,
stopword filtering, weak phrase detection, and measurable impact extraction.
"""

from __future__ import annotations

import re
import unicodedata


# Domain-aware stopwords: removes common filler words while preserving short
# programming language tokens (e.g., 'c', 'r', 'go') when tokenized appropriately.
STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "about", "above", "across", "after", "again", "against", "all",
        "am", "an", "and", "any", "are", "as", "at", "be", "because", "been",
        "before", "being", "below", "between", "both", "but", "by", "can",
        "could", "did", "do", "does", "doing", "down", "during", "each", "few",
        "for", "from", "further", "had", "has", "have", "having", "he", "her",
        "here", "hers", "herself", "him", "himself", "his", "how", "i", "if",
        "in", "into", "is", "it", "its", "itself", "just", "me", "more",
        "most", "my", "myself", "no", "nor", "not", "now", "of", "off", "on",
        "once", "only", "or", "other", "our", "ours", "ourselves", "out",
        "over", "own", "same", "she", "should", "so", "some", "such", "than",
        "that", "the", "their", "theirs", "them", "themselves", "then", "there",
        "these", "they", "this", "those", "through", "to", "too", "under",
        "until", "up", "very", "was", "we", "were", "what", "when", "where",
        "which", "while", "who", "whom", "why", "will", "with", "would", "you",
        "your", "yours", "yourself", "yourselves", "etc", "including", "using",
        "used", "use", "work", "working", "team", "ability", "strong", "good",
        "experience", "knowledge", "looking", "seeking", "join", "role",
        "candidate", "must", "plus", "bonus", "preferred", "required",
        "responsibilities", "qualifications", "requirements", "years", "year",
    }
)

# Strong action verbs valued in technical resumes
STRONG_ACTION_VERBS: frozenset[str] = frozenset(
    {
        "architected", "automated", "built", "configured", "created", "debugged",
        "delivered", "deployed", "designed", "developed", "engineered", "enhanced",
        "established", "evaluated", "executed", "implemented", "improved",
        "increased", "integrated", "launched", "led", "maintained", "migrated",
        "modeled", "optimized", "orchestrated", "pioneered", "processed",
        "published", "reduced", "refactored", "researched", "resolved", "scaled",
        "shipped", "streamlined", "tested", "trained", "transformed", "validated",
    }
)

# Passive / weak phrasing patterns to flag for resume improvement
WEAK_PHRASES: tuple[str, ...] = (
    "worked on",
    "responsible for",
    "helped with",
    "assisted in",
    "duties included",
    "tasked with",
    "dealt with",
    "participated in",
    "basic knowledge of",
)

# Regex detecting quantified metrics (percentages, multipliers, scale, currency, latency)
QUANTIFIED_METRIC_REGEX = re.compile(
    r"""
    (?:\b\d+(?:\.\d+)?\s*%)                         # e.g., 18%, 99.5 %
    |(?:\b\d+(?:\.\d+)?\s*[xX]\b)                   # e.g., 3x faster
    |(?:\b\d{1,3}(?:,\d{3})+\+?\b)                  # e.g., 12,000+ tickets
    |(?:\b\d+(?:\.\d+)?\s*(?:k|m|b|ms|sec|s|gb|tb|mb)\b) # e.g., 50ms, 10k, 2GB
    |(?:[$₹€£]\s*\d+(?:[.,]\d+)?\s*[kmbKMB]?)       # e.g., $50K, ₹2L
    |(?:\b\d+\+\s*(?:users|tests|apis|endpoints|projects|clients|models|components|pages|records|students)\b)
    """,
    re.VERBOSE | re.IGNORECASE,
)

# Preserves tech tokens like c++, c#, .net, node.js, ci/cd, tf-idf
TECH_TOKEN_REGEX = re.compile(
    r"(?:c\+\+|c#|\.net|node\.js|vue\.js|next\.js|react\.js|express\.js|ci/cd|tf-idf|pl/sql|t-sql|[a-zA-Z][a-zA-Z0-9_+#./-]*)"
)


def normalize_text(text: str | None) -> str:
    """Normalize Unicode characters, line endings, and excess whitespace."""
    if not text:
        return ""
    cleaned = unicodedata.normalize("NFKC", text)
    # Standardize common bullet characters to a simple dash
    cleaned = re.sub(r"[•●▪▫■□◆◇‣⁃◦∙]", "-", cleaned)
    # Normalize curly quotes and long dashes
    cleaned = cleaned.replace("\u2018", "'").replace("\u2019", "'")
    cleaned = cleaned.replace("\u201c", '"').replace("\u201d", '"')
    cleaned = cleaned.replace("\u2013", "-").replace("\u2014", "-")
    # Standardize line endings
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")
    # Collapse horizontal whitespace while preserving line breaks
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in cleaned.split("\n")]
    # Collapse 3+ blank lines down to 2
    normalized = "\n".join(lines)
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    return normalized.strip()


def preprocess_for_tfidf(text: str | None) -> str:
    """Preprocess text for TF-IDF vectorization while retaining technical symbols.

    Converts special technical tokens (e.g., C++, C#, Node.js, CI/CD) into
    canonical alphanumeric forms so TfidfVectorizer never drops them.
    """
    if not text:
        return ""
    lowered = normalize_text(text).lower()

    # Protect key technical symbols before stripping punctuation
    symbol_map = {
        "c++": " cpp ",
        "c#": " csharp ",
        ".net": " dotnet ",
        "node.js": " nodejs ",
        "next.js": " nextjs ",
        "vue.js": " vuejs ",
        "react.js": " reactjs ",
        "express.js": " expressjs ",
        "ci/cd": " cicd ",
        "tf-idf": " tfidf ",
        "scikit-learn": " scikitlearn ",
        "power bi": " powerbi ",
        "spring boot": " springboot ",
        "rest api": " restapi ",
        "restful": " restapi ",
        "machine learning": " machine_learning ",
        "deep learning": " deep_learning ",
        "data structures": " data_structures ",
        "natural language processing": " nlp ",
        "sql": " sql ",
    }
    for src, dst in symbol_map.items():
        lowered = lowered.replace(src, dst)

    # Remove URLs and emails so they don't pollute semantic similarity
    lowered = re.sub(r"\S+@\S+", " ", lowered)
    lowered = re.sub(r"https?://\S+|www\.\S+", " ", lowered)

    # Keep alphanumeric and underscores
    lowered = re.sub(r"[^a-z0-9_\s]", " ", lowered)
    tokens = [
        tok for tok in lowered.split()
        if (tok not in STOPWORDS) and (len(tok) > 1 or tok in {"c", "r"})
    ]
    return " ".join(tokens)


def extract_quantified_metrics(text: str | None) -> list[str]:
    """Return all detected quantified achievement tokens from text."""
    if not text:
        return []
    matches = [m.group(0).strip() for m in QUANTIFIED_METRIC_REGEX.finditer(text)]
    # Preserve order while deduplicating
    return list(dict.fromkeys(matches))


def detect_action_verbs(text: str | None) -> list[str]:
    """Return unique strong action verbs found in text."""
    if not text:
        return []
    words = set(re.findall(r"\b[a-zA-Z]+\b", text.lower()))
    return sorted(words.intersection(STRONG_ACTION_VERBS))


def detect_weak_phrases(text: str | None) -> list[str]:
    """Return passive or weak resume phrases detected in text."""
    if not text:
        return []
    lowered = text.lower()
    return [phrase for phrase in WEAK_PHRASES if phrase in lowered]


def count_words(text: str | None) -> int:
    """Count word tokens accurately in normalized text."""
    if not text:
        return 0
    return len(re.findall(r"\b\w+\b", text))
