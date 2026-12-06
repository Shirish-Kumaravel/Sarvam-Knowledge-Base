"""Make conservative publisher-linked search blocks without a language model.

These are search hints, not a semantic interpretation or a checklist of proven
facts. A publisher list does not assign claims to publishers, and publication
ordering is something for the answerer to check rather than assume in a filter.
The caller always retains an unfiltered search of the complete original query.
"""

from collections import defaultdict
from datetime import datetime
import re
import unicodedata


_REPORTING = re.compile(
    r"(?:reports?|reported|describes?|described|claims?|states?|suggests?|warns?|"
    r"discusses?|discussed|focus(?:es)?\s+on|proposes?|details?|links?|associates?|"
    r"alleges?|confirms?|ranks?)\b", re.IGNORECASE,
)
_ATTRIBUTION = re.compile(
    r"(?:according\s+to|(?:as\s+)?(?:reported|described|discussed|stated|covered|"
    r"mentioned|recognized)\s+(?:by|on|in))\s*['\"‘“]?$", re.IGNORECASE,
)
_ARTICLE_FROM = re.compile(
    r"\b(?:article|report|piece|update)\s+(?:from|by|in)\s*(?:the\s+)?['\"‘“]?$",
    re.IGNORECASE,
)
_STRUCTURAL = re.compile(
    r"^(?:(?:does|do|did|is|was|were|the|a|an|another|second|other|also|then|"
    r"by|on|as|per|from|in|report|article|piece|page|update|according|to|"
    r"reported|described|discussed|covered|mentioned|one|two|three|first|third|fourth)\b[\W_]*)*$", re.IGNORECASE,
)
_CONNECTOR = re.compile(r";|\b(?:while|whereas|and|but|than|before|after)\b", re.IGNORECASE)
_DATE_TAIL = re.compile(
    r"(?:[—;]\s*|\band\s+)(?:was|were|is|are)\s+[^?;]{0,140}?"
    r"\b(?:published|dated)\b[^?;]{0,100}?\b(?:before|after|earlier|later)\b",
    re.IGNORECASE,
)
_MONTHS = ("January|February|March|April|May|June|July|August|September|October|November|December")
_PUBLISHED_ON = re.compile(
    rf"\bpublished\s+on\s+(\d{{4}}-\d{{2}}-\d{{2}}|(?:{_MONTHS})\s+\d{{1,2}},?\s+\d{{4}})\b",
    re.IGNORECASE,
)
_NAMED_SOURCE = r"(?P<name>[A-Z][\w’'./-]*(?:\s+[A-Z][\w’'./-]*){0,6})"
_SOURCE_DESCRIPTIONS = (
    re.compile(r"\b(?i:a|an|another|separate)\s+" + _NAMED_SOURCE
               + r"\s+(?i:article|report|piece)\b"),
    re.compile(r"\b(?i:article|report|piece|update)\s+(?i:from|by|in)\s+['\"‘“]?" + _NAMED_SOURCE),
    re.compile(r"\b(?i:another)\s+(?i:from|by|in)\s+['\"‘“]?" + _NAMED_SOURCE),
    re.compile(r"\b(?i:according\s+to|(?:as\s+)?(?:reported|described|discussed|covered|mentioned)\s+by)"
               r"\s+['\"‘“]?" + _NAMED_SOURCE),
)


def publisher_key(value: str) -> str:
    """Normalize search keys only; do not rewrite the source's original metadata."""
    if not isinstance(value, str):
        return ""
    value = unicodedata.normalize("NFKC", value).casefold()
    return " ".join(re.findall(r"[^\W_]+", value))


def _publisher_patterns(publishers: list[str]) -> list[tuple[re.Pattern, str]]:
    """Derive only unambiguous names and simple display-label aliases from metadata.

    A pipe suffix is treated as a display slogan, and a leading 'The' may be
    omitted. Different sections after a dash are not silently merged. If two
    labels share an alias, that alias is unusable rather than guessed.
    """
    aliases = defaultdict(set)
    for publisher in publishers:
        if not isinstance(publisher, str) or not publisher_key(publisher):
            continue
        labels = {publisher, publisher.split("|", 1)[0].strip()}
        labels.update(re.sub(r"^the\s+", "", label, flags=re.IGNORECASE)
                      for label in list(labels))
        for label in labels:
            aliases[publisher_key(label)].add(publisher)
    patterns = []
    for alias, owners in aliases.items():
        if not alias or len(owners) != 1:
            continue
        # Separators may be spaces, quotes or punctuation, but never letters.
        pattern = r"(?<!\w)" + r"[\W_]+".join(re.escape(t) for t in alias.split()) + r"(?!\w)"
        patterns.append((re.compile(pattern, re.IGNORECASE), next(iter(owners))))
    return patterns


def _mentions(question: str, publishers: list[str]) -> list[dict]:
    """Locate dictionary names, preferring a full label over an overlapping alias."""
    matches = []
    for pattern, publisher in _publisher_patterns(publishers):
        for match in pattern.finditer(question):
            matches.append({"start": match.start(), "end": match.end(), "publisher": publisher})
    kept = []
    for candidate in sorted(matches, key=lambda m: (-(m["end"] - m["start"]), m["start"])):
        if not any(candidate["start"] < other["end"] and other["start"] < candidate["end"]
                   for other in kept):
            kept.append(candidate)
    return sorted(kept, key=lambda m: m["start"])


def _following(question: str, mention: dict) -> str:
    """Remove only surrounding publisher quotation/possessive punctuation."""
    tail = question[mention["end"]:]
    tail = re.sub(r"^['’]s\b", "", tail)
    return tail.lstrip(" \t\n'\"‘’“”")


def _unknown_source_mentions(question: str, mentions: list[dict]) -> list[tuple[int, int]]:
    """Notice explicit source descriptions even when their names are outside our corpus.

    The publisher dictionary must not make an absent publisher invisible. A
    named 'another report by X' or 'an X article' is an ambiguity guard, not a
    way to invent X's canonical name or source metadata. Conservative false
    abstentions fall back to the unfiltered whole-question search.
    """
    unknown = []
    for pattern in _SOURCE_DESCRIPTIONS:
        for match in pattern.finditer(question):
            start, end = match.span("name")
            if not any(start < mention["end"] and mention["start"] < end for mention in mentions):
                unknown.append((start, end))
    return sorted(set(unknown))


def _anchor_kind(question: str, mention: dict) -> str | None:
    """Require a reporting construction instead of treating every name as a source."""
    tail = _following(question, mention)
    before = question[max(0, mention["start"] - 90):mention["start"]]
    # A bare publication-order reference has no factual search content of its own.
    publication = re.match(
        r"(?:article|report|piece|page)\s+(?:(?:was|is|originally|initially|first)\s+)*"
        r"(?:published|dated)\b", tail, re.IGNORECASE,
    )
    if publication:
        # 'Article published on DATE reports a lawsuit' still has a real claim;
        # 'article published after both reports?' only asks about metadata.
        later = tail[publication.end():]
        if not any(re.search(r"\w", later[cue.end():]) for cue in _REPORTING.finditer(later)):
            return None
    if _REPORTING.match(tail):
        return "before_claim"
    if re.match(r"(?:article|report|piece|page|update|roundup)s?\b", tail, re.IGNORECASE):
        return "before_claim"
    # Possessive descriptors such as 'Publisher's rolling updates page ... reports'.
    if question[mention["end"]:mention["end"] + 2] in ("'s", "’s"):
        if re.search(r"\b(?:article|report|piece|page|roundup)\b", tail[:110], re.IGNORECASE):
            return "before_claim"
    if _ARTICLE_FROM.search(before):
        # '... workforce cuts, according to another report by Publisher, while
        # ...' attributes the preceding claim. A source name followed by an
        # article's topic ('from Publisher about ...') introduces upcoming text.
        if re.match(r",\s*(?:while|whereas|and|but)\b|[?;]", tail, re.IGNORECASE):
            return "after_claim"
        return "before_claim"
    if _ATTRIBUTION.search(before):
        return "before_claim" if re.match(r"(?:as|for|on|about|that)\b", tail, re.IGNORECASE) else "after_claim"
    return None


def _boundary(question: str, previous: dict | None, current: dict) -> int:
    """Split only when a connector's placement gives a reasonably clear source scope."""
    lower = previous["end"] if previous else 0
    segment = question[lower:current["start"]]
    if current["kind"] == "after_claim":
        if previous is None:
            # A lone closing attribution may govern several coordinated facts.
            # There is no previous source anchor that justifies dropping them.
            return 0
        # A postposed attribution belongs to preceding factual text. Comma-and
        # after a previous attribution is a clear enough boundary; bare 'and'
        # inside the fact is not.
        separators = list(re.finditer(r";|,\s*(?:and|but|while|whereas)\b", segment, re.IGNORECASE))
        return lower + separators[0].end() if separators else lower
    for connector in reversed(list(_CONNECTOR.finditer(segment))):
        remainder = segment[connector.end():].strip(" \t\n,'\"‘’“”—")
        if _STRUCTURAL.fullmatch(remainder):
            return lower + connector.end()
    if previous:
        return -1
    # An introductory '... publication order:' is not part of the first claim.
    colon = segment.rfind(":")
    return colon + 1 if colon >= 0 else 0


def _explicit_publication_date(text: str) -> str | None:
    """Recognize only a single explicit 'published on DATE' calendar-day constraint."""
    matches = list(_PUBLISHED_ON.finditer(text))
    if len(matches) != 1:
        return None
    value = matches[0].group(1)
    for format_string in ("%Y-%m-%d", "%B %d %Y"):
        try:
            return datetime.strptime(value.replace(",", ""), format_string).date().isoformat()
        except ValueError:
            pass
    return None


def plan_question(question: str, publishers: list[str]) -> dict:
    """Return auditable source-linked search blocks and conservative fallback notes.

    Block spans address the exact original question. No reference answer,
    evidence label, query ID or inferred answer entity enters this function.
    Negation is retained as text and is never converted to an exclusion filter.
    """
    if not isinstance(question, str):
        raise ValueError("The question must be a string")
    if not isinstance(publishers, list) or any(not isinstance(p, str) for p in publishers):
        raise ValueError("Publishers must be a list of strings")
    if not question.strip():
        return {"blocks": [], "notes": ["Empty question; no source-linked search blocks."]}
    mentions = _mentions(question, publishers)
    unknown_sources = _unknown_source_mentions(question, mentions)
    list_members = set()
    for first, second in zip(mentions, mentions[1:]):
        between = question[first["end"]:second["start"]]
        if re.fullmatch(r"[\s,'\"‘’“”]*(?:(?:and|or|both|&)\s*)?[\s,'\"‘’“”]*", between, re.IGNORECASE):
            list_members.update((first["start"], second["start"]))
    notes = []
    if list_members:
        notes.append("A publisher list was left unassigned; its facts are not mapped to individual publishers.")
    content_end = len(question)
    date_tail = _DATE_TAIL.search(question)
    if date_tail:
        content_end = date_tail.start()
        notes.append("Trailing publication ordering remains a question to check, not a positive date filter.")
    anchors = []
    for mention in mentions:
        if mention["start"] >= content_end or mention["start"] in list_members:
            continue
        kind = _anchor_kind(question, mention)
        if kind:
            anchors.append({**mention, "kind": kind})
    starts = []
    accepted = []
    for anchor in anchors:
        start = _boundary(question, accepted[-1] if accepted else None, anchor)
        if start >= 0:
            starts.append(start)
            accepted.append(anchor)
    blocks = []
    for position, (start, anchor) in enumerate(zip(starts, accepted)):
        end = starts[position + 1] if position + 1 < len(starts) else content_end
        # A subsequent sentence of instructions should not pollute lexical clues.
        terminator = question.find("?", anchor["end"], end)
        if terminator >= 0:
            end = terminator
        while start < end and question[start].isspace():
            start += 1
        while end > start and question[end - 1].isspace():
            end -= 1
        if position + 1 < len(starts):
            connector = re.search(r"(?:[,;—]\s*)?\b(?:while|whereas|and|but|than|before|after)\s*$",
                                  question[start:end], re.IGNORECASE)
            if connector:
                end = start + connector.start()
        while end > start and question[end - 1] in " \t\n,;—":
            end -= 1
        # An unassigned different publisher inside a proposed block means its
        # scope is unclear. Keep the whole-question fallback instead of guessing.
        if any(start <= other["start"] < end and other["publisher"] != anchor["publisher"]
               for other in mentions):
            notes.append("An ambiguous multi-publisher clause was left to the whole-question search.")
            continue
        if any(start <= unknown_start < end for unknown_start, _ in unknown_sources):
            notes.append("A named article/report source outside the publisher dictionary made its clause ambiguous; use whole-question search.")
            continue
        text = question[start:end]
        if text:
            blocks.append({"text": text, "publisher": anchor["publisher"],
                           "publisher_key": publisher_key(anchor["publisher"]),
                           "span": [start, end],
                           "publication_date": _explicit_publication_date(text)})
    if not blocks:
        notes.append("No safely source-linked block was identified; use the whole-question search.")
    return {"blocks": blocks, "notes": list(dict.fromkeys(notes))}
