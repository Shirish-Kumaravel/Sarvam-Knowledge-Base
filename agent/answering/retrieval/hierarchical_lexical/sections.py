"""Build deterministic, source-preserving parent sections without model calls.

Blank-line paragraphs are the primary layout units. Explicit Markdown headings
and horizontal rules can start sections; ordinary short lines are not declared
headings. Neighboring units are packed toward a word target, with a hard ceiling.
A short standalone unit is kept with its following unit when a packing boundary
would otherwise orphan it and both fit. This is a generic layout heuristic, not
entity recognition or a claim that a particular line is a title.

Returned offsets address the unchanged Python string: zero-based Unicode code
points, start inclusive and end exclusive. Blank sources have no sections.
"""

from dataclasses import dataclass, replace
import re


SHORT_STANDALONE_WORDS = 12


@dataclass(frozen=True)
class _Unit:
    """Keep a layout span and the small amount of information needed for packing."""

    start: int
    end: int
    words: int
    marker: bool
    short_standalone: bool


def _paragraph_ranges(body: str) -> list[tuple[int, int]]:
    """Locate blank-line paragraphs while retaining all leading/trailing whitespace."""
    ranges, start = [], 0
    for separator in re.finditer(r"\n[ \t\r]*\n(?:[ \t\r]*\n)*", body):
        end = separator.end()
        if body[start:end].strip():
            ranges.append((start, end))
            start = end
    if body[start:].strip():
        ranges.append((start, len(body)))
    elif ranges:
        ranges[-1] = (ranges[-1][0], len(body))
    return ranges


def _is_marker(line: str) -> bool:
    """Recognize explicit Markdown heading/rule syntax, without guessing plain headings."""
    text = line.rstrip("\r\n")
    if re.fullmatch(r" {0,3}#{1,6}[ \t]+\S.*", text):
        return True
    return bool(re.fullmatch(r" {0,3}(?:(?:\*[ \t]*){3,}|(?:-[ \t]*){3,}|(?:_[ \t]*){3,})", text))


def _layout_units(body: str) -> list[_Unit]:
    """Separate explicit markers even without blank lines, leaving plain lines together."""
    spans = []
    for start, end in _paragraph_ranges(body):
        cursor = start
        for line in re.finditer(r"[^\n]*(?:\n|$)", body[start:end]):
            if not line.group() or not _is_marker(line.group()):
                continue
            first, last = start + line.start(), start + line.end()
            if first > cursor:
                spans.append((cursor, first, False))
            spans.append((first, last, True))
            cursor = last
        if cursor < end:
            spans.append((cursor, end, False))

    units = []
    for start, end, marker in spans:
        stripped = body[start:end].strip()
        if not stripped:
            # Separator whitespace belongs to an adjacent unit, so no source
            # characters disappear just because they carry no search words.
            if units:
                units[-1] = replace(units[-1], end=end)
            continue
        if not units:
            start = 0
        count = len(stripped.split())
        standalone = (count <= SHORT_STANDALONE_WORDS
                      and "\n" not in stripped and "\r" not in stripped)
        units.append(_Unit(start, end, count, marker, standalone))
    return units


def _split_oversized(body: str, unit: _Unit, target: int, maximum: int) -> list[_Unit]:
    """Split long paragraphs near the target using sentence ends, then word boundaries."""
    if unit.words <= maximum:
        return [unit]
    words = list(re.finditer(r"\S+", body[unit.start:unit.end]))
    result, first, cursor = [], 0, unit.start
    while first < len(words):
        remaining = len(words) - first
        if remaining <= maximum:
            last = len(words)
        else:
            ceiling = first + maximum
            ends = [index + 1 for index in range(first, ceiling)
                    if re.search(r"[.!?。！？][\"'”’)\]]*$", words[index].group())]
            # Explicitly marked sentence ends are preferable to cutting one;
            # the target is a packing preference, not a reason to exceed the cap.
            last = (min(ends, key=lambda index: (abs(index - first - target), index))
                    if ends else first + target)
        stop = unit.end if last == len(words) else unit.start + words[last].start()
        result.append(_Unit(cursor, stop, last - first,
                            unit.marker and not result, False))
        cursor, first = stop, last
    return result


def _can_carry(last: _Unit, following: _Unit, maximum: int) -> bool:
    """Keep a possible standalone label with its next unit only inside the word cap."""
    return (not following.marker and (last.marker or last.short_standalone)
            and last.words + following.words <= maximum)


def section_ranges(body: str, *, target_words: int = 512,
                   max_words: int = 768) -> list[tuple[int, int]]:
    """Partition a nonblank source into contiguous original-text sections within the cap.

    Paragraphs remain intact when they fit. A section normally closes after its
    accumulated words reach the target, or before an explicit structural marker.
    A possible short label at a packing boundary can move to the following
    section; this avoids assuming that every short standalone line is a heading.
    """
    if not isinstance(body, str):
        raise TypeError("The source body must be a string")
    if (type(target_words) is not int or type(max_words) is not int
            or not 0 < target_words <= max_words):
        raise ValueError("Section word limits must be positive integers with target <= maximum")
    if not body.strip():
        return []
    units = [part for unit in _layout_units(body)
             for part in _split_oversized(body, unit, target_words, max_words)]
    sections, current, words = [], [], 0
    for index, unit in enumerate(units):
        if unit.marker and current:
            sections.append((current[0].start, current[-1].end))
            current, words = [], 0
        if current and words + unit.words > max_words:
            carry = current[-1] if len(current) > 1 and _can_carry(current[-1], unit, max_words) else None
            if carry is not None:
                current.pop()
            sections.append((current[0].start, current[-1].end))
            current = [carry] if carry is not None else []
            words = carry.words if carry is not None else 0
        current.append(unit)
        words += unit.words
        if words >= target_words:
            following = units[index + 1] if index + 1 < len(units) else None
            if following is not None and _can_carry(current[-1], following, max_words):
                if len(current) > 1:
                    carry = current.pop()
                    sections.append((current[0].start, current[-1].end))
                    current, words = [carry], carry.words
            else:
                sections.append((current[0].start, current[-1].end))
                current, words = [], 0
    if current:
        sections.append((current[0].start, current[-1].end))
    return sections
