"""Select original evidence from a standalone, model-free lexical hierarchy.

The caller supplies completed global article, section and leaf word rankings.
This module combines those rankings without parsing the question or executing
search, an encoder or a generation model. Equal rank-fusion weights are initial
heuristics for these lexical levels, not established optimal settings. Evidence
selection budgets the shared answering messages and returns original text only.
"""

from collections import Counter
from collections.abc import Callable
import math

from ...context import build_context
from ...prompts import build_messages
from ..passages import make_passage


def _positive_limit(value: int, name: str) -> None:
    """Reject empty or fractional selection limits, including boolean values."""
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _unique(identifiers: list[str]) -> list[str]:
    """Keep each node's first occurrence without changing its relative order."""
    return list(dict.fromkeys(identifiers))


def fused_ranking(first_ids: list[str], second_ids: list[str], *,
                  first_weight: float = 2.0, second_weight: float = 1.0,
                  rrf_k: int = 10) -> list[str]:
    """Fuse global ranks with one vote per node per branch and stable ties.

    A duplicate cannot vote twice. Its first original list position supplies
    its rank; later duplicates do not renumber other entries in that branch.
    Ties follow the best component rank, then the node's string identifier.
    """
    if type(rrf_k) is not int or rrf_k < 0:
        raise ValueError("rrf_k must be a nonnegative integer")
    for weight in (first_weight, second_weight):
        if (not isinstance(weight, (int, float)) or isinstance(weight, bool)
                or not math.isfinite(weight) or weight < 0):
            raise ValueError("Fusion weights must be finite nonnegative numbers")
    if first_weight + second_weight == 0:
        raise ValueError("At least one fusion weight must be positive")

    scores, best_ranks = {}, {}
    for identifiers, weight in ((first_ids, first_weight),
                                (second_ids, second_weight)):
        if weight == 0:
            continue
        seen = set()
        for rank, identifier in enumerate(identifiers, 1):
            if identifier in seen:
                continue
            seen.add(identifier)
            scores[identifier] = scores.get(identifier, 0.0) + weight / (rrf_k + rank)
            best_ranks[identifier] = min(best_ranks.get(identifier, rank), rank)
    return sorted(scores, key=lambda identifier:
                  (-scores[identifier], best_ranks[identifier], identifier))


def rank_sections(section_ranking: list[str], leaf_ranking: list[str],
                  leaf_parents: dict[str, str], *, rrf_k: int = 10) -> list[str]:
    """Fuse direct section order with the order of parents' first leaf hits.

    First collapse the complete global leaf ranking into distinct section IDs,
    then assign compressed section ranks. Many matching leaves in one section
    do not give it repeated votes. Equal 1:1 weights are an initial cross-level
    heuristic; they do not claim that either representation is universally best.
    """
    try:
        leaf_sections = _unique([leaf_parents[identifier] for identifier in leaf_ranking])
    except KeyError as error:
        raise ValueError(f"Ranked leaf has no parent: {error.args[0]}") from error
    return fused_ranking(_unique(section_ranking), leaf_sections,
                         first_weight=1.0, second_weight=1.0, rrf_k=rrf_k)


def rank_articles(directory_ranking: list[str], section_ranking: list[str],
                  section_parents: dict[str, str], *, articles_per_route: int = 8,
                  max_articles: int = 6, rrf_k: int = 10) -> list[str]:
    """Nominate parents through either route, then fuse their full article ranks.

    Section order becomes article order at each parent's first appearance;
    many sections from one long article do not give it multiple article votes.
    The two route cutoffs control nomination only. A nominated parent still
    receives its full-rank contribution from the other route beyond that cutoff.
    """
    _positive_limit(articles_per_route, "articles_per_route")
    _positive_limit(max_articles, "max_articles")
    directories = _unique(directory_ranking)
    try:
        section_articles = _unique([section_parents[identifier]
                                    for identifier in section_ranking])
    except KeyError as error:
        raise ValueError(f"Ranked section has no parent: {error.args[0]}") from error

    nominated = set(directories[:articles_per_route])
    nominated.update(section_articles[:articles_per_route])
    ranked = fused_ranking(directories, section_articles,
                           first_weight=1.0, second_weight=1.0, rrf_k=rrf_k)
    return [identifier for identifier in ranked if identifier in nominated][:max_articles]


def _input_tokens(question: str, passages: list[dict],
                  count_tokens: Callable[[list[dict]], int]) -> int:
    """Count the actual shared prompt, question, wrappers, metadata and evidence."""
    messages = build_messages(build_context(question, passages))
    tokens = count_tokens(messages)
    if type(tokens) is not int or tokens < 0:
        raise ValueError("count_tokens must return a nonnegative integer")
    return tokens


def select_evidence(question: str, article_ranking: list[str],
                    section_ranking: list[str], sections: dict, articles: dict,
                    count_tokens: Callable[[list[dict]], int], *,
                    max_sections_per_article: int = 5,
                    max_input_tokens: int = 11000) -> list[dict]:
    """Select whole original sections in two passes without changing their ranks.

    Pass one tries each selected article's best globally ranked section in
    article order. Pass two tries remaining sections in their global order.
    Only accepted sections consume the per-article allowance. Overlapping
    source ranges and whole sections that cannot fit are skipped; later smaller
    sections can still be accepted. No source text is shortened or synthesized.
    """
    _positive_limit(max_sections_per_article, "max_sections_per_article")
    _positive_limit(max_input_tokens, "max_input_tokens")
    if _input_tokens(question, [], count_tokens) > max_input_tokens:
        raise ValueError("The answering prompt and question exceed max_input_tokens")

    selected_articles = _unique(article_ranking)
    for docid in selected_articles:
        if docid not in articles:
            raise ValueError(f"Ranked article is missing: {docid}")
    allowed = set(selected_articles)
    ranked_sections = _unique(section_ranking)
    best_sections = {}
    for identifier in ranked_sections:
        if identifier not in sections:
            raise ValueError(f"Ranked section is missing: {identifier}")
        docid = sections[identifier]["docid"]
        if docid in allowed:
            best_sections.setdefault(docid, identifier)

    passages, attempted, ranges = [], set(), {}
    counts = Counter()

    def consider(identifier: str) -> None:
        """Append one eligible original range only when its full request fits."""
        if identifier in attempted:
            return
        attempted.add(identifier)
        section = sections[identifier]
        docid = section["docid"]
        if docid not in allowed or counts[docid] >= max_sections_per_article:
            return
        article = articles[docid]
        start, end = section["start_char"], section["end_char"]
        passage = make_passage(article["body"], article["metadata"], start, end)
        # Touching boundaries are allowed; repeating any source characters is not.
        if any(start < previous_end and previous_start < end
               for previous_start, previous_end in ranges.get(docid, [])):
            return
        if _input_tokens(question, passages + [passage], count_tokens) > max_input_tokens:
            return
        passages.append(passage)
        ranges.setdefault(docid, []).append((start, end))
        counts[docid] += 1

    for docid in selected_articles:
        if docid in best_sections:
            consider(best_sections[docid])
    for identifier in ranked_sections:
        consider(identifier)
    return passages
