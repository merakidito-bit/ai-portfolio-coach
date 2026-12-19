"""Unit tests for rag/query_structuring.py and the region filter.

Two things are pinned here, and only the first is about the LLM.

1. The whitelist decides, the model only proposes (D27). Every
   test that feeds a bad model response -- a hallucinated region,
   an injected instruction, a crash -- expects None, because None
   is what makes the caller fall back to today's behavior.

2. Widening never narrows (D43). search_regions() always keeps
   the profile's own region in the tuple, so the worst case of a
   wrong extraction is a filter that is too generous, which
   similarity ranking absorbs.

The LLM is monkeypatched, never called. Extraction is one string
in and one token out, so a scripted stand-in covers it exactly.
"""

import pytest

from rag import query_structuring
from rag.query_structuring import extract_regions, search_regions
from rag.retriever import (
    GLOBAL_REGION,
    PROFILE_REGIONS,
    build_region_filter,
)


def fake_llm(monkeypatch, response):
    """Patch chat_completion to return one canned string."""
    calls = []

    def _fake(messages, model=None, max_tokens=None, **kwargs):
        calls.append({"messages": messages, "model": model})
        return response

    monkeypatch.setattr(
        query_structuring, "chat_completion", _fake
    )
    return calls


def raising_llm(monkeypatch, error):
    """Patch chat_completion to raise instead of returning."""

    def _fake(messages, model=None, max_tokens=None, **kwargs):
        raise error

    monkeypatch.setattr(
        query_structuring, "chat_completion", _fake
    )


@pytest.mark.parametrize("region", PROFILE_REGIONS)
def test_extract_regions_accepts_whitelisted(monkeypatch, region):
    """A response inside the whitelist is passed through."""
    fake_llm(monkeypatch, region)
    assert extract_regions("How are these taxed?") == (region,)


def test_extract_regions_returns_every_region(monkeypatch):
    """The D46 property: a two-region question yields both.

    Returning one region is a narrowing rule inside a widening
    design. inspect_translation caught it dropping Asia from
    "Can an Asia-based investor buy UCITS ETFs?" -- the question
    this whole layer was built for.
    """
    fake_llm(monkeypatch, "Asia\nEU")
    assert extract_regions("Asia investor, UCITS?") == (
        "Asia",
        "EU",
    )


def test_extract_regions_dedupes(monkeypatch):
    """A region named twice is one entry, not two."""
    fake_llm(monkeypatch, "EU\nEU")
    assert extract_regions("UCITS in the EU?") == ("EU",)


def test_extract_regions_none_token(monkeypatch):
    """The NONE token means no region, not a region named NONE."""
    fake_llm(monkeypatch, query_structuring.NO_REGION)
    assert extract_regions("What is rebalancing?") == ()


@pytest.mark.parametrize(
    "response",
    [
        "Japan",  # real place, not a KB region
        "eu",  # right value, wrong case
        "BANANA",  # injection succeeded on the model
        "",  # empty response
        "EU is the answer",  # prose instead of a token
    ],
)
def test_extract_regions_rejects_off_whitelist(
    monkeypatch, response
):
    """Anything outside the whitelist disappears."""
    fake_llm(monkeypatch, response)
    assert extract_regions("Where do I pay tax?") == ()


@pytest.mark.parametrize(
    "response", [" EU ", "EU.", "\nAsia\n", "- EU", "* Asia"]
)
def test_extract_regions_tolerates_padding(monkeypatch, response):
    """Whitespace, periods and bullets do not break matching."""
    fake_llm(monkeypatch, response)
    assert extract_regions("Tax?")[0] in PROFILE_REGIONS


def test_extract_regions_keeps_good_lines(monkeypatch):
    """One junk line does not discard a valid one."""
    fake_llm(monkeypatch, "BANANA\nAsia")
    assert extract_regions("Tax in Japan?") == ("Asia",)


def test_extract_regions_survives_llm_failure(monkeypatch):
    """An LLM error returns () instead of taking the turn down."""
    raising_llm(monkeypatch, RuntimeError("provider down"))
    assert extract_regions("How are UCITS taxed?") == ()


def test_extract_regions_uses_fast_model(monkeypatch):
    """The extraction call goes to FAST_MODEL, not the main one."""
    calls = fake_llm(monkeypatch, "EU")
    extract_regions("How are UCITS taxed?")
    assert calls[0]["model"] == query_structuring.FAST_MODEL


def test_extract_region_pins_sampling(monkeypatch):
    """Classification is pinned, not sampled (D45).

    FAST_MODEL declares temperature in OpenRouter's
    supported_parameters and both models declare seed, so both
    are sent. Neither is the correctness control -- the
    whitelist above is -- they only make the same question give
    the same answer twice.
    """
    seen = {}

    def _fake(messages, model=None, max_tokens=None,
              temperature=None, seed=None):
        seen.update(temperature=temperature, seed=seed)
        return "EU"

    monkeypatch.setattr(
        query_structuring, "chat_completion", _fake
    )
    extract_regions("How are UCITS ETFs taxed?")
    assert seen["temperature"] == (
        query_structuring.EXTRACT_TEMPERATURE
    )
    assert seen["seed"] == query_structuring.EXTRACT_SEED


def test_search_regions_keeps_profile_when_no_region(monkeypatch):
    """No region in the question means today's behavior exactly."""
    fake_llm(monkeypatch, query_structuring.NO_REGION)
    assert search_regions("What is a bond?", "EU") == ("EU",)


def test_search_regions_widens_on_other_region(monkeypatch):
    """The asked region is ADDED to the profile's, not swapped in.

    This is the D43 case: an Asia-based investor asking about
    UCITS needs region-01 (EU) without losing region-07 (Asia).
    """
    fake_llm(monkeypatch, "EU")
    assert search_regions(
        "Can I buy UCITS ETFs?", "Asia"
    ) == ("Asia", "EU")


def test_search_regions_unions_three(monkeypatch):
    """The D46 case measured by inspect_translation.

    An EU profile asking about US-domiciled funds while living
    in Singapore needs all three: the old single-value extractor
    returned 'US' and silently dropped Asia, so region-08 stayed
    invisible.
    """
    fake_llm(monkeypatch, "US\nAsia")
    assert search_regions(
        "US-domiciled ETFs if I live in Singapore?", "EU"
    ) == ("EU", "US", "Asia")


def test_search_regions_puts_profile_first(monkeypatch):
    """The profile region is never displaced by the question."""
    fake_llm(monkeypatch, "US")
    assert search_regions("US rules?", "Asia")[0] == "Asia"


def test_search_regions_does_not_duplicate(monkeypatch):
    """An asked region equal to the profile's stays a single entry."""
    fake_llm(monkeypatch, "EU")
    assert search_regions("How are UCITS taxed?", "EU") == ("EU",)


def test_search_regions_other_profile_skips_llm(monkeypatch):
    """profile_region=None returns None without paying for a call."""
    calls = fake_llm(monkeypatch, "EU")
    assert search_regions("How are UCITS taxed?", None) is None
    assert calls == []


def test_search_regions_falls_back_on_llm_failure(monkeypatch):
    """A failed extraction degrades to the profile region."""
    raising_llm(monkeypatch, RuntimeError("timeout"))
    assert search_regions("Tax in Japan?", "EU") == ("EU",)


def test_build_region_filter_none_means_no_filter():
    """None is the one intentional no-filter value."""
    assert build_region_filter(None) is None


def test_build_region_filter_always_adds_global():
    """39 of 44 sources are global; they are never filtered out."""
    wanted = build_region_filter(("EU",))["region"]["$in"]
    assert GLOBAL_REGION in wanted
    assert "EU" in wanted


def test_build_region_filter_unions_regions():
    """A widened set reaches both regions plus global."""
    wanted = build_region_filter(("Asia", "EU"))["region"]["$in"]
    assert set(wanted) == {"Asia", "EU", GLOBAL_REGION}


def test_build_region_filter_dedupes():
    """A repeated region cannot produce a malformed $in list."""
    wanted = build_region_filter(("EU", "EU"))["region"]["$in"]
    assert wanted == ["EU", GLOBAL_REGION]


def test_build_region_filter_rejects_empty():
    """An empty tuple is a caller bug, not 'search global only'."""
    with pytest.raises(ValueError, match="empty"):
        build_region_filter(())


def test_build_region_filter_rejects_unknown():
    """A typo raises instead of silently shrinking to global."""
    with pytest.raises(ValueError, match="Unknown region"):
        build_region_filter(("EU", "Japan"))


def test_build_region_filter_rejects_global_as_input():
    """'global' is added by the retriever, never passed in."""
    with pytest.raises(ValueError, match="Unknown region"):
        build_region_filter((GLOBAL_REGION,))
