"""Tests for prompts/system.py.

The prompt is assembled from parts on four paths (grounded or not,
with tools or not). These tests pin the assembly, not the wording:
they check that each path carries the blocks it must and that the
retrieved context is always sealed inside its XML tag, which is the
instruction/data boundary a KB document must never cross.
"""

from prompts.system import (
    COACH_IDENTITY,
    GROUNDED_INSTRUCTIONS,
    TOOL_INSTRUCTIONS,
    UNGROUNDED_INSTRUCTIONS,
    build_system_prompt,
)

CONTEXT = "[bogleheads_aa] Asset allocation is the main decision."


def test_identity_is_on_every_path():
    for context in (None, CONTEXT):
        for with_tools in (False, True):
            prompt = build_system_prompt(context, with_tools)
            assert COACH_IDENTITY in prompt


def test_grounded_path_wraps_context_in_the_xml_tag():
    prompt = build_system_prompt(CONTEXT)
    assert GROUNDED_INSTRUCTIONS in prompt
    assert f"<retrieved_context>\n{CONTEXT}\n</retrieved_context>" in (
        prompt
    )


def test_ungrounded_path_has_no_context_block():
    prompt = build_system_prompt(None)
    assert UNGROUNDED_INSTRUCTIONS in prompt
    assert "<retrieved_context>" not in prompt


def test_tools_are_off_by_default():
    assert TOOL_INSTRUCTIONS not in build_system_prompt(CONTEXT)
    assert TOOL_INSTRUCTIONS not in build_system_prompt(None)


def test_tool_instructions_added_on_both_paths():
    assert TOOL_INSTRUCTIONS in build_system_prompt(
        CONTEXT, with_tools=True
    )
    assert TOOL_INSTRUCTIONS in build_system_prompt(
        None, with_tools=True
    )


def test_tool_rules_state_the_tier_trust_boundary():
    # The model must not think it can pick the tier (D34).
    assert "cannot choose or override it" in TOOL_INSTRUCTIONS


def test_grounding_rule_admits_tool_results():
    # Tool output is a second source of truth alongside the KB;
    # without this the model would refuse to state its own
    # tool-computed numbers on the grounded path.
    assert "or in a result a tool returned" in GROUNDED_INSTRUCTIONS


def test_context_stays_last_so_the_tag_is_not_split():
    prompt = build_system_prompt(CONTEXT, with_tools=True)
    assert prompt.rstrip().endswith("</retrieved_context>")


def test_grounded_answer_shape_is_pinned():
    """The same question must not swing bullets <-> paragraph.

    Measured (D47): "Are US-domiciled ETFs a problem if I live in
    Singapore?" returned byte-identical sources on two runs and
    came back as a four-bullet list once and a paragraph the next
    time. The answering model runs at the provider's default
    sampling and cannot take temperature, and seed turned out not
    to pin it either, so the prompt is the only control there is.
    """
    text = GROUNDED_INSTRUCTIONS.lower()
    assert "bullet" in text
    assert "one direct sentence" in text


def test_bullets_are_conditional_not_universal():
    """Bullets are for SEVERAL reasons, not for every answer.

    The first version of rule 4 said "shape every grounded answer
    the same way", which collided with TOOL_INSTRUCTIONS rule 4
    ("say in a sentence or two what it means, let the display
    carry the detail") on any turn that is both grounded and
    tool-answered -- and both rules are live on that turn. It also
    forced a bullet list onto a one-idea definition. The rule was
    overfitted to the multi-reason answer that was measured.
    """
    text = GROUNDED_INSTRUCTIONS.lower()
    assert "if the answer rests on several separate reasons" in text
    assert "a sentence or two is the right answer" in text


def test_grounded_and_tool_rules_do_not_contradict(  # noqa: D103
):
    """Both rule 4s appear together; neither may say "always"."""
    prompt = build_system_prompt(CONTEXT, with_tools=True)
    assert GROUNDED_INSTRUCTIONS in prompt
    assert TOOL_INSTRUCTIONS in prompt
    assert "shape every grounded answer" not in prompt.lower()


def test_grounded_rule_protects_the_context_figures():
    """Brevity must not be read as permission to drop numbers.

    The paragraph run also lost two percentages the retrieved
    context had supplied. Retrieval had done its job; the answer
    threw the result away.
    """
    text = GROUNDED_INSTRUCTIONS.lower()
    assert "every figure" in text
    assert "never round them away" in text
    # The old rule 4 said "brief, direct" with no floor under it.
    assert "brief means no padding, not fewer facts" in text
