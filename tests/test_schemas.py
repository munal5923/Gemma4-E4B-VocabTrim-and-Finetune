import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from common import build_teacher_prompt, few_shots, glossary  # noqa: E402
from schemas import ChunkExtractionResult, ClinicalConversation, gemini_response_schema, parse_extraction  # noqa: E402


def conv(n_turns=2, itype="single_turn", fp="none"):
    turns = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"t{i}"} for i in range(n_turns)]
    return {"language_track": "hausa", "interaction_type": itype, "clinical_task": "triage_and_referral",
            "followup_pattern": fp, "red_flag_case": False, "inline_glossed_terms": [], "turns": turns}


def test_single_turn_ok():
    ClinicalConversation.model_validate(conv())


@pytest.mark.parametrize("n", [4, 6])
def test_multi_turn_ok(n):
    ClinicalConversation.model_validate(conv(n, "multi_turn", "expand_step"))


@pytest.mark.parametrize("n,itype,fp", [(3, "single_turn", "none"), (2, "multi_turn", "expand_step"),
                                        (4, "multi_turn", "none"), (2, "single_turn", "expand_step"),
                                        (5, "multi_turn", "expand_step")])
def test_bad_structures(n, itype, fp):
    with pytest.raises(Exception):
        ClinicalConversation.model_validate(conv(n, itype, fp))


def test_alternation_enforced():
    c = conv(4, "multi_turn", "expand_step")
    c["turns"][1]["role"] = "user"
    with pytest.raises(Exception):
        ClinicalConversation.model_validate(c)


def test_max_five_items():
    with pytest.raises(Exception):
        ChunkExtractionResult.model_validate({"chunk_usable": True, "items": [conv()] * 6})


def test_skip_requires_reason_and_no_items():
    ChunkExtractionResult.model_validate({"chunk_usable": False, "skip_reason": "refs", "items": []})
    with pytest.raises(Exception):
        ChunkExtractionResult.model_validate({"chunk_usable": False, "items": []})
    with pytest.raises(Exception):
        ChunkExtractionResult.model_validate({"chunk_usable": False, "skip_reason": "x", "items": [conv()]})


def test_lenient_parse_drops_bad_items():
    raw = json.dumps({"chunk_usable": True, "items": [conv(), conv(3)]})
    res, errs = parse_extraction(raw)
    assert res and len(res.items) == 1 and errs


def test_lenient_parse_truncates_to_five():
    res, errs = parse_extraction({"chunk_usable": True, "items": [conv()] * 7})
    assert len(res.items) == 5


def test_few_shots_valid():
    for ex in few_shots():
        if "turns" in ex:
            ClinicalConversation.model_validate(ex)
        else:
            ChunkExtractionResult.model_validate(ex)


def test_schema_has_no_bounds():
    s = json.dumps(gemini_response_schema())
    for bad in ("maxItems", "minItems", "minLength", "maxLength"):
        assert bad not in s


def test_glossary_rules():
    g = glossary()
    assert g["approved_everyday_terms"]["convulsions / seizures"] == "jijjiga"
    assert "farfaɗiya" in g["banned_calques"]


def test_prompt_builds():
    p = build_teacher_prompt({"book": "B", "section_title": "S", "page_range": "1", "text": "EXCERPT"}, "hint")
    assert "EXCERPT" in p and "hint" in p and "{" not in p.split("EXAMPLES OF THE STYLE")[0][-50:]

