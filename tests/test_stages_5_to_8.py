import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from s5_noisy import augment_dataset, noisify_user_text  # noqa: E402
from s7_qa_filter import check_conversation, filter_conversations  # noqa: E402
from s8_merge_split import grouped_split, to_sft_record  # noqa: E402


def sample_conv(cid="c1", sec="s1", track="hausa", u="Yaro mai watanni 6 yana gudawa, me ye zan yi?", a=None):
    if a is None:
        a = (
            "Tunda yaron yana da watanni 6 kuma yana gudawa, a ba shi ORS (ruwan gishiri da sukari na mayar "
            "da ruwan jiki) bayan kowace gudawa, a ci gaba da shayar da shi nonon uwa akai-akai, sannan a "
            "ba shi ƙwayar zinc guda ɗaya a rana har tsawon kwana 14 kamar yadda tsarin PHC ya tanada."
        )
    return {
        "conv_id": cid,
        "section_id": sec,
        "book": "IMCI",
        "bucket": "mnch_imci",
        "language_track": track,
        "interaction_type": "single_turn",
        "clinical_task": "bedside_hausa_counseling",
        "followup_pattern": "none",
        "red_flag_case": False,
        "turns": [{"role": "user", "content": u}, {"role": "assistant", "content": a}],
    }


def test_noisy_preserves_assistant_and_numbers():
    rows = [sample_conv(cid=f"c{i}") for i in range(20)]
    aug, n = augment_dataset(rows, share=1.0, seed=1)
    assert n > 0
    for orig, new in zip(rows, aug):
        assert orig["turns"][1]["content"] == new["turns"][1]["content"]
        assert "6" in new["turns"][0]["content"]


def test_qa_gates():
    good = sample_conv()
    assert check_conversation(good, ["farfaɗiya"]) is None

    calque = sample_conv(a=good["turns"][1]["content"] + " wannan farfaɗiya ce.")
    assert check_conversation(calque, ["farfaɗiya"]).startswith("banned_calque")

    bloat = sample_conv(a="Ni ba likita ba ne. " + good["turns"][1]["content"])
    assert check_conversation(bloat, []) == "disclaimer_bloat"

    short = sample_conv(a="A tura shi asibiti.")
    assert check_conversation(short, []) == "assistant_too_short"

    wrong_lang = sample_conv(
        track="hausa",
        a="Give the child oral rehydration solution after every loose stool and continue breastfeeding frequently for fourteen days at home while monitoring closely for any danger signs.",
    )
    assert check_conversation(wrong_lang, []) == "lang_mismatch_expected_hausa"


def test_qa_dedup():
    r1 = sample_conv(cid="c1")
    r2 = sample_conv(cid="c2")
    kept, dropped, reasons, _ = filter_conversations([r1, r2], dedup_thresh=0.88, leak_n=13)
    assert len(kept) == 1 and reasons["near_duplicate"] == 1


def test_grouped_split_zero_section_leakage():
    recs = [to_sft_record(sample_conv(cid=f"c{i}", sec=f"sec_{i // 3}"), "SYS", "clinical") for i in range(60)]
    train, val = grouped_split(recs, val_share=0.1, seed=42)
    assert len(train) > 0 and len(val) > 0
    train_secs = {r["meta"]["section_id"] for r in train}
    val_secs = {r["meta"]["section_id"] for r in val}
    assert not (train_secs & val_secs)
