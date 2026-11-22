"""Test cac ham thuan cua vi_restore_pipeline (khong goi mo hinh)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vi_restore_pipeline as rp  # noqa: E402
import vi_text_quality as tq  # noqa: E402


def test_canon_treats_old_and_new_tone_placement_as_equal():
    assert rp.canon("tuỳ chọn, hoà giải") == rp.canon("tùy chọn, hòa giải")


def test_canon_keeps_real_differences():
    assert rp.canon("quá hạn") != rp.canon("qua hạn")


def test_apply_abbrev_fixes_stripped_uppercase_only():
    mapping = {"NDBH": "NĐBH", "QD": "QĐ"}
    assert rp.apply_abbrev("Theo QD cua NDBH, ndbh va Ndbh", mapping) == "Theo QĐ cua NĐBH, ndbh va Ndbh"


def test_apply_abbrev_leaves_already_accented_token():
    assert rp.apply_abbrev("NĐBH", {"NDBH": "NĐBH"}) == "NĐBH"


def test_is_valid_accepts_pure_diacritic_restoration():
    plain = "Bao hiem cho nguoi duoc bao hiem"
    assert rp.is_valid(plain, "Bảo hiểm cho người được bảo hiểm")


def test_is_valid_rejects_echo_without_diacritics():
    plain = "Bao hiem cho nguoi duoc bao hiem"
    assert not rp.is_valid(plain, plain)


def test_is_valid_rejects_changed_words():
    plain = "Gioi han toi da"
    assert not rp.is_valid(plain, "Giới hạn tối thiểu")


def test_is_valid_cannot_detect_wrong_accent_choice():
    # gioi han "tơi da": van la bo dau -> dung dau vao, nen kiem tra khong bat duoc chon sai dau (gioi han cua kiem tra)
    assert rp.is_valid("Gioi han toi da", "Giới hạn tới đa")


def test_is_valid_rejects_added_or_dropped_words():
    plain = "Bao hiem y te"
    assert not rp.is_valid(plain, "Bảo hiểm y tế quốc gia")
    assert not rp.is_valid(plain, "Bảo hiểm y")


def test_is_valid_rejects_empty():
    assert not rp.is_valid("Bao hiem", "")


def test_majority_picks_most_common_and_prefers_first_on_tie():
    assert rp.majority(["a b", "x y", "x y"]) == "x y"
    assert rp.majority(["first", "second"]) == "first"
    assert rp.majority([]) is None


def test_build_abbrev_dict_unambiguous_only_and_excludes_eval_lines():
    docs = [["Theo NĐBH và NĐBH", "Quyết định QĐ số 1, QD số 2", "Dong danh gia NĐBH nay"]]
    mapping = rp.build_abbrev_dict(docs, exclude={"Dong danh gia NĐBH nay"})
    assert mapping["NDBH"] == "NĐBH"
    assert "QD" not in mapping  # chi 1 lan co dau, duoi nguong MIN_ABBREV_COUNT


def test_build_abbrev_dict_skips_when_plain_form_more_common():
    docs = [["DO KHAC", "DO KHAC", "DO KHAC", "ĐO ĐẠC ĐO"]]
    assert "DO" not in rp.build_abbrev_dict(docs, exclude=set())


def test_clean_single_takes_first_line_and_strips_quotes():
    assert rp.clean_single('```\n"Bảo hiểm"\n```') == "Bảo hiểm"
    assert rp.clean_single("") == ""


def test_score_counts_exact_and_word_accuracy():
    s = rp.score(["Bảo hiểm y tế", "Quá hạn"], ["Bảo hiểm y tế", "Qua hạn"])
    assert s["exact"] == 0.5
    assert 0.5 < s["word_acc"] < 1.0
    assert s["hits"] == [True, False]


def test_sentence_pool_matches_pick_filter():
    lines = ["Quyền lợi bảo hiểm của người được bảo hiểm được chi trả theo quy định của hợp đồng này", "ngắn", "a | b"]
    assert tq.sentence_pool(lines) == [lines[0]]


def test_context_window_expands_both_sides_within_budget_and_keeps_target():
    lines = ["a" * 100, "b" * 100, "TARGET" * 10, "c" * 100, "d" * 100]
    window, pos = rp.context_window(lines, 2, budget=300)
    assert window[pos] == lines[2]
    assert sum(len(x) for x in window) <= 300
    assert len(window) >= 3 and lines[1] in window and lines[3] in window


def test_context_window_skips_empty_and_overlong_context_lines_but_keeps_overlong_target():
    lines = ["", "x" * 500, "y" * 600, "ok line", ""]
    window, pos = rp.context_window(lines, 2, budget=2000)
    assert window == ["y" * 600, "ok line"] and pos == 0


def test_parse_numbered_reads_tagged_lines_and_ignores_noise():
    text = "Đây là kết quả:\n[1] Bảo hiểm\n[2]  Quyền lợi  \nrác\n[10] Cuối"
    assert rp.parse_numbered(text) == {1: "Bảo hiểm", 2: "Quyền lợi", 10: "Cuối"}


def test_locate_returns_first_occurrence():
    files = [["x", "câu A"], ["câu A", "câu B"]]
    assert rp.locate(files, ["câu B", "câu A"]) == [(1, 1), (0, 1)]


def test_violation_note_names_the_changed_word():
    note = rp.violation_note("Bao hiem cho vien", "Bảo hiểm cho nhân")
    assert '"vien"' in note and '"nhan"' in note
