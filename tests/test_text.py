from persian_fusion.text import ZWNJ, cer, edit_distance, for_scoring, normalize


def test_arabic_letters_map_to_persian():
    assert normalize("كتاب علي") == "کتاب علی"


def test_digits_and_tatweel():
    assert normalize("سـلام ٣") == "سلام ۳"


def test_presentation_forms_fold():
    # U+FEF3 U+FEE4 ... are Arabic presentation forms some OCR engines emit
    assert normalize("ﺳﻼﻡ") == normalize("سلام")


def test_zwnj_cleanup_keeps_half_space():
    assert normalize(f"می{ZWNJ}{ZWNJ}کند") == f"می{ZWNJ}کند"
    assert normalize(f"می {ZWNJ} کند") == "می کند"


def test_diacritics_kept_by_default_stripped_for_scoring():
    s = "دَانا"
    assert normalize(s) == s
    assert for_scoring(s) == "دانا"


def test_scoring_ignores_spacing_and_zwnj():
    assert for_scoring(f"می{ZWNJ}کند  ما") == for_scoring("میکند ما")


def test_edit_distance_and_cer():
    assert edit_distance("abc", "abd") == 1
    assert edit_distance("", "abc") == 3
    assert cer("ایران", "ایران") == 0.0
    assert cer("ایران", "ایرن") == 0.2  # one deletion out of five letters
    assert cer("", "") == 0.0


def test_cer_any_order_ignores_misra_order_only():
    from persian_fusion.text import cer_any_order

    ref = "بنی آدم اعضای یکدیگرند\nکه در آفرینش ز یک گوهرند"
    swapped = "که در آفرینش ز یک گوهرند\nبنی آدم اعضای یکدیگرند"
    assert cer(ref, swapped) > 0.5
    assert cer_any_order(ref, swapped) == 0.0
    # letters reversed within a line still count as errors
    assert cer_any_order(ref, swapped[::-1]) > 0.5
    # single line: same as cer
    assert cer_any_order("ایران", "ایرن") == cer("ایران", "ایرن")


def test_cer_empty_reference_ignores_ellipsis():
    from persian_fusion.text import cer_any_order

    for nothing in ["", "…", "...", " … ", "."]:
        assert cer("", nothing) == 0.0
        assert cer_any_order("", nothing) == 0.0
    assert cer("", "اللهم") == 1.0
    assert cer("سلام", "…") == 1.0


def test_cer_reading_accepts_reversed_word_order():
    from persian_fusion.text import cer_reading
    assert cer_reading("و همنوعان خود", "خود همنوعان و") == 0.0
    assert cer_reading("و همنوعان خود", "و همنوعان خود") == 0.0
    assert cer_reading("و همنوعان خود", "خود همنوعان") > 0


def test_for_scoring_folds_ezafe_hamza():
    from persian_fusion.text import for_scoring
    assert for_scoring("بهانهٔ") == for_scoring("بهانه")
