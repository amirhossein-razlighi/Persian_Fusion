import unicodedata

from persian_fusion.pforms import pieces, to_pforms
from persian_fusion.text import normalize


def test_known_word():
    assert to_pforms("کتابخانه") == "ﮐﺘﺎﺑﺨﺎﻧﻪ"


def test_isolated_and_right_joining():
    assert to_pforms("ب") == "ﺏ"
    assert to_pforms("در") == "ﺩﺭ"  # dal never joins forward, so reh is isolated
    assert to_pforms("بر") == "ﺑﺮ"


def test_persian_letters_and_space():
    assert to_pforms("پی گ") == "ﭘﯽ ﮒ"


def test_lam_alef_ligature():
    assert to_pforms("لا") == "ﻻ"
    assert to_pforms("سلام") == "ﺳﻼﻡ"  # after the ligature mim is isolated (alef does not join forward)


def test_zwnj_breaks_joining_and_is_dropped():
    # روم: reh isolated (start), waw isolated (reh doesn't join forward), mim isolated
    assert to_pforms("می‌روم") == "ﻣﯽﺭﻭﻡ"


def test_marks_are_transparent():
    s = to_pforms("بَت")
    assert s == "ﺑَﺖ"


def test_hamza_does_not_join():
    assert to_pforms("بء") == "ﺏﺀ"


def test_roundtrip_nfkc():
    for w in ["کتابخانه", "سلام دنیا", "گل‌های زیبا", "پژوهش", "چشم"]:
        assert normalize(unicodedata.normalize("NFKC", to_pforms(w))).replace("‌", "") == normalize(w).replace("‌", "")


def test_pieces():
    assert pieces("کتابخانه") == ["کتا", "بخا", "نه"]
    assert pieces("در خانه") == ["د", "ر", "خا", "نه"]
