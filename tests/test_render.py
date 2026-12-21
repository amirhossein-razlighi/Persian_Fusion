import numpy as np
import pytest

from persian_fusion import fonts, render

STYLES = fonts.available_styles()
VERSE = "بشنو این نی چون شکایت می‌کند\nاز جدایی‌ها حکایت می‌کند"

pytestmark = pytest.mark.skipif(not STYLES, reason="no Persian fonts installed (run scripts/fetch_fonts.py)")


@pytest.mark.parametrize("style", STYLES)
def test_installed_fonts_cover_persian_letters(style):
    font = fonts.resolve(style)
    assert render.missing_chars("ا ب پ ت ث ج چ ح خ د ذ ر ز ژ س ش ص ض ط ظ ع غ ف ق ک گ ل م ن و ه ی", font) == []


@pytest.mark.parametrize("style", STYLES)
def test_render_produces_centred_ink(style):
    img = render.render(VERSE, style, width=512, height=256, layout="beyt")
    a = 255 - np.asarray(img.convert("L"))
    assert img.size == (512, 256)
    assert a.sum() > 0
    ys, xs = np.nonzero(a > 32)
    assert abs((xs.min() + xs.max()) / 2 - 256) < 16  # horizontally centred


@pytest.mark.parametrize("style", STYLES)
def test_shaping_joins_letters(style):
    # Joined Persian letters use contextual glyphs: the same letter shaped in
    # isolation and inside a word must map to different glyph ids. (Catches
    # fonts whose AAT morx table overrides GSUB, see FontSpec.strip_aat.)
    font = fonts.resolve(style)
    iso, _ = render.shape("ب", font, 64)
    word, _ = render.shape("ببب", font, 64)
    assert len({g.gid for g in word}) > 1 or word[0].gid != iso[0].gid


def test_shaping_is_rtl_visual_order():
    # HarfBuzz returns RTL runs in visual (left-to-right) order: the first glyph
    # drawn on the left belongs to the last character of the string.
    font = fonts.resolve(STYLES[0])
    glyphs, _ = render.shape("سلام", font, 64)
    assert glyphs[0].cluster > glyphs[-1].cluster


def test_beyt_puts_first_misra_on_the_right():
    style = STYLES[0]
    one = render.render_mask("ایران", style, size=64)
    pair = render.render_mask("ایران\nپژوهش", style, size=64, layout="beyt")
    right_half = pair[:, pair.shape[1] // 2 :]
    # The right half should contain roughly the ink of «ایران».
    assert abs(int((right_half > 0).sum()) - int((one > 0).sum())) / (one > 0).sum() < 0.25


def test_strict_rejects_missing_glyphs(tmp_path, monkeypatch):
    style = STYLES[0]
    with pytest.raises(ValueError):
        render.render("ایران \U0001F600", style)  # emoji isn't in calligraphy fonts
