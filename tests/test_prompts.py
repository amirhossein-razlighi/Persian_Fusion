from persian_fusion.prompts import SCENES, kind_for, prompt_a, prompt_b, split_verse


def test_kind_and_verse_split():
    assert kind_for("نان") == "word" and kind_for("نان تازه داغ") == "phrase"
    assert kind_for("این یک جمله نسبتا بلند برای آزمایش است") == "line"
    assert split_verse("الف ب | ج د") == ["الف ب", "ج د"] and split_verse("یک\nدو") == ["یک", "دو"]


def test_a_word_has_letter_shapes_line_does_not():
    w = prompt_a("نان تازه")
    assert "Letter by letter" in w.prompt and w.kind == "phrase" and (w.width, w.height) == (1024, 1024)
    line = prompt_a("این یک جمله نسبتا بلند برای آزمایش است")
    assert line.kind == "line" and "Letter by letter" not in line.prompt


def test_a_scene_template():
    s = prompt_a("کافه بهار", scene="shop_sign")
    assert s.kind == "scene" and "«کافه بهار»" in s.prompt and len(SCENES) == 40


def test_b_half_line_and_verse():
    h = prompt_b("بیا که ما سپر انداختیم اگر جنگ است", paper="blue")
    assert (h.width, h.height, h.kind) == (1600, 640, "half-line") and "on blue paper" in h.prompt
    assert "is Nastaliq" in h.prompt  # the trained wording is kept inside the prompt
    v = prompt_b("چو ماه نو | زند به گوشه")
    assert (v.width, v.height, v.kind) == (1344, 768, "verse") and "on aged paper" in v.prompt
    assert v.text == "چو ماه نو\nزند به گوشه"
