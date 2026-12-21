from persian_fusion.retrieve import PoemIndex, grams

ROWS = [
    {"poem_url": "/hafez/1", "poet": "hafez", "text": "الا یا ایها الساقی ادر کاسا و ناولها\nکه عشق آسان نمود اول ولی افتاد مشکل‌ها"},
    {"poem_url": "/hafez/1", "poet": "hafez", "text": "به بوی نافه‌ای کاخر صبا زان طره بگشاید\nز تاب جعد مشکینش چه خون افتاد در دل‌ها"},
    {"poem_url": "/saadi/2", "poet": "saadi", "text": "بنی آدم اعضای یک پیکرند\nکه در آفرینش ز یک گوهرند"},
]


def test_grams_ignore_spaces():
    assert grams("ab cd") == grams("abcd")


def test_noisy_reading_finds_the_poem():
    idx = PoemIndex(ROWS)
    # OCR-style noise: dropped letters and a wrong one
    got = idx.poems_for(["بنی ادم اعضای یک پیکرن", "که عشق اسان نمود اول ولی افناد مشکلها", "که در افرینش ز یک گوهرند"])
    assert [p["url"] for p in got][:2] == ["/saadi/2", "/hafez/1"]
    assert got[0]["votes"] == 2 and got[0]["couplets"][0][0].startswith("بنی")


def test_garbage_reading_votes_for_nothing():
    assert PoemIndex(ROWS).poems_for(["xyz qqq"]) == []
