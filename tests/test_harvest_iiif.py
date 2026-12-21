import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from discover_ext_real import guess_poet  # noqa: E402
from harvest_iiif import image_urls, label_text, parse_manifest, rights_ok, safe_id  # noqa: E402

V2 = {
    "@context": "http://iiif.io/api/presentation/2/context.json",
    "@id": "https://ex.org/m/1/manifest",
    "@type": "sc:Manifest",
    "label": [{"@value": "Divan of Hafiz", "@language": "en"}],
    "license": "https://creativecommons.org/licenses/by/4.0/",
    "attribution": "Some Library",
    "metadata": [{"label": "Language", "value": "Persian"}, {"label": "Author", "value": "<b>Hafiz</b>"}],
    "sequences": [{"canvases": [{
        "@id": "https://ex.org/c/1", "label": "f. 1r", "width": 4000, "height": 6000,
        "images": [{"resource": {"@id": "https://img.ex.org/iiif/p1/full/full/0/default.jpg",
                                 "service": {"@id": "https://img.ex.org/iiif/p1/", "profile": "http://iiif.io/api/image/2/level2.json"}}}],
    }]}],
}

V3 = {
    "@context": "http://iiif.io/api/presentation/3/context.json",
    "id": "https://ex.org/m/2", "type": "Manifest",
    "label": {"en": ["Shahnama"]},
    "rights": "http://creativecommons.org/publicdomain/zero/1.0/",
    "requiredStatement": {"label": {"en": ["Attribution"]}, "value": {"en": ["Museum X"]}},
    "items": [{"id": "https://ex.org/c/a", "type": "Canvas", "width": 1000, "height": 800, "label": {"none": ["1"]},
               "items": [{"items": [{"body": {"id": "https://img/x/full/max/0/default.jpg", "type": "Image",
                                              "service": [{"id": "https://img/x", "type": "ImageService3"}]}}]}]}],
}


def test_label_text_variants():
    assert label_text([{"@value": "a"}, "b"]) == "a; b"
    assert label_text({"en": ["x"], "fr": ["y"]}) == "x"
    assert label_text("<i>bold</i>") == "bold"
    assert label_text(None) == ""


def test_parse_v2():
    p = parse_manifest(V2)
    assert p["version"] == 2 and p["title"] == "Divan of Hafiz"
    assert p["metadata"]["Author"] == "Hafiz"
    assert p["rights"].startswith("https://creativecommons.org")
    c = p["canvases"][0]
    assert c["service"] == "https://img.ex.org/iiif/p1" and c["width"] == 4000
    urls = image_urls(c, 2400)
    assert urls[0] == "https://img.ex.org/iiif/p1/full/!2400,2400/0/default.jpg"
    assert "https://img.ex.org/iiif/p1/full/,2400/0/default.jpg" in urls  # portrait fallback
    assert urls[-1] == "https://img.ex.org/iiif/p1/full/full/0/default.jpg"


def test_parse_v3():
    p = parse_manifest(V3)
    assert p["version"] == 3 and p["title"] == "Shahnama" and p["attribution"] == "Museum X"
    c = p["canvases"][0]
    assert c["service"] == "https://img/x" and c["service_version"] == 3
    urls = image_urls(c, 2400)
    assert urls[0] == "https://img/x/full/!2400,2400/0/default.jpg"
    assert "https://img/x/full/max/0/default.jpg" in urls  # small image: v3 'max'


def test_rights_and_ids():
    assert rights_ok("http://creativecommons.org/publicdomain/zero/1.0/")
    assert rights_ok("")
    assert not rights_ok("In Copyright - all rights reserved")
    assert not rights_ok("http://rightsstatements.org/vocab/InC/1.0/")
    assert safe_id("Per 127/95") == "Per_127_95"


def test_guess_poet():
    assert guess_poet("Folio from a Divan of Hafiz") == ("Hafez", True)
    assert guess_poet("Bahram Gur, from the Shahnama of Firdausi") == ("Ferdowsi", True)
    assert guess_poet("Calligraphy, Persian Verses") == ("", True)
    assert guess_poet("Qur'an folio") == ("", False)


def test_item_restriction_vs_block():
    from harvest_iiif import is_item_restriction

    assert is_item_restriction(403, "application/json", '{"status":403,"message":"Serving this image is restricted due to access conditions"}')
    assert not is_item_restriction(403, "text/html; charset=UTF-8", "<title>Attention Required! | Cloudflare</title>")
    assert not is_item_restriction(200, "application/json", "restricted")
