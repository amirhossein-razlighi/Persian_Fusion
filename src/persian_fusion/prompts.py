"""Prompt builders with the exact wording each checkpoint was trained on (wording matters: a prompt phrased
differently from the training captions gives clearly worse text, see docs/stage0/results.md).

Checkpoint A (everyday Persian)
    words and short phrases: plain-paper caption + the text again in Arabic presentation forms, one token per
    letter shape ("Letter by letter, in its joined shapes: ..."); long lines: the same caption without that part;
    scenes: one of 40 scene templates + the presentation-form sentence.
Checkpoint B (calligraphy)
    one half-line (misra) on manuscript paper, or a verse (two half-lines side by side).
"""

from __future__ import annotations

from dataclasses import dataclass

from persian_fusion.pforms import to_pforms
from persian_fusion.text import normalize

TYPEFACES = {"modern": "a clean modern Persian typeface", "naskh": "clear Naskh script",
             "display": "bold Persian display lettering"}
INKS = ["black", "dark blue", "dark brown", "dark red"]
PAPERS_A = ["white paper", "cream paper", "light grey paper", "a pale blue background"]
PAPERS_B = ["aged cream", "blue", "pink", "green", "yellow"]
SCRIPTS_B = {"calligraphy": "Nastaliq", "Shekasteh": "Shekasteh"}  # option -> word used in the trained prompt

# Scene templates checkpoint A was trained on ({q} = the quoted text).
SCENES = {
    "whiteboard": 'A classroom: a teacher stands next to a whiteboard on which {q} is written in black marker; students sit at their desks.',
    "billboard": 'A highway billboard at dusk with cars passing below; the billboard shows the Persian text {q} in large bold letters.',
    "shop_sign": 'A small shop front on a Tehran street with a sign above the door that reads {q}.',
    "street_sign": 'A city street with a blue street-name sign on a pole; the sign reads {q}.',
    "book_cover": 'A hardcover book lying on a wooden table; its cover title reads {q}.',
    "cake": 'A birthday cake on a table with {q} written on it in chocolate icing.',
    "banner": 'A crowd on a street holding up a long cloth banner that reads {q}.',
    "chalkboard": 'A cafe chalkboard menu standing on the pavement with {q} written on it in white chalk.',
    "mug": 'A white coffee mug on an office desk, printed with {q}.',
    "neon": 'A neon sign glowing on a brick wall at night, spelling {q}.',
    "truck": 'A delivery truck driving on a road with {q} painted on its side.',
    "tshirt": 'A person wearing a plain white T-shirt printed with {q}.',
    "menu_board": 'A restaurant menu board on a wall listing dishes, with the heading {q}.',
    "road_sign": 'A road sign beside a highway exit that reads {q}.',
    "phone": 'A smartphone lying on a table, its screen showing a message that reads {q}.',
    "jar_label": 'A glass jar on a kitchen shelf with a paper label that reads {q}.',
    "poster": 'A classroom wall poster with the title {q} in large letters.',
    "station_board": 'A train station departure board showing the destination {q}.',
    "door_plaque": 'A wooden door with a small brass plaque that reads {q}.',
    "newspaper": 'A newspaper on a cafe table with the headline {q}.',
    "greeting_card": 'A greeting card on a table with {q} written on the front.',
    "bus": 'A bus at a stop with the route sign {q} above its windshield.',
    "shopping_bag": 'A paper shopping bag with the store name {q} printed on it.',
    "slide": 'A laptop screen showing a presentation slide with the title {q}.',
    "mural": 'A stone wall with a painted mural slogan reading {q}.',
    "pharmacy": 'A pharmacy shop window with a sticker that reads {q}.',
    "notebook": 'A notebook open on a desk with {q} handwritten neatly on the page.',
    "marquee": 'A movie theater marquee at night with the film title {q}.',
    "wedding_card": 'A wedding invitation card on lace with {q} printed in the middle.',
    "taxi": 'A taxi with a roof sign that reads {q}.',
    "product_box": 'A product box on a store shelf with the brand name {q}.',
    "jersey": 'A sports jersey hanging on a wall with {q} printed across the back.',
    "placard": 'A street protest placard held up in a crowd reading {q}.',
    "bakery": 'A bakery storefront with a hanging wooden sign reading {q}.',
    "stage_screen": 'A conference stage with a large screen behind the speaker showing {q}.',
    "metro_sign": 'A metro station wall sign that reads {q}.',
    "calendar": "A calendar on a wall with {q} written as the month's note.",
    "kids_book": "A children's book cover with the title {q} above a drawing of a garden.",
    "rooftop_billboard": 'A billboard on a building roof in a busy square showing {q}.',
    "reception": 'An office reception desk with a name sign reading {q}.'
}


@dataclass
class Prompt:
    prompt: str
    text: str          # the exact text the image should show (half-lines joined by a newline)
    width: int
    height: int
    kind: str


def split_verse(text: str) -> list[str]:
    """'misra 1 | misra 2' or two lines -> two half-lines; otherwise one."""
    parts = [p.strip() for p in text.replace("|", "\n").split("\n") if p.strip()]
    return parts[:2] if len(parts) >= 2 else parts


def kind_for(text: str) -> str:
    n = len(text.split())
    return "word" if n == 1 else ("phrase" if n <= 4 else "line")


def pf_sentence(text: str) -> str:
    return f"Letter by letter, in its joined shapes: «{to_pforms(text)}»."


def prompt_a(text: str, kind: str = "auto", typeface: str = "modern", ink: str = "black",
             paper: str = "white paper", scene: str | None = None) -> Prompt:
    """Checkpoint A. ``kind``: auto | word | phrase | line | scene (``scene`` = a key of SCENES or a template
    containing {q})."""
    t = normalize(text, keep_diacritics=True).strip()
    if scene or kind == "scene":
        tmpl = SCENES.get(scene or "whiteboard", scene or SCENES["whiteboard"])
        if "{q}" not in tmpl:
            raise ValueError("a custom scene template must contain {q}")
        p = f"{tmpl.format(q=f'«{t}»')} The text is Persian, written exactly as given. {pf_sentence(t)}"
        return Prompt(p, t, 1024, 1024, "scene")
    k = kind_for(t) if kind == "auto" else kind
    noun = {"word": "word", "phrase": "phrase", "line": "line of text"}[k]
    face = TYPEFACES.get(typeface, typeface)
    p = f"The Persian {noun} «{t}» written in {face}, in {ink} ink on {paper}. "
    if k != "line":  # letter shapes help words and phrases but hurt long lines
        p += pf_sentence(t) + " "
    p += "Only this text, exactly as given, sharp and clearly legible, nothing else."
    return Prompt(p, t, 1024, 1024, k)


def prompt_b(text: str, paper: str = "aged cream", script: str = "calligraphy") -> Prompt:
    """Checkpoint B. One half-line, or a verse given as 'half 1 | half 2' (or two lines)."""
    script = SCRIPTS_B.get(script, script)
    halves = [normalize(h, keep_diacritics=True) for h in split_verse(text)]
    if not halves:
        raise ValueError("empty text")
    if len(halves) == 1:
        p = (f"A line of Persian calligraphy from an old manuscript. The calligraphy is {script} in black ink on "
             f"{paper} paper, in a single line. It reads exactly, in Persian, as 1 half-lines: «{halves[0]}»")
        return Prompt(p, halves[0], 1600, 640, "half-line")
    a, b = halves
    vp = "aged" if paper.startswith("aged") else paper  # verse captions were trained as "on aged paper"
    p = (f"A line of Persian calligraphy from an old manuscript, on {vp} paper. The calligraphy is {script} in "
         f"black ink, as one verse, its two half-lines side by side. It reads exactly, in Persian, as two "
         f"half-lines: «{a}» «{b}»")
    return Prompt(p, f"{a}\n{b}", 1344, 768, "verse")
