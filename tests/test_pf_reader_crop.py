import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from pf_reader import crop_text  # noqa: E402


def test_blank_and_tiny_images_do_not_crash():
    for size in [(64, 64), (2000, 40), (3, 3)]:
        out = crop_text(Image.new("RGB", size, (240, 230, 210)))
        assert isinstance(out, Image.Image)


def test_text_like_blob_is_cropped():
    a = np.full((200, 600, 3), 235, np.uint8)
    a[90:120, 100:500] = 20
    out = crop_text(Image.fromarray(a))
    assert out.size[0] < 600
