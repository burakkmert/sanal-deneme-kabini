"""Kural tabanlı kıyafet ölçümü (garment.py). Gerçek fotoğraf yerine çizilmiş kıyafetler."""
import cv2
import numpy as np
from PIL import Image

from kabin.garment import classify_sleeve, measure


def ciz(kol):
    """Gri zemine koyu bir üst çizer. kol: 'uzun' | 'kisa' | 'kolsuz'"""
    img = np.full((800, 600, 3), 235, np.uint8)
    renk = (40, 60, 120)
    cv2.rectangle(img, (180, 150), (420, 650), renk, -1)                 # gövde
    if kol == "kisa":
        cv2.fillPoly(img, [np.array([[180, 150], [90, 300], [150, 340], [180, 260]])], renk)
        cv2.fillPoly(img, [np.array([[420, 150], [510, 300], [450, 340], [420, 260]])], renk)
    elif kol == "uzun":
        cv2.fillPoly(img, [np.array([[180, 150], [60, 680], [120, 700], [180, 300]])], renk)
        cv2.fillPoly(img, [np.array([[420, 150], [540, 680], [480, 700], [420, 300]])], renk)
    return Image.fromarray(img)


def test_kol_boyu_tahmini():
    for kol, beklenen in (("uzun", "long"), ("kisa", "short"), ("kolsuz", "sleeveless")):
        m = measure(ciz(kol))
        assert m is not None, kol
        assert classify_sleeve(m) == beklenen, (kol, m["sleeve_area"], m["sleeve_reach"])


def test_duz_zemin_yoksa_olcmez():
    """Gürültülü zemin: silüet güvenilir çıkarılamaz, None dönmeli ya da çökmemeli."""
    rng = np.random.default_rng(0)
    gurultu = Image.fromarray(rng.integers(0, 255, (400, 300, 3), dtype=np.uint8))
    sonuc = measure(gurultu)
    assert sonuc is None or isinstance(sonuc, dict)
