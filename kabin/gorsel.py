"""Görselleştirme yardımcıları: maskeyi fotoğrafın üstünde göster, panelleri yan yana diz."""
import numpy as np
from PIL import Image, ImageDraw


def boya(kisi, maske, renk):
    """Maskelenen bölgeyi yarı saydam renkle boyar."""
    img = np.array(kisi.convert("RGB")).astype(np.float32)
    m = np.array(maske.convert("L")) > 127
    img[m] = img[m] * 0.45 + np.array(renk, np.float32) * 0.55
    return Image.fromarray(img.astype(np.uint8))


def yan_yana(resimler, basliklar):
    """Aynı boyuttaki resimleri başlıklarıyla yan yana dizer."""
    w, h = resimler[0].size
    tuval = Image.new("RGB", (w * len(resimler) + 6 * (len(resimler) - 1), h + 30), "white")
    ciz = ImageDraw.Draw(tuval)
    for i, (r, b) in enumerate(zip(resimler, basliklar)):
        tuval.paste(r.convert("RGB"), (i * (w + 6), 30))
        ciz.text((i * (w + 6) + 8, 8), b, fill="black")
    return tuval