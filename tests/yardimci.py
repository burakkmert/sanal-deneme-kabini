"""Testler için sentetik segmentasyon haritaları.

Gerçek fotoğraf ve GPU gerekmeden maske kurallarını sınamak için, dikdörtgenlerden
oluşan basit bir "insan" çiziyoruz. Bölgeler 1024x768 bir görüntüde:

    baş        y  40-260   (DensePose 23)     yüz (LIP)  y 60-200
    gövde      y 260-640   (DensePose 1)
    üst kollar y 290-480   (DensePose 15)
    ön kollar  y 480-700   (DensePose 19)
    eller      y 700-780   (DensePose 3)
    uyluklar   y 640-1000  (DensePose 7)      pantolon (LIP)
"""
import numpy as np

from kabin.labels import LIP
from kabin.masking import ParseMaps

H, W = 1024, 768


def kutu(y0, y1, x0, x1):
    m = np.zeros((H, W), bool)
    m[y0:y1, x0:x1] = True
    return m


BAS = kutu(40, 260, 330, 470)
YUZ = kutu(60, 200, 350, 450)
GOVDE = kutu(260, 640, 260, 540)
UST_KOL = kutu(290, 480, 190, 250) | kutu(290, 480, 550, 610)
ON_KOL = kutu(480, 700, 180, 240) | kutu(480, 700, 560, 620)
EL = kutu(700, 780, 175, 240) | kutu(700, 780, 560, 625)
UYLUK = kutu(640, 1000, 260, 540)


def haritalar(eski_kol="yok", ust_bitis=640):
    """eski_kol: kişinin üstündeki kıyafetin kolu -> 'yok' (atlet) ya da 'uzun'.
    ust_bitis: eski üst kıyafetin bittiği satır (kadraj darlığını denemek için)."""
    dp = np.zeros((H, W), np.uint8)
    for bolge, kod in ((BAS, 23), (GOVDE, 1), (UST_KOL, 15), (ON_KOL, 19), (EL, 3), (UYLUK, 7)):
        dp[bolge] = kod
    lip = np.zeros((H, W), np.uint8)
    atr = np.zeros((H, W), np.uint8)
    lip[YUZ] = LIP["face"]
    lip[UST_KOL | ON_KOL | EL] = LIP["left_arm"]
    lip[kutu(260, ust_bitis, 260, 540)] = LIP["upper_clothes"]
    lip[kutu(ust_bitis, H, 250, 550)] = LIP["pants"]
    if eski_kol == "uzun":
        lip[UST_KOL | ON_KOL] = LIP["upper_clothes"]
    return ParseMaps(dp, lip, atr)


def orijinal_maske():
    """AutoMasker'a benzeyen kaba maske: gövde + kollar, kenarlardan geniş, el ve yüz hariç,
    kulağın yanında kopuk küçük bir leke."""
    m = (GOVDE | UST_KOL | ON_KOL).copy()
    m[250:650, 150:650] |= True          # kutu gibi geniş
    m[BAS | EL | kutu(640, H, 0, W)] = False
    m[110:125, 318:328] = True           # kulak lekesi
    return m.astype(np.uint8) * 255


def kapsama(maske, bolge):
    """Bölgenin yüzde kaçı maskede (0-1)."""
    return float((maske[bolge] > 127).mean())
