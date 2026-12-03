"""Melez maskenin kuralları. Çalıştırma:  python -m pytest -q"""
import numpy as np
import pytest

from kabin.masking import build_hybrid_mask
from tests.yardimci import (EL, ON_KOL, UST_KOL, YUZ, GOVDE, haritalar, kapsama, kutu,
                            orijinal_maske)


def melez(eski_kol="yok", kol="long", etek=0, ust_bitis=640):
    return build_hybrid_mask(orijinal_maske(), haritalar(eski_kol, ust_bitis), sleeve=kol, hem_px=etek)


def test_govde_her_zaman_maskede():
    for kol in ("long", "short", "sleeveless"):
        assert kapsama(melez(kol=kol)["mask"], GOVDE) > 0.95


def test_yuz_ve_eller_hic_maskelenmez():
    m = melez(kol="long", etek=70)["mask"]
    assert kapsama(m, YUZ) == 0
    assert kapsama(m, EL) == 0


def test_kopuk_leke_silinir():
    assert orijinal_maske()[115, 320] == 255          # orijinalde var
    assert melez()["mask"][115, 320] == 0              # melezde yok


def test_kisa_kol_ciplak_on_kolu_korur():
    sonuc = melez(eski_kol="yok", kol="short")
    assert kapsama(sonuc["mask"], ON_KOL) == 0
    assert kapsama(sonuc["mask"], UST_KOL) > 0.95      # yeni kıyafetin kolu buraya çizilecek
    assert any("çıplak kol korundu" in n for n in sonuc["notes"])


def test_kolsuz_butun_kolu_korur():
    m = melez(eski_kol="yok", kol="sleeveless")["mask"]
    assert kapsama(m, ON_KOL) == 0
    assert kapsama(m, UST_KOL) == 0


@pytest.mark.parametrize("kol", ["short", "sleeveless"])
def test_kumasli_kola_dokunulmaz(kol):
    """Kişi uzun kollu giyiyorsa kol orijinal maskedeki gibi kalır (deney 008: manşet hatası)."""
    sonuc = melez(eski_kol="uzun", kol=kol)
    orijinal = orijinal_maske()
    assert kapsama(sonuc["mask"], ON_KOL) == kapsama(orijinal, ON_KOL)
    assert any("kumaşla kaplı" in n for n in sonuc["notes"])


def test_etek_payi_maskeyi_asagi_uzatir():
    alt = lambda m: int(np.nonzero((m > 127).any(axis=1))[0].max())  # noqa: E731
    assert alt(melez(etek=70)["mask"]) - alt(melez(etek=0)["mask"]) >= 60


def test_dar_kadrajda_etek_payi_kisilir():
    """Kadrajda pantolondan az yer kalınca pantolonun tamamı maskelenmemeli (deney 2: siyah pantolon)."""
    sonuc = melez(etek=70, ust_bitis=990)
    pantolon_gorunen = kutu(990, 1024, 260, 540)
    assert kapsama(sonuc["mask"], pantolon_gorunen) < 0.5
    assert any("kadraj dar" in n for n in sonuc["notes"])


def test_duzeltme_yoksa_orijinalle_ayni():
    """Uzun kol istenir, etek payı yoksa melez maske orijinal maskeden (leke hariç) farklı değil."""
    orijinal = orijinal_maske() > 127
    orijinal[110:125, 318:328] = False
    m = melez(eski_kol="uzun", kol="long", etek=0)["mask"] > 127
    assert (m != orijinal).mean() < 0.001


def test_hatali_girdi():
    with pytest.raises(ValueError):
        melez(kol="yarim")
    with pytest.raises(ValueError):
        build_hybrid_mask(np.zeros((10, 10), np.uint8), haritalar(), sleeve="long")
