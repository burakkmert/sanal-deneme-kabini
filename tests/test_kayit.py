"""Numaralı çıktı klasörleri: 001, 002, ... sırayla açılmalı, eskisinin üstüne yazılmamalı."""
from kabin.kayit import numarali_klasor


def test_sirali_numara(tmp_path):
    a = numarali_klasor(tmp_path, "deneme")
    b = numarali_klasor(tmp_path, "deneme")
    c = numarali_klasor(tmp_path, "baska")
    assert [a.name, b.name, c.name] == ["001_deneme", "002_deneme", "003_baska"]


def test_bosluk_varsa_en_buyugun_ustune(tmp_path):
    (tmp_path / "007_eski").mkdir()
    assert numarali_klasor(tmp_path, "yeni").name == "008_yeni"
