"""Adım 6: Toplu deney. Her kişi x her kıyafet x her seed için orijinal ve melez maskeyle üretim.

Gece boyunca kendi kendine çalışacak şekilde yazıldı:
  - Her sonuç biter bitmez diske yazılır, sonuçlar.csv satır satır büyür.
  - Bir üretim hata verirse kaydedilir ve sıradakine geçilir, script durmaz.
  - Yarıda kesilirse aynı komutu --klasor ile tekrar çalıştır: bitenleri atlar, kaldığı yerden devam eder.
  - Melez maske orijinalle aynıysa (hiç düzeltme yoksa) tek üretim yapılır, süre kazanılır.

Kullanım:
  python scripts/06_toplu_deney.py --kisiler "C:\\Users\\Monster\\Desktop\\kisi_test"
Devam etmek için:
  python scripts/06_toplu_deney.py --kisiler "..." --klasor outputs\\06_toplu\\001_deney
"""
import argparse
import csv
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))   # 'kabin' paketini bulabilmek için

from kabin.catvton import Motor  # noqa: E402
from kabin.garment_clip import KiyafetCLIP, maske_ayarlari  # noqa: E402
from kabin.gorsel import boya, yan_yana  # noqa: E402
from kabin.kayit import numarali_klasor  # noqa: E402
from kabin.masking import build_hybrid_mask  # noqa: E402

UZANTILAR = (".jpg", ".jpeg", ".png", ".webp")
MAVI, KIRMIZI = (60, 120, 255), (255, 60, 60)
SUTUNLAR = ["kisi", "kiyafet", "seed", "kol", "etek", "duzeltmeler", "maske_ayni",
            "sure_orijinal", "sure_melez", "hata", "puan"]


def varsayilan_kiyafetler():
    """CatVTON örneklerinden üç kıyafet: kısa kol, uzun kol, kolsuz."""
    k = Path(os.environ["CATVTON_DIR"]) / "resource" / "demo" / "example" / "condition" / "upper"
    return {"forma": k / "23255574_53383833_1000.jpg",
            "hirka": k / "21514384_52353349_1000.jpg",
            "yelek": k / "22790049_53294275_1000.jpg"}


def kisileri_bul(klasor, model7_ekle=True):
    kisiler = {p.stem: p for p in sorted(Path(klasor).iterdir()) if p.suffix.lower() in UZANTILAR}
    if model7_ekle:
        m7 = Path(os.environ["CATVTON_DIR"]) / "resource" / "demo" / "example" / "person" / "men" / "model_7.png"
        if m7.exists():
            kisiler = {"model_7": m7, **kisiler}
    return kisiler


def biten_isler(csv_yolu):
    """Hatasız biten işleri döndürür. Hatalı satırları dosyadan siler ki tekrar denensinler."""
    if not csv_yolu.exists():
        return set()
    with open(csv_yolu, newline="", encoding="utf-8") as f:
        satirlar = [r for r in csv.DictReader(f) if not r["hata"]]
    with open(csv_yolu, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=SUTUNLAR)
        w.writeheader()
        w.writerows(satirlar)
    return {(r["kisi"], r["kiyafet"], r["seed"]) for r in satirlar}


def ozet_kaydet(klasor, cift, kisi_ad, kiy_ad, seedler):
    """Diskteki dosyalardan özet görsel kurar: üstte maskeler, altta her seed'in sonucu."""
    kisi = Image.open(cift / "kisi.png")
    kiyafet = Image.open(cift / "kiyafet.png")
    orijinal, melez = Image.open(cift / "maske_orijinal.png"), Image.open(cift / "maske_melez.png")
    satirlar = [yan_yana([kucult(kisi), kucult(kiyafet), kucult(boya(kisi, orijinal, MAVI)),
                          kucult(boya(kisi, melez, KIRMIZI))],
                         ["KISI", "KIYAFET", "ORIJINAL MASKE", "MELEZ MASKE"])]
    for seed in seedler:
        o, m = cift / f"sonuc_orijinal_seed{seed}.png", cift / f"sonuc_melez_seed{seed}.png"
        if o.exists() and m.exists():
            satirlar.append(yan_yana([kucult(Image.open(o)), kucult(Image.open(m))],
                                     [f"ORIJINAL seed {seed}", f"MELEZ seed {seed}"]))
    genislik = max(r.width for r in satirlar)
    ozet = Image.new("RGB", (genislik, sum(r.height for r in satirlar)), "white")
    y = 0
    for r in satirlar:
        ozet.paste(r, (0, y))
        y += r.height
    ozet.save(klasor / f"ozet__{kisi_ad}__{kiy_ad}.png")


def satir_ekle(csv_yolu, satir):
    yeni = not csv_yolu.exists()
    with open(csv_yolu, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=SUTUNLAR)
        if yeni:
            w.writeheader()
        w.writerow(satir)


def kucult(img, oran=0.5):
    return img.resize((int(img.width * oran), int(img.height * oran)), Image.LANCZOS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kisiler", required=True, help="kişi fotoğrafları klasörü")
    ap.add_argument("--seedler", default="42,7,123", help="virgülle ayrılmış seed listesi")
    ap.add_argument("--adim", type=int, default=20)
    ap.add_argument("--cfg", type=float, default=2.5)
    ap.add_argument("--klasor", default=None, help="yarıda kalan bir deneye devam etmek için klasörü")
    ap.add_argument("--model7_yok", action="store_true", help="model_7'yi deneye ekleme")
    ap.add_argument("--kiyafetler", default="forma,hirka,yelek",
                    help="denenecek kıyafetler, virgülle: forma,hirka,yelek")
    ap.add_argument("--ciplak_esik", type=float, default=0.8,
                    help="çıplak kol koruması için kolun en az ne kadarı ten olmalı (0-1)")
    args = ap.parse_args()

    seedler = [int(s) for s in args.seedler.split(",")]
    kisiler = kisileri_bul(args.kisiler, not args.model7_yok)
    secilen = [k.strip() for k in args.kiyafetler.split(",")]
    kiyafetler = {k: v for k, v in varsayilan_kiyafetler().items() if k in secilen}
    if not kiyafetler:
        sys.exit("Kıyafet seçilmedi. Seçenekler: forma, hirka, yelek")
    if not kisiler:
        sys.exit("Kişi fotoğrafı bulunamadı.")
    for ad, yol in kiyafetler.items():
        if not yol.exists():
            sys.exit(f"Kıyafet bulunamadı: {yol}")

    klasor = Path(args.klasor) if args.klasor else numarali_klasor(ROOT / "outputs" / "06_toplu", "deney")
    klasor.mkdir(parents=True, exist_ok=True)
    csv_yolu = klasor / "sonuclar.csv"
    bitenler = biten_isler(csv_yolu)
    toplam = len(kisiler) * len(kiyafetler) * len(seedler)
    print(f"{len(kisiler)} kişi x {len(kiyafetler)} kıyafet x {len(seedler)} seed = {toplam} iş "
          f"({len(bitenler)} tanesi daha önce bitmiş)")
    print(f"Çıktı: {klasor}\n")
    (klasor / "ayarlar.json").write_text(json.dumps(
        {"kisiler": {k: str(v) for k, v in kisiler.items()}, "kiyafetler": {k: str(v) for k, v in kiyafetler.items()},
         "seedler": seedler, "adim": args.adim, "cfg": args.cfg, "ciplak_esik": args.ciplak_esik}, indent=2, ensure_ascii=False), encoding="utf-8")

    print("Modeller yükleniyor...")
    motor = Motor()
    clip = KiyafetCLIP(device="cpu")

    # Kıyafet analizi her kıyafet için bir kez
    kiyafet_ayar = {}
    for ad, yol in kiyafetler.items():
        a = maske_ayarlari(clip.classify(Image.open(yol)))
        kiyafet_ayar[ad] = a
        print(f"  {ad}: kol={a['sleeve']} etek={a['hem_px']}")

    sayac, baslangic = len(bitenler), time.time()
    for kisi_ad, kisi_yol in kisiler.items():
        for kiy_ad, kiy_yol in kiyafetler.items():
            if all((kisi_ad, kiy_ad, str(s)) in bitenler for s in seedler):
                continue
            ayar = kiyafet_ayar[kiy_ad]
            cift = klasor / f"{kisi_ad}__{kiy_ad}"
            cift.mkdir(exist_ok=True)
            try:
                kisi, kiyafet = motor.hazirla(Image.open(kisi_yol), Image.open(kiy_yol))
                orijinal, haritalar = motor.maskele(kisi, "upper")
                h = build_hybrid_mask(orijinal, haritalar, sleeve=ayar["sleeve"], hem_px=ayar["hem_px"],
                                      bare_min=args.ciplak_esik)
                melez = Image.fromarray(h["mask"])
                ayni = bool(np.array_equal(np.array(orijinal) > 127, h["mask"] > 127))
                kisi.save(cift / "kisi.png")
                kiyafet.save(cift / "kiyafet.png")
                orijinal.save(cift / "maske_orijinal.png")
                melez.save(cift / "maske_melez.png")
            except Exception:
                hata = traceback.format_exc().strip().splitlines()[-1]
                print(f"[HATA] {kisi_ad} + {kiy_ad} maske aşamasında: {hata}")
                for s in seedler:
                    satir_ekle(csv_yolu, {"kisi": kisi_ad, "kiyafet": kiy_ad, "seed": s, "hata": hata})
                continue

            for seed in seedler:
                if (kisi_ad, kiy_ad, str(seed)) in bitenler:
                    continue
                sayac += 1
                satir = {"kisi": kisi_ad, "kiyafet": kiy_ad, "seed": seed, "kol": ayar["sleeve"],
                         "etek": ayar["hem_px"], "duzeltmeler": "; ".join(h["notes"]) or "yok",
                         "maske_ayni": ayni, "hata": "", "puan": ""}
                try:
                    s_o, b_o = motor.uret(kisi, kiyafet, motor.yumusat(orijinal), args.adim, args.cfg, seed)
                    s_o.save(cift / f"sonuc_orijinal_seed{seed}.png")
                    satir["sure_orijinal"] = b_o["saniye"]
                    if ayni:
                        s_m = s_o
                        satir["sure_melez"] = 0
                    else:
                        s_m, b_m = motor.uret(kisi, kiyafet, motor.yumusat(melez), args.adim, args.cfg, seed)
                        satir["sure_melez"] = b_m["saniye"]
                    s_m.save(cift / f"sonuc_melez_seed{seed}.png")
                except Exception:
                    satir["hata"] = traceback.format_exc().strip().splitlines()[-1]
                    print(f"[HATA] {kisi_ad} + {kiy_ad} seed {seed}: {satir['hata']}")
                satir_ekle(csv_yolu, satir)
                gecen = time.time() - baslangic
                print(f"[{sayac}/{toplam}] {kisi_ad} + {kiy_ad} seed {seed} bitti "
                      f"({gecen / 60:.0f} dk geçti)")

            try:
                ozet_kaydet(klasor, cift, kisi_ad, kiy_ad, seedler)
            except Exception:
                print(f"[HATA] {kisi_ad} + {kiy_ad} özet görseli: {traceback.format_exc().strip().splitlines()[-1]}")

    hatali = 0
    if csv_yolu.exists():
        with open(csv_yolu, newline="", encoding="utf-8") as f:
            hatali = sum(1 for r in csv.DictReader(f) if r["hata"])
    print(f"\nBitti. Toplam süre {(time.time() - baslangic) / 60:.0f} dk, hatalı iş: {hatali}")
    print(f"Özet görseller ve sonuclar.csv: {klasor}")


if __name__ == "__main__":
    main()