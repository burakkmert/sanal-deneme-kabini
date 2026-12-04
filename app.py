"""Sanal Deneme Kabini - arayüz.

Çalıştırma:
    .\\ortam.ps1
    python app.py
Tarayıcıda açılan sayfada: kişi ve kıyafet fotoğrafını yükle, analiz otomatik
yapılır, istersen maskeyi önizle, sonra "Dene".
"""
import json
from pathlib import Path

import gradio as gr
from PIL import Image

from kabin.catvton import Motor
from kabin.garment_clip import KiyafetCLIP, maske_ayarlari
from kabin.gorsel import boya, yan_yana
from kabin.kayit import numarali_klasor
from kabin.masking import build_hybrid_mask

ROOT = Path(__file__).resolve().parent
KOL = [("Uzun kol", "long"), ("Kısa kol", "short"), ("Kolsuz", "sleeveless")]
KOL_TR = {deger: ad for ad, deger in KOL}
BOLLUK_TR = {"tight": "dar", "normal": "normal", "loose": "bol"}
BOY_TR = {"crop": "kısa (crop)", "normal": "normal", "long": "uzun"}
MAVI, KIRMIZI = (60, 120, 255), (255, 60, 60)

print("Modeller yükleniyor (ilk açılış bir iki dakika sürebilir)...")
motor = Motor()
clip = KiyafetCLIP(device="cpu")   # işlemcide: ekran kartı belleği üretime kalsın
print("Hazır.")


def analiz(kiyafet):
    """Kıyafet yüklenince çalışır: kol boyu ve etek payını tahmin edip formu doldurur."""
    if kiyafet is None:
        return gr.update(), gr.update(), ""
    c = clip.classify(kiyafet)
    a = maske_ayarlari(c)
    p = c["sleeve_p"]
    metin = (f"**Kıyafet analizi:** {KOL_TR[a['sleeve']]} "
             f"(uzun %{p['long'] * 100:.0f}, kısa %{p['short'] * 100:.0f}, kolsuz %{p['sleeveless'] * 100:.0f}) · "
             f"bolluk: {BOLLUK_TR[c['fit']]} · boy: {BOY_TR[c['length']]}")
    if not a["emin"]:
        metin += "\n\n⚠️ Kol tahmini emin değil, aşağıdan kontrol et."
    return a["sleeve"], a["hem_px"], metin


def maskeleri_hazirla(kisi, kiyafet, kol, etek):
    """Döndürür: (hazır kişi, hazır kıyafet, orijinal maske, melez maske, düzeltme notları)"""
    kisi_h, kiyafet_h = motor.hazirla(kisi, kiyafet if kiyafet is not None else kisi)
    orijinal, haritalar = motor.maskele(kisi_h, "upper")
    sonuc = build_hybrid_mask(orijinal, haritalar, sleeve=kol, hem_px=int(etek))
    return kisi_h, kiyafet_h, orijinal, Image.fromarray(sonuc["mask"]), sonuc["notes"]


def onizle(kisi, kiyafet, kol, etek):
    if kisi is None:
        raise gr.Error("Önce bir kişi fotoğrafı yükle.")
    kisi_h, _, orijinal, melez, notlar = maskeleri_hazirla(kisi, kiyafet, kol, etek)
    panel = yan_yana([boya(kisi_h, orijinal, MAVI), boya(kisi_h, melez, KIRMIZI)],
                     ["ORIJINAL MASKE", "MELEZ MASKE"])
    return panel, "**Düzeltmeler:** " + ("; ".join(notlar) or "yok (maske orijinalle aynı)"), gr.Tabs(selected="ayrinti")


def dene(kisi, kiyafet, kol, etek, karsilastir, adim, cfg, seed):
    if kisi is None or kiyafet is None:
        raise gr.Error("Kişi ve kıyafet fotoğrafının ikisini de yükle.")
    kisi_h, kiyafet_h, orijinal, melez, notlar = maskeleri_hazirla(kisi, kiyafet, kol, etek)
    seed = int(seed)

    sonuc, bilgi = motor.uret(kisi_h, kiyafet_h, motor.yumusat(melez), adim, cfg, seed)
    paneller = [kisi_h, kiyafet_h, boya(kisi_h, melez, KIRMIZI), sonuc]
    basliklar = ["KISI", "KIYAFET", "MELEZ MASKE", "SONUC"]
    kayit = {"sonuc_melez": sonuc, "maske_melez": melez}
    if karsilastir:
        sonuc_o, _ = motor.uret(kisi_h, kiyafet_h, motor.yumusat(orijinal), adim, cfg, seed)
        paneller += [boya(kisi_h, orijinal, MAVI), sonuc_o]
        basliklar += ["ORIJINAL MASKE", "ORIJINAL SONUC"]
        kayit.update({"sonuc_orijinal": sonuc_o, "maske_orijinal": orijinal})
    panel = yan_yana(paneller, basliklar)

    klasor = numarali_klasor(ROOT / "outputs" / "app", "deneme")
    kisi_h.save(klasor / "kisi.png")
    kiyafet_h.save(klasor / "kiyafet.png")
    panel.save(klasor / "karsilastirma.png")
    for ad, resim in kayit.items():
        resim.save(klasor / f"{ad}.png")
    ayarlar = {"kol": kol, "etek": int(etek), "duzeltmeler": notlar, "adim": int(adim),
               "cfg": float(cfg), "seed": seed, **bilgi}
    (klasor / "ayarlar.json").write_text(json.dumps(ayarlar, indent=2, ensure_ascii=False), encoding="utf-8")

    durum = (f"**Süre:** {bilgi['saniye']} sn · **VRAM:** {bilgi['vram_gb']} GB · "
             f"**Düzeltmeler:** {'; '.join(notlar) or 'yok'}\n\nKaydedildi: `{klasor}`")
    return sonuc, panel, durum, gr.Tabs(selected="sonuc")



with gr.Blocks(title="Sanal Deneme Kabini", theme=gr.themes.Soft(primary_hue="orange")) as demo:
    gr.Markdown("## 👕 Sanal Deneme Kabini · <small>CatVTON + kıyafete göre maske düzeltmesi. "
                "Sonuçlar yapay zekâ ile üretilir.</small>")
    
    with gr.Row():
        with gr.Column(scale=1, min_width=340):
            with gr.Row():
                kisi = gr.Image(label="Kişi fotoğrafı", type="pil", height=220)
                kiyafet = gr.Image(label="Kıyafet (üst giyim)", type="pil", height=220)
            
            analiz_metni = gr.Markdown()
            kol = gr.Radio(KOL, value="long", label="Yeni kıyafetin kolu")
            etek = gr.Slider(0, 120, value=35, step=5, label="Etek payı (piksel)",
                             info="Yeni kıyafet eskisinden ne kadar aşağı sarkabilir")
            with gr.Accordion("Gelişmiş", open=False):
                adim = gr.Slider(10, 50, value=20, step=5, label="Adım sayısı")
                cfg = gr.Slider(0.0, 7.5, value=2.5, step=0.5, label="CFG")
                seed = gr.Number(value=42, precision=0, label="Seed")
                karsilastir = gr.Checkbox(value=False,
                                          label="Orijinal maskeyle de üret (süre iki katına çıkar)")
            with gr.Row():
                btn_onizle = gr.Button("Maskeyi önizle")
                btn_dene = gr.Button("Dene", variant="primary")
        with gr.Column(scale=2, min_width=480):
            with gr.Tabs() as sekmeler:
                with gr.Tab("Sonuç", id="sonuc"):
                    sonuc_resmi = gr.Image(show_label=False, interactive=False, height=560, width=420)
                with gr.Tab("Ayrıntı", id="ayrinti"):
                    panel_resmi = gr.Image(show_label=False, interactive=False, height=480, elem_id="panel_resmi")
            durum = gr.Markdown()
            
    kiyafet.change(analiz, kiyafet, [kol, etek, analiz_metni])
    btn_onizle.click(onizle, [kisi, kiyafet, kol, etek], [panel_resmi, durum, sekmeler])
    btn_dene.click(dene, [kisi, kiyafet, kol, etek, karsilastir, adim, cfg, seed],
                   [sonuc_resmi, panel_resmi, durum, sekmeler])

if __name__ == "__main__":
    demo.queue(max_size=4).launch(inbrowser=True, show_error=True)