#!/usr/bin/env python3
"""oturum_basi.py s1 ve ozet_dogrula.py s2 sınamaları (unittest; jax gerektirmez).

Fikstürler gerçek dosyaların biçimiyle kurulur: not başlığı ve Durum satırı N-072/N-073
biçiminde (kalın ve kalınsız Durum, çok satırlı not), KOD_LISTESI satırı 6 sütunlu ve
son sütunda `16 hex` (açıklamalı ve açıklamasız), belge tablosu 2 sütunlu. Sürüm 1'in sessizce
atladığı üç satır (D-022 m. 6) KOD_LISTESI'nin 22 Aralık 13:01 hâlinden aynen alındı.
Her şart için durduran ve geçen durum vardır.
"""
import contextlib
import hashlib
import io
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import oturum_basi as ob  # noqa: E402
import ozet_dogrula as od  # noqa: E402


# KOD_LISTESI.md'nin gerçek satırları, değiştirilmeden (depo f3d6adc)
GERCEK_UC = {
    'olcum_A0B0_T4.py':
        "| olcum_A0B0_T4.py | kod/ortam_E | 1b, AS-42 | A0B0 genomlarının ΔF'sinin sürüm 10 ile T4'te yeniden ölçümü (`--asama olc`: yalnızca standart sınama, BAG_TOHUM, ekrana sayı yazmaz, kayıt noktası, künyede device_kind) ve §24.64 F'nin okuma kuralı (`--asama oku`: eşleşmiş jackknife-t, ε = 0,05, Bonferroni, sınıflama ve karar; yüzdelik bootstrap betimsel). o6_jax_e_v10.py, o6_degerC.py sürüm 6, o6_kademe1.py özetlerini denetler; o6_degerC'yi değiştirmeden sürüm 10'a bağlar | Künyede XLA_FLAGS (§24.66; okuma λ'ların aynı ayarla ölçüldüğünü denetler). Önceki hâl `9e12e612c6dadccd` (T4'te yalnızca sınandı) | Yardımcı | `ce610a4905b0f14e` |",
    'colab_A100.py':
        "| colab_A100.py | kod/ortam_E | (hiç koşulmadı; yerine colab_kart.py) | 1b, AS-42 | A100 betimsel kart sınaması (§24.73): Hücre 1 dokuz dosyanın özeti, kart A100 değilse durur, `HASSASIYET` ('' varsayılan, 'highest' ise JAX_DEFAULT_MATMUL_PRECISION jax'tan önce), XLA_FLAGS deterministik, künye, üç sınama; Hücre 2 sınama günlüklerini denetler, A0B0 ölçümü (sonuclar/A0B0_A100[_highest]); Hücre 3 okuma (§24.64 F kuralı) ve karsilastir_kart.py ile T4 karşılaştırması. Veri üretmez; zincire girmez | Yardımcı | `90f3d85469f83eaf` |",
    'r17_10_notr.py':
        "| r17_10_notr.py | kod/ortam_E | 1b tanı | R17-10 denetimi (§24.42 A): Kademe 1 sonuclar3b/0_<s>.json'dan 1 M adımda ortalama |nötr|, [0,85; 3,4] kararı; kod özeti ön denetimi, npz birebirlik, İ/S betimsel. Standart kütüphane ve NumPy. Diskte özet\\3aralik (özet aynı); çıktı r17_10_sonuc.json `ddb3ada0464cba5b` | Tanı | `7650f9575c313732` |",
}
GERCEK_IKI_OZET = (
    "| o6_colab_C.ipynb | defterler | 1b aşama C | Aşama C'nin Colab defteri (L4; kayıt noktalı; çıktılar YZDeney/sonuclar/es). İki özet, içerik aynı; fark yalnızca dosya sonundaki satır sonu (D-011 m. 3; disk özeti 10 Aralık'ta yeniden hesaplandı). Diskteki eski sürümler: asamaC `6756dbf96da895c5`, surum7 `c5f471f36d4b9dc4`, surum8 `cd8f87b01c02c85c`, surum9 `925c5d292a3dd4c0` | Geliştirme | disk (özet\\surum10) `6f9745cc4242e29d`; proje ve depo `b8b235345837dfd0` |")


def not_yaz(klasor, no, durum, tarih="20 Aralık 2026", kalin=True):
    d = f"- **Durum:** {durum}." if kalin else f"- Durum: {durum} (denetmen, D-003, 3 Aralık 2026)"
    metin = (f"### N-{no:03d} ({tarih}, çalışma oturumu: konu)\n\n"
             f"- **Ne oldu:** bir şey. Durum satırına benzemeyen \"Durum\" sözcüğü.\n"
             f"- **Kayıt:** §24.100.\n{d}\n")
    (klasor / f"N-{no:03d}.md").write_text(metin, encoding="utf-8")


class OturumBasi(unittest.TestCase):
    def kur(self, boyut02=2871):
        self.td = tempfile.TemporaryDirectory()
        kok = Path(self.td.name)
        (kok / "02_GUNCEL_DURUM.md").write_bytes(b"x" * boyut02)
        n = kok / "belgeler" / "notlar"
        n.mkdir(parents=True)
        (n / "D-021.md").write_text("### D-021 (20 Aralık 2026, denetmen)\n", encoding="utf-8")
        (n / "D-002.md").write_text("### D-002\n", encoding="utf-8")
        return kok, n

    def tearDown(self):
        if hasattr(self, "td"):
            self.td.cleanup()

    def calistir(self, kok, bugun="2026-12-22"):
        cikti = io.StringIO()
        with contextlib.redirect_stdout(cikti):
            kod = ob.main(["--kok", str(kok), "--bugun", bugun])
        return kod, cikti.getvalue()

    def test_gecer_bir_bekleyen(self):
        kok, n = self.kur()
        not_yaz(n, 72, "işlendi (D-021)")
        not_yaz(n, 8, "işlendi", kalin=False)
        not_yaz(n, 73, "bekliyor")
        kod, c = self.calistir(kok)
        self.assertEqual(kod, 0)
        self.assertIn("Bekleyen not: 1 (N-073); işlenmiş: 2", c)
        self.assertIn("(2 gün)", c)
        self.assertIn("Son denetim kaydı: D-021", c)
        self.assertIn("önerisi: yok", c)

    def test_oneri_sayi(self):
        kok, n = self.kur()
        for no in (70, 71, 72):
            not_yaz(n, no, "bekliyor")
        kod, c = self.calistir(kok)
        self.assertEqual(kod, 0)
        self.assertIn("bekleyen 3 ≥ 3", c)

    def test_oneri_yas_sinir(self):
        kok, n = self.kur()
        not_yaz(n, 70, "bekliyor", tarih="15 Aralık 2026")
        kod, c = self.calistir(kok)  # 7 gün: sınırda, önerilmez
        self.assertIn("önerisi: yok", c)
        kod, c = self.calistir(kok, bugun="2026-12-23")  # 8 gün
        self.assertIn("en eski 8 gün > 7", c)

    def test_02_siniri(self):
        kok, n = self.kur(boyut02=3072)
        kod, _ = self.calistir(kok)
        self.assertEqual(kod, 0)
        (kok / "02_GUNCEL_DURUM.md").write_bytes(b"x" * 3073)
        kod, c = self.calistir(kok)
        self.assertEqual(kod, 1)
        self.assertIn("SINIR AŞILDI", c)

    def test_dur_durum_yok(self):
        kok, n = self.kur()
        (n / "N-074.md").write_text("### N-074 (22 Aralık 2026, x)\n- **Ne oldu:** y\n", encoding="utf-8")
        kod, c = self.calistir(kok)
        self.assertEqual(kod, 2)
        self.assertIn("Durum alanı yok", c)

    def test_dur_durum_taninmiyor(self):
        kok, n = self.kur()
        not_yaz(n, 74, "yarım")
        kod, c = self.calistir(kok)
        self.assertEqual(kod, 2)
        self.assertIn("tanınmıyor", c)

    def test_dur_tarih_okunamiyor(self):
        kok, n = self.kur()
        not_yaz(n, 74, "bekliyor", tarih="geçen salı")
        kod, c = self.calistir(kok)
        self.assertEqual(kod, 2)
        self.assertIn("tarihi okunamıyor", c)

    def test_islenmis_notta_tarih_gerekmez(self):
        kok, n = self.kur()
        not_yaz(n, 9, "işlendi", tarih="tarihsiz")
        kod, _ = self.calistir(kok)
        self.assertEqual(kod, 0)

    def test_dur_dosya_yok(self):
        kok, n = self.kur()
        (kok / "02_GUNCEL_DURUM.md").unlink()
        kod, c = self.calistir(kok)
        self.assertEqual(kod, 2)

    def test_dur_bugun_bozuk(self):
        kok, n = self.kur()
        kod, c = self.calistir(kok, bugun="22.12.2026")
        self.assertEqual(kod, 2)

    def test_salt_okur(self):
        kok, n = self.kur()
        not_yaz(n, 73, "bekliyor")
        once = {p: p.stat().st_mtime_ns for p in kok.rglob("*")}
        self.calistir(kok)
        sonra = {p: p.stat().st_mtime_ns for p in kok.rglob("*")}
        self.assertEqual(once, sonra)


class OzetDogrula(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.kok = Path(self.td.name)
        (self.kok / "kod" / "ortam_E").mkdir(parents=True)
        (self.kok / "kod" / "defterler").mkdir(parents=True)
        self.a = self.kok / "kod" / "ortam_E" / "kapi_okuma.py"
        self.a.write_bytes(b"print('a')\r\n")  # satır sonu baytları özete girer
        self.b = self.kok / "kod" / "defterler" / "o6_colab_tani.ipynb"
        self.b.write_bytes(b"{}")

    def tearDown(self):
        self.td.cleanup()

    @staticmethod
    def oz(p):
        return hashlib.sha256(p.read_bytes()).hexdigest()[:16]

    def liste(self, satirlar):
        metin = ("# Kod listesi\n\nÖzet: SHA-256, ilk 16 karakter.\n\n"
                 "| Dosya | Klasör | Grup | Görevi | Durum | SHA-256 (ilk 16) |\n|---|---|---|---|---|---|\n"
                 + "\n".join(satirlar) +
                 "\n\n| Dosya | İçerik |\n|---|---|\n| belgeler/zeka_modeli.md | Model (`d82151392b5218b3`) |\n")
        (self.kok / "KOD_LISTESI.md").write_text(metin, encoding="utf-8")

    def calistir(self):
        cikti = io.StringIO()
        with contextlib.redirect_stdout(cikti):
            kod = od.main(["--kok", str(self.kok)])
        return kod, cikti.getvalue()

    def test_gecer(self):
        self.liste([
            f"| kapi_okuma.py | kod/ortam_E | 1b | Kapı; | Yardımcı | `{self.oz(self.a)}` |",
            f"| o6_colab_tani.ipynb | defterler | 1b | Defter | Yardımcı | `{self.oz(self.b)}` (açıklama) |",
            "| colab_T2.py | kod/ortam_E | 1b | Yardımcı | Yardımcı | özet yok (yardımcı) |",
        ])
        kod, c = self.calistir()
        self.assertEqual(kod, 0, c)
        self.assertIn("aynı 2, farklı 0, diskte yok 0; özetsiz satır 1", c)
        self.assertIn("defterler/o6_colab_tani.ipynb → kod/defterler", c)
        self.assertIn("özetsiz kod/ortam_E/colab_T2.py", c)

    def test_durdurur_farkli(self):
        self.liste([f"| kapi_okuma.py | kod/ortam_E | 1b | Kapı | Yardımcı | `{'0' * 16}` |"])
        kod, c = self.calistir()
        self.assertEqual(kod, 1)
        self.assertIn("FARKLI", c)

    def test_satir_sonu_farki_yakalanir(self):
        beklenen = hashlib.sha256(b"print('a')\n").hexdigest()[:16]
        self.liste([f"| kapi_okuma.py | kod/ortam_E | 1b | Kapı | Yardımcı | `{beklenen}` |"])
        kod, _ = self.calistir()
        self.assertEqual(kod, 1)

    def test_durdurur_yok(self):
        self.liste([f"| olmayan.py | kod/ortam_E | 1b | x | Yardımcı | `{'a' * 16}` |"])
        kod, c = self.calistir()
        self.assertEqual(kod, 1)
        self.assertIn("YOK     kod/ortam_E/olmayan.py", c)

    def test_dur_liste_yok(self):
        kod, c = self.calistir()
        self.assertEqual(kod, 2)

    def test_dur_ozetli_satir_yok(self):
        self.liste(["| colab_T2.py | kod/ortam_E | 1b | x | Yardımcı | özet yok |"])
        kod, c = self.calistir()
        self.assertEqual(kod, 2)
        self.assertIn("özetli satır yok", c)

    def test_dur_celiski(self):
        o = self.oz(self.a)
        self.liste([f"| kapi_okuma.py | kod/ortam_E | 1b | x | Yardımcı | `{o}` |",
                    f"| kapi_okuma.py | kod/ortam_E | 1b | x | Yardımcı | `{'b' * 16}` |"])
        kod, c = self.calistir()
        self.assertEqual(kod, 2)
        self.assertIn("çelişki", c)

    def test_belge_tablosu_sayilmaz(self):
        self.liste([f"| kapi_okuma.py | kod/ortam_E | 1b | x | Yardımcı | `{self.oz(self.a)}` |"])
        kod, c = self.calistir()
        self.assertIn("1 özetli satır", c)

    def test_dur_alti_sutun_olmayan_gercek_satirlar(self):
        iyi = f"| kapi_okuma.py | kod/ortam_E | 1b | x | Yardımcı | `{self.oz(self.a)}` |"
        for ad, satir in GERCEK_UC.items():
            with self.subTest(ad):
                self.liste([iyi, satir])
                kod, c = self.calistir()
                self.assertEqual(kod, 2, c)
                self.assertIn(f"({ad}): 7 sütun, beklenen 6" if ad != "r17_10_notr.py"
                              else f"({ad}): 8 sütun, beklenen 6", c)
        self.liste([iyi] + list(GERCEK_UC.values()))  # hepsi tek iletide
        kod, c = self.calistir()
        self.assertEqual(kod, 2)
        self.assertTrue(all(ad in c for ad in GERCEK_UC), c)

    def test_gecer_gercek_satirlar_duzeltilince(self):
        duz = {"olcum_A0B0_T4.py": ("bağlar | Künyede", "bağlar. Künyede"),
               "colab_A100.py": ("| (hiç koşulmadı; yerine colab_kart.py) | 1b, AS-42 | A100",
                                 "| 1b, AS-42 | (hiç koşulmadı; yerine colab_kart.py) A100"),
               "r17_10_notr.py": ("ortalama |nötr|", "ortalama mutlak nötr")}
        satirlar = []
        for ad, satir in GERCEK_UC.items():
            p = self.kok / "kod" / "ortam_E" / ad
            p.write_bytes(ad.encode())
            eski, yeni = duz[ad]
            self.assertEqual(satir.count(eski), 1)
            satir = satir.replace(eski, yeni)
            son = od.OZET_RE.findall(satir)[-1]
            satirlar.append(satir.replace(son, self.oz(p)))
        self.liste(satirlar)
        kod, c = self.calistir()
        self.assertEqual(kod, 0, c)
        self.assertIn("aynı 3, farklı 0, diskte yok 0; özetsiz satır 0", c)

    def test_dur_eksik_sutun_ve_adsiz(self):
        iyi = f"| kapi_okuma.py | kod/ortam_E | 1b | x | Yardımcı | `{self.oz(self.a)}` |"
        self.liste([iyi, f"| a.py | kod/ortam_E | 1b | Yardımcı | `{'a' * 16}` |"])
        kod, c = self.calistir()
        self.assertEqual(kod, 2)
        self.assertIn("(a.py): 5 sütun", c)
        self.liste([iyi, f"|  | kod/ortam_E | 1b | x | Yardımcı | `{'a' * 16}` |"])
        self.assertEqual(self.calistir()[0], 2)

    def test_dur_ozet_hucrenin_basinda_degil(self):
        iyi = f"| kapi_okuma.py | kod/ortam_E | 1b | x | Yardımcı | `{self.oz(self.a)}` |"
        self.liste([iyi, GERCEK_IKI_OZET])
        kod, c = self.calistir()
        self.assertEqual(kod, 2)
        self.assertIn("(o6_colab_C.ipynb): özet son sütunun başında değil", c)

    def test_dur_tablo_disinda_kod_satiri(self):
        iyi = f"| kapi_okuma.py | kod/ortam_E | 1b | x | Yardımcı | `{self.oz(self.a)}` |"
        self.liste([iyi, "", iyi.replace("kapi_okuma", "ayri")])  # boş satır tabloyu böler
        kod, c = self.calistir()
        self.assertEqual(kod, 2)
        self.assertIn("(ayri.py): kod satırı kod tablosunun dışında", c)

    def test_dur_baslik_yok(self):
        (self.kok / "KOD_LISTESI.md").write_text("# Kod listesi\n\n| Dosya | İçerik |\n|---|---|\n| a.md | x |\n",
                                                  encoding="utf-8")
        kod, c = self.calistir()
        self.assertEqual(kod, 2)
        self.assertIn("başlığı yok", c)

    def test_salt_okur(self):
        self.liste([f"| kapi_okuma.py | kod/ortam_E | 1b | x | Yardımcı | `{self.oz(self.a)}` |"])
        once = {p: p.stat().st_mtime_ns for p in self.kok.rglob("*")}
        self.calistir()
        sonra = {p: p.stat().st_mtime_ns for p in self.kok.rglob("*")}
        self.assertEqual(once, sonra)


if __name__ == "__main__":
    unittest.main(verbosity=1)
