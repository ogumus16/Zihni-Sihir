#!/usr/bin/env python3
"""ozet_dogrula.py, sürüm 2 (salt okur; hiçbir dosya yazmaz).

KOD_LISTESI.md'deki güncel özetleri (tablonun son sütunundaki ilk `16 hex`) diskteki
dosyaların SHA-256'sının ilk 16 karakteriyle karşılaştırır. Denetmenin "Kod özetleri
KOD_LISTESI.md ile karşılaştırılır (bilgisayar bağlıysa diskte SHA-256 hesaplanır)"
adımının mekanik kısmı.

Satır biçimi: | Dosya | Klasör | Grup | Görevi | Durum | SHA-256 (ilk 16) |
Kod tablosu bu başlık satırıyla başlar, `|` ile başlamayan ilk satırda biter. Tablonun her
satırı 6 sütun olmalıdır; değilse satır atlanmaz, DUR (sürüm 2; D-022 m. 6, §24.102 D).
Sürüm 1 (`5afecb47af8530ce`) hücresinde fazladan `|` olan üç satırı sessizce atlıyordu.
Yol çözümü: önce <kök>/<Klasör>/<Dosya>; yoksa <kök>/kod/<Klasör>/<Dosya>
("defterler" satırları için; hangisi kullanıldıysa raporda yazılır).

Kullanım:  python3 ozet_dogrula.py --kok <proje_paketi klasörü> [--liste KOD_LISTESI.md]

Çıkış kodları (veriden önce yazıldı):
  0  okunan her satırın dosyası diskte ve özeti aynı
  1  en az bir satırda özet farklı ya da dosya diskte yok
  2  DUR: KOD_LISTESI.md yok, kod tablosunun başlığı yok ya da okunur özetli satır yok; aynı
     yol iki kez, farklı özetle (listede çelişki); kod tablosunda 6 sütun olmayan ya da
     dosya adı boş satır; tablonun dışında kalmış kod satırı (ilk hücre .py, .ipynb, .sh);
     son sütunda özet var ama hücrenin başında değil (hangisinin güncel olduğu okunamaz).
     Okunamayan satırların hepsi tek iletide yazılır; o koşuda karşılaştırma yapılmaz.
Döngü yok; yeniden deneme yok. Özetsiz satırlar (6 sütunlu, son sütunda hiç 16 hex yok)
sayılır ve adıyla raporlanır; durdurmaz.
"""
import argparse
import hashlib
import re
import sys
from pathlib import Path

SURUM = 2
BASLIK = ["Dosya", "Klasör", "Grup", "Görevi", "Durum", "SHA-256 (ilk 16)"]
KOD_ADI = re.compile(r"[^\s|/]+\.(py|ipynb|sh)")
OZET_RE = re.compile(r"`([0-9a-f]{16})`")


class Dur(Exception):
    pass


def satirlar(liste: Path):
    if not liste.is_file():
        raise Dur(f"yok: {liste}")
    ozetli, ozetsiz, okunmayan = [], [], []
    tabloda = baslik_var = False
    for no, satir in enumerate(liste.read_text(encoding="utf-8").splitlines(), 1):
        if not satir.lstrip().startswith("|"):
            tabloda = False
            continue
        hucre = [h.strip() for h in satir.strip().removeprefix("|").removesuffix("|").split("|")]
        if hucre == BASLIK:
            tabloda = baslik_var = True
            continue
        if not tabloda:
            if KOD_ADI.fullmatch(hucre[0]):
                okunmayan.append(f"satır {no} ({hucre[0]}): kod satırı kod tablosunun dışında")
            continue
        if all(h and set(h) <= set("-:") for h in hucre):
            continue
        if len(hucre) != 6 or not hucre[0]:
            okunmayan.append(f"satır {no} ({hucre[0] or 'adsız'}): {len(hucre)} sütun, beklenen 6")
            continue
        m = OZET_RE.match(hucre[5])
        if m:
            ozetli.append((hucre[0], hucre[1], m.group(1)))
        elif OZET_RE.search(hucre[5]):
            okunmayan.append(f"satır {no} ({hucre[0]}): özet son sütunun başında değil")
        else:
            ozetsiz.append(f"{hucre[1]}/{hucre[0]}")
    if not baslik_var:
        raise Dur("kod tablosunun başlığı yok")
    if okunmayan:
        raise Dur("okunamayan satır: " + "; ".join(okunmayan))
    if not ozetli:
        raise Dur("okunur özetli satır yok")
    gorulen = {}
    for dosya, klasor, ozet in ozetli:
        anahtar = f"{klasor}/{dosya}"
        if anahtar in gorulen and gorulen[anahtar] != ozet:
            raise Dur(f"listede çelişki: {anahtar} iki farklı özetle")
        gorulen[anahtar] = ozet
    return ozetli, ozetsiz


def ozet16(yol: Path):
    h = hashlib.sha256()
    with yol.open("rb") as f:
        for parca in iter(lambda: f.read(1 << 20), b""):
            h.update(parca)
    return h.hexdigest()[:16]


def dogrula(kok: Path, liste: Path):
    ozetli, ozetsiz = satirlar(liste)
    ayni, farkli, yok, dolayli = [], [], [], []
    for dosya, klasor, beklenen in ozetli:
        aday = [kok / klasor / dosya, kok / "kod" / klasor / dosya]
        yol = next((p for p in aday if p.is_file()), None)
        ad = f"{klasor}/{dosya}"
        if yol is None:
            yok.append(ad)
            continue
        if yol == aday[1]:
            dolayli.append(f"{ad} → kod/{klasor}/{dosya}")
        gercek = ozet16(yol)
        (ayni if gercek == beklenen else farkli).append((ad, beklenen, gercek))
    return ayni, farkli, yok, ozetsiz, dolayli


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--kok", required=True)
    ap.add_argument("--liste", help="varsayılan: <kök>/KOD_LISTESI.md")
    a = ap.parse_args(argv)
    kok = Path(a.kok)
    liste = Path(a.liste) if a.liste else kok / "KOD_LISTESI.md"
    try:
        ayni, farkli, yok, ozetsiz, dolayli = dogrula(kok, liste)
    except Dur as e:
        print(f"DUR: {e}")
        return 2
    toplam = len(ayni) + len(farkli) + len(yok)
    print(f"ozet_dogrula s{SURUM}: {toplam} özetli satır; aynı {len(ayni)}, farklı {len(farkli)}, "
          f"diskte yok {len(yok)}; özetsiz satır {len(ozetsiz)}")
    for ad, b, g in farkli:
        print(f"  FARKLI  {ad}: liste {b}, disk {g}")
    for ad in yok:
        print(f"  YOK     {ad}")
    for ad in dolayli:
        print(f"  yol     {ad}")
    for ad in ozetsiz:
        print(f"  özetsiz {ad}")
    if ayni:
        birlesik = hashlib.sha256("\n".join(f"{a} {g}" for a, _, g in sorted(ayni)).encode()).hexdigest()[:16]
        print(f"Aynı satırların birleşik özeti: {birlesik}")
    return 0 if not farkli and not yok else 1


if __name__ == "__main__":
    sys.exit(main())
