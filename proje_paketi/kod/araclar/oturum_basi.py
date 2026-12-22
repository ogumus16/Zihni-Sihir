#!/usr/bin/env python3
"""oturum_basi.py, sürüm 1 (salt okur; hiçbir dosya yazmaz).

Oturum başının mekanik sayımları (talimat "Oturum başı" (3), "Oturum sonu" 3 KB):
  - 02_GUNCEL_DURUM.md boyutu (sınır 3072 bayt),
  - belgeler/notlar/ altındaki N-NNN.md notlarının Durum alanı (bekliyor / işlendi),
  - bekleyen notların sayısı ve en eskisinin yaşı (başlıktaki tarih),
  - en son D-NNN kaydı,
  - denetmen oturumu önerisi: bekleyen ≥ 3 ya da en eski > 7 gün.

Kullanım:  python3 oturum_basi.py --kok <proje_paketi klasörü> [--bugun YYYY-MM-DD]

Çıkış kodları (veriden önce yazıldı):
  0  sayım tamam, 02 sınırın içinde
  1  sayım tamam, 02 3072 baytı aşıyor
  2  DUR: dosya ya da klasör yok; bir N notunda Durum alanı yok ya da tanınmıyor;
     bekleyen bir notun başlık tarihi okunamıyor; --bugun biçimi bozuk.
Döngü yok; yeniden deneme yok. DUR'da rapor yazılır, sayım sonucu verilmez.

Bilinen sınır: dayanak_agi_notlar.md'deki N-001…N-006 sayılmaz (hepsi D-002'de işlendi).
"""
import argparse
import datetime as dt
import re
import sys
from pathlib import Path

SURUM = 1
SINIR_02 = 3072
ESIK_SAYI = 3
ESIK_GUN = 7

AYLAR = {"ocak": 1, "şubat": 2, "mart": 3, "nisan": 4, "mayıs": 5, "haziran": 6,
         "temmuz": 7, "ağustos": 8, "eylül": 9, "ekim": 10, "kasım": 11, "aralık": 12}

DURUM_RE = re.compile(r"^\s*-\s*(?:\*\*)?Durum:(?:\*\*)?\s*(bekliyor|işlendi)\b", re.M)
DURUM_HAM_RE = re.compile(r"^\s*-\s*(?:\*\*)?Durum:", re.M)
TARIH_RE = re.compile(r"^###\s+N-\d{3}\s+\((\d{1,2})\s+(\w+)\s+(\d{4})", re.M)
NOT_AD_RE = re.compile(r"^N-(\d{3})\.md$")
DEN_AD_RE = re.compile(r"^D-(\d{3})\.md$")


class Dur(Exception):
    pass


def not_oku(yol: Path):
    metin = yol.read_text(encoding="utf-8")
    hamlar = DURUM_HAM_RE.findall(metin)
    durumlar = DURUM_RE.findall(metin)
    if not hamlar:
        raise Dur(f"{yol.name}: Durum alanı yok")
    if len(durumlar) != len(hamlar):
        raise Dur(f"{yol.name}: Durum alanı tanınmıyor (bekliyor / işlendi değil)")
    if len(set(durumlar)) != 1:
        raise Dur(f"{yol.name}: birden çok, çelişen Durum alanı")
    durum = durumlar[0]
    tarih = None
    m = TARIH_RE.search(metin)
    if m:
        ay = AYLAR.get(m.group(2).lower())
        if ay:
            try:
                tarih = dt.date(int(m.group(3)), ay, int(m.group(1)))
            except ValueError:
                tarih = None
    if durum == "bekliyor" and tarih is None:
        raise Dur(f"{yol.name}: bekleyen notun başlık tarihi okunamıyor")
    return durum, tarih


def say(kok: Path, bugun: dt.date):
    g02 = kok / "02_GUNCEL_DURUM.md"
    notlar = kok / "belgeler" / "notlar"
    if not g02.is_file():
        raise Dur(f"yok: {g02}")
    if not notlar.is_dir():
        raise Dur(f"yok: {notlar}")
    boyut = g02.stat().st_size
    bekleyen, islenen, denetimler = [], 0, []
    for yol in sorted(notlar.iterdir()):
        if NOT_AD_RE.match(yol.name):
            durum, tarih = not_oku(yol)
            if durum == "bekliyor":
                bekleyen.append((yol.stem, tarih))
            else:
                islenen += 1
        elif DEN_AD_RE.match(yol.name):
            denetimler.append(yol.stem)
    en_eski = min(bekleyen, key=lambda x: x[1]) if bekleyen else None
    yas = (bugun - en_eski[1]).days if en_eski else None
    gerekce = []
    if len(bekleyen) >= ESIK_SAYI:
        gerekce.append(f"bekleyen {len(bekleyen)} ≥ {ESIK_SAYI}")
    if yas is not None and yas > ESIK_GUN:
        gerekce.append(f"en eski {yas} gün > {ESIK_GUN}")
    return {
        "boyut_02": boyut,
        "bekleyen": bekleyen,
        "islenen": islenen,
        "son_denetim": denetimler[-1] if denetimler else None,
        "en_eski": en_eski,
        "yas": yas,
        "oneri": gerekce,
    }


def rapor(s, bugun):
    satir = [f"oturum_basi s{SURUM} ({bugun.isoformat()})"]
    durum02 = "tamam" if s["boyut_02"] <= SINIR_02 else "SINIR AŞILDI"
    satir.append(f"02_GUNCEL_DURUM.md: {s['boyut_02']} / {SINIR_02} bayt ({durum02})")
    adlar = ", ".join(a for a, _ in s["bekleyen"]) or "yok"
    satir.append(f"Bekleyen not: {len(s['bekleyen'])} ({adlar}); işlenmiş: {s['islenen']}")
    if s["en_eski"]:
        satir.append(f"En eski bekleyen: {s['en_eski'][0]}, {s['en_eski'][1].isoformat()} ({s['yas']} gün)")
    satir.append(f"Son denetim kaydı: {s['son_denetim'] or 'yok'}")
    if s["oneri"]:
        satir.append("Denetmen oturumu önerilir: " + "; ".join(s["oneri"]))
    else:
        satir.append("Denetmen oturumu önerisi: yok")
    return "\n".join(satir)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--kok", required=True, help="proje_paketi klasörü")
    ap.add_argument("--bugun", help="YYYY-MM-DD (varsayılan: sistem saati)")
    a = ap.parse_args(argv)
    try:
        if a.bugun:
            try:
                bugun = dt.date.fromisoformat(a.bugun)
            except ValueError:
                raise Dur(f"--bugun biçimi bozuk: {a.bugun}")
        else:
            bugun = dt.date.today()
        s = say(Path(a.kok), bugun)
    except Dur as e:
        print(f"DUR: {e}")
        return 2
    print(rapor(s, bugun))
    return 0 if s["boyut_02"] <= SINIR_02 else 1


if __name__ == "__main__":
    sys.exit(main())
