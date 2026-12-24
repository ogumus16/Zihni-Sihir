"""
Okuyucuların kapı kaydı şartı (§24.95 B, D-020 m. 6 ve Ek m. 2, D-021 m. 1.8 ve Ek m. 1). Sürüm 2, 24 Aralık 2026: yalnızca
kapi_J4.py sürüm 2'nin özeti (§24.125; sürüm 1 `024f9bc3c24a8b99`, 20 Aralık, Drive kod/tani'de kalır: okuma_T3 s2 onun özetini ister).
Yardımcı; birincil veri üretmez, jax gerektirmez. okuma_T3.py sürüm 2 ve acma_T2.py sürüm 4 bunu özetini denetleyerek içe
aktarır (kural tek yerde); colab_tani Hücre T1c eklenti_kaydi'nı T1 için kullanır (tani_T1 değişmez). kapi_J4.py'yi
özetini denetleyerek yalnızca okur (kapi_kayitlari, ZORUNLU_KAPI, BEKLENEN_HEDEF); değiştirmez.

denetim(cikti, baslamalar, hedef, eklenti_klasoru, jax_beklenen=None): tutmazsa Dur (bütünlük, §24.81 E; karar dalı değil).
  baslamalar: ölçüm çağrılarının başlamaları, her biri dict(utc, kucuk, jax, kaynak). T3: t3_lam*.json künyesindeki
  baslama_utc (çağrı başına tek; aynı utc'li dosyalar bir başlamadır). T2 × 'kopya': parcalar.json'daki her parça.
  Şartlar (veriden önce):
  0. <cikti>/j4_kapi.json var ve her kaydı kapi_J4.ZORUNLU_KAPI alanlarını taşıyor; kayıtlar utc'ye göre sıralı.
  1. Her kaydın hedefi `hedef`, hedef özeti kapi_J4.BEKLENEN_HEDEF[hedef]; bütün kayıtlarda tek J0 (kimlik); J0'ın X'i
     sonuç künyesindeki jax'la (ve verilirse jax_beklenen ile) aynı.
  2. Pencere: kaydın utc'si ≤ başlama ≤ bitis_utc; bitiş yoksa bir sonraki kaydın utc'sinden önce, son kayıtsa sınırsız.
     Pencereler örtüşmez (bitis_utc > sonraki utc DUR). Her başlama bir kaydın penceresinde (§24.95 B).
  3. Bire bir (D-020 Ek m. 2 (1)): bir kaydın penceresinde en çok bir başlama.
  4. Son kayıt bitişli (m. 2 (2)): başlaması olan son kayıttan sonra (kendisi dahil) bitis_utc'li bir kayıt var; kopan
     oturumdan sonra kapıdan bir kapanış çağrısı (hedef var olan işi atlar).
  5. Çıkış kodu (m. 2 (3)): başlaması olan bitişli kayıtta cikis 0; başlaması olan bitişsiz (kopan) kayıtta, ondan sonraki
     ilk bitişli kaydın cikis'i 0. Başlaması olmayan kayıtların çıkış kodu okumayı etkilemez.
  6. kucuk (m. 2 (4)): başlamanın kaydının kucuk'u sonuç künyesininkiyle aynı.
  7. Eklenti (D-021 Ek m. 1): her kapı kaydı için eklenti_kaydi(…, kaydın oturumu, kaydın utc'si, kaydın J0'ı, kucuk)
     geçmeli.
  Döner: okuma dosyasına yazılacak özet (kayıt sayısı, eşleşme, eklenti kayıtları, J0).
eklenti_kaydi(klasor, oturum, sinir, j0, kucuk): <klasor>/eklenti_*.json (eklenti_denetimi.py) içinde bu oturumun sinir'den
  önce yazılmış (utc ≤ sinir) son kaydı `gecti` olmalı; J0 kimliği ve X'i j0'ınki, kucuk aynı; zorunlu alanlar
  (eklenti_denetimi.ZORUNLU ile aynı liste) var ve geçen kayıtta bilinmeyen (None) değer yok. Hiç kayıt yoksa DUR.
  Bir oturumda DUR'dan sonra (Hücre K'nın bir kez yeniden koşusu) gecti olabilir: son kayıt sayılır (§24.98 C).
Sınırlılık: başlama ↔ kapı kaydı bağı zamana dayanır (sonuç dosyaları oturum kimliği taşımaz; §24.95 B); kasıtlı atlatmayı
  görünür kılar, tam kapatmaz.
"""
import datetime, glob, hashlib, json, os, sys

SURUM = 2
BEKLENEN = {'kapi_J4.py': '2901e4bf64862a26'}                          # KOD_LISTESI.md (§24.94)
ZORUNLU_EKLENTI = ('j0', 'eklentiler', 'surumler', 'backend', 'platform_version', 'device_kind', 'oturum', 'kucuk',
                   'sonuc', 'ileti', 'kod', 'utc', 'surum')            # eklenti_denetimi.ZORUNLU (sınamada denetlenir)
_BURA = os.path.dirname(os.path.abspath(__file__))


class Dur(Exception):
    pass


def ozet(yol):
    with open(yol, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()[:16]


def _z(x):
    try:
        return datetime.datetime.fromisoformat(x)
    except (TypeError, ValueError):
        raise Dur(f'zaman çözülemedi: {x!r}')


def kapi_yukle():
    for f, h in BEKLENEN.items():
        y = os.path.join(_BURA, f)
        if not os.path.exists(y) or ozet(y) != h:
            raise Dur(f'{f} özeti {ozet(y) if os.path.exists(y) else "YOK"}, beklenen {h}')
    if _BURA not in sys.path:
        sys.path.insert(0, _BURA)
    import kapi_J4
    return kapi_J4


def eklenti_kaydi(klasor, oturum, sinir, j0, kucuk):
    """Döner: dict(dosya, ozet, utc). Tutmazsa Dur."""
    if not klasor or not os.path.isdir(klasor):
        raise Dur(f'eklenti kayıt klasörü yok: {klasor!r} (eklenti_denetimi.py; D-021 Ek m. 1)')
    if not oturum:
        raise Dur('kapı kaydının oturumu yok: eklenti kaydına bağlanamaz')
    uygun = []
    for f in sorted(glob.glob(os.path.join(klasor, 'eklenti_*.json'))):
        try:
            with open(f) as h:
                d = json.load(h)
        except (OSError, ValueError) as e:
            raise Dur(f'{os.path.basename(f)} okunamıyor: {e}')
        eksik = [a for a in ZORUNLU_EKLENTI if a not in d]
        if eksik:
            raise Dur(f'{os.path.basename(f)}: zorunlu alan eksik {eksik}')
        if d['oturum'] == oturum and _z(d['utc']) <= _z(sinir):
            uygun.append((_z(d['utc']), os.path.basename(f), f, d))
    if not uygun:
        raise Dur(f'oturum {oturum}: {sinir} öncesinde eklenti kaydı yok (tek eklentili oturum gösterilemiyor; D-021 Ek m. 1)')
    _, ad, f, d = max(uygun)
    if d['sonuc'] != 'gecti':
        raise Dur(f"oturum {oturum}: son eklenti kaydı {ad} {d['sonuc']!r}: {str(d.get('ileti'))[:200]} (D-021 Ek m. 1)")
    bos = [a for a in ZORUNLU_EKLENTI if d[a] is None]
    if bos:
        raise Dur(f'{ad}: bilinmeyen değer {bos} (A2)')
    j = d['j0'] or {}
    if j.get('kimlik') != j0.get('kimlik') or j.get('X') != j0.get('X'):
        raise Dur(f"{ad}: J0 {j.get('kimlik')} / X {j.get('X')}, kapı kaydının {j0.get('kimlik')} / {j0.get('X')}")
    if bool(d['kucuk']) != bool(kucuk):
        raise Dur(f"{ad}: kucuk={d['kucuk']} (kapı kaydı {bool(kucuk)})")
    return dict(dosya=ad, ozet=ozet(f), utc=d['utc'])


def denetim(cikti, baslamalar, hedef, eklenti, jax_beklenen=None):
    KJ = kapi_yukle()
    if hedef not in KJ.BEKLENEN_HEDEF:
        raise Dur(f'hedef {hedef!r} bilinmiyor')
    if not os.path.exists(os.path.join(cikti, KJ.KAPI_DOSYASI)):
        raise Dur(f'{KJ.KAPI_DOSYASI} yok: ölçüm kapıdan geçmemiş (kapi_J4.py önden kapı; §24.94, §24.95 B)')
    try:
        L = KJ.kapi_kayitlari(cikti)
    except KJ.Dur as e:
        raise Dur(str(e))
    if not L:
        raise Dur(f'{KJ.KAPI_DOSYASI} boş')
    zt = [_z(d['utc']) for d in L]
    if any(b < a for a, b in zip(zt, zt[1:])):
        raise Dur(f'{KJ.KAPI_DOSYASI}: kayıtlar zamana göre sıralı değil')
    kim = {d['j0'].get('kimlik') for d in L}
    if len(kim) != 1:
        raise Dur(f'{KJ.KAPI_DOSYASI}: kayıtlarda birden çok J0 {sorted(map(str, kim))} (§24.90)')
    for i, d in enumerate(L):
        if d['hedef'] != hedef or d['hedef_ozet'] != KJ.BEKLENEN_HEDEF[hedef]:
            raise Dur(f"{KJ.KAPI_DOSYASI}[{i}]: hedef {d['hedef']} / {d['hedef_ozet']} (beklenen {hedef} / "
                      f"{KJ.BEKLENEN_HEDEF[hedef]})")
        if jax_beklenen is not None and d['j0'].get('X') != jax_beklenen:
            raise Dur(f"{KJ.KAPI_DOSYASI}[{i}]: J0'ın X'i {d['j0'].get('X')!r}, beklenen jax {jax_beklenen!r}")
        if 'bitis_utc' in d:
            if 'cikis' not in d:
                raise Dur(f'{KJ.KAPI_DOSYASI}[{i}]: bitis_utc var, cikis yok')
            if _z(d['bitis_utc']) < zt[i] or (i + 1 < len(L) and _z(d['bitis_utc']) > zt[i + 1]):
                raise Dur(f"{KJ.KAPI_DOSYASI}[{i}]: bitiş {d['bitis_utc']} pencere dışında (örtüşen kayıtlar)")
    # başlamalar (aynı utc'li dosyalar bir çağrı)
    gruplar = {}
    for b in baslamalar:
        for a in ('utc', 'kucuk', 'jax', 'kaynak'):
            if a not in b or (a != 'kucuk' and b[a] is None):
                raise Dur(f"başlama {b.get('kaynak')!r}: {a} yok")
        g = gruplar.setdefault(b['utc'], dict(utc=b['utc'], kucuk=bool(b['kucuk']), jax=b['jax'], kaynaklar=[]))
        if g['kucuk'] != bool(b['kucuk']) or g['jax'] != b['jax']:
            raise Dur(f"aynı başlama ({b['utc']}) iki farklı künyeyle (kucuk/jax)")
        g['kaynaklar'].append(b['kaynak'])
    if not gruplar:
        raise Dur('okunacak başlama yok')

    def pencerede(i, t):
        if t < zt[i]:
            return False
        if 'bitis_utc' in L[i]:
            return t <= _z(L[i]['bitis_utc'])
        return i + 1 == len(L) or t < zt[i + 1]
    esl = {}
    for u, g in sorted(gruplar.items(), key=lambda kv: _z(kv[0])):
        t = _z(u); ii = [i for i in range(len(L)) if pencerede(i, t)]
        if len(ii) != 1:
            raise Dur(f"başlama {u} ({g['kaynaklar']}) hiçbir kapı kaydının penceresinde değil: kapısız çağrı (§24.95 B)")
        i = ii[0]
        if i in esl:
            raise Dur(f"{KJ.KAPI_DOSYASI}[{i}] penceresinde iki başlama ({esl[i]['utc']}, {u}): bire bir değil "
                      f"(D-020 Ek m. 2 (1))")
        if bool(L[i]['kucuk']) != g['kucuk']:
            raise Dur(f"{KJ.KAPI_DOSYASI}[{i}]: kucuk={L[i]['kucuk']}, sonuç künyesi {g['kucuk']} (D-020 Ek m. 2 (4))")
        if L[i]['j0'].get('X') != g['jax']:
            raise Dur(f"{KJ.KAPI_DOSYASI}[{i}]: J0'ın X'i {L[i]['j0'].get('X')!r}, sonuç künyesinin jax'ı {g['jax']!r}")
        esl[i] = g
    son = max(esl)
    bitisli = [j for j in range(son, len(L)) if 'bitis_utc' in L[j]]
    if not bitisli:
        raise Dur(f'{KJ.KAPI_DOSYASI}: başlaması olan son kayıttan ([{son}]) sonra bitişli kayıt yok; kopan oturumdan sonra '
                  f'kapıdan kapanış çağrısı gerekli (D-020 Ek m. 2 (2))')
    for i in sorted(esl):
        j = i if 'bitis_utc' in L[i] else next(j for j in range(i + 1, len(L)) if 'bitis_utc' in L[j])
        if L[j]['cikis'] != 0:
            raise Dur(f"{KJ.KAPI_DOSYASI}[{i}] (başlama {esl[i]['utc']}): çıkış kodu {L[j]['cikis']} "
                      + ('' if j == i else f'(kopan kayıt; sonraki bitişli kayıt [{j}]) ') + '(D-020 Ek m. 2 (3))')
    ek = []
    for i, d in enumerate(L):
        try:
            x = eklenti_kaydi(eklenti, d['oturum'], d['utc'], d['j0'], d['kucuk'])
        except Dur as e:
            raise Dur(f'{KJ.KAPI_DOSYASI}[{i}]: {e}')
        ek.append(dict(kayit=i, **x))
    return dict(kural='§24.95 B, D-020 Ek m. 2, D-021 Ek m. 1', surum=SURUM, kayit_sayisi=len(L),
                j0=dict(klasor=L[0]['j0'].get('klasor'), kimlik=L[0]['j0'].get('kimlik'), X=L[0]['j0'].get('X')),
                eslesme=[dict(kayit=i, baslama=g['utc'], kaynaklar=g['kaynaklar'], oturum=L[i]['oturum']) for i, g in sorted(esl.items())],
                eklenti=ek, kapi_ozeti=ozet(os.path.join(cikti, KJ.KAPI_DOSYASI)),
                kod={'kapi_okuma.py': ozet(os.path.abspath(__file__)), **BEKLENEN})
