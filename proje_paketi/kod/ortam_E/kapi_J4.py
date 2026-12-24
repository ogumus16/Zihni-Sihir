"""
Oturum kapısı J4 (§24.94; §24.93 F bağ (1), kullanıcı kararı 16 Aralık 2026 15:41). Sürüm 2, 24 Aralık 2026 (§24.122 E 5, §24.125; sürüm 1
`674425f66380fa5c` Drive kod/tani'de kalır: tani_T1 ve j3_denetimi onun özetini ister). Yardımcı; birincil veri üretmez.

Sürüm 2: o6_istila.py sürüm 5'in özeti; hedef o6_istila.py iken bu oturumun J2 izleri de aynı o6_istila.py ve motorla yazılmış olmalı
(kod değişirse iz baştan; §24.122 Ek). Öbür kurallar aynı.

Ne yapar: bir ölçüm oturumunun J ortam sınamasından geçtiğini, ölçümden ÖNCE ve kodda denetler (Hücre B'nin assert'i
aşılsa da). Kural tani_T1 sürüm 7'nin ayrım oturumu denetimiyle (§24.92, §24.93) aynıdır ve oradan buraya taşındı:
  * J0 kaydı (liste.json) okunur; X'i bu oturumun jax'ı olmalı (--kucuk dışında);
  * J kayıt klasöründe (<jkok>/<J0 klasörü>/) bu oturumun boot_id'siyle geçmiş, bu J0'ın ve bu jax'ın bir J1 kaydı;
  * bu oturumun J2 izi (güncel turda), J0 kimliği bu J0'ınki ve kucuk alanı bu çağrınınki;
  * j4_denetimi: bu oturumun son J4 kaydı `gecti`, turu güncel tur (j3_bastan.json varsa 2), kucuk aynı, bu oturumun
    güncel turdaki bütün J2 izlerini ad ve özetle kapsıyor, kapsadığı izler değişmemiş (ortam_J sürüm 5 ile aynı kural).
Tutmazsa bütünlük DUR'u (§24.81 E; karar dalı değil): ölçüm başlamaz, yeniden deneme yok. Operatör Hücre K ve B'yi
(J1, J2, J4) geçen bir oturumda yeniden çağırır; sınır J1'inki (§24.81 C (i): arka arkaya en çok 3 yeni çalışma zamanı).
J4 "İZ DEĞİŞTİ" verdiyse yol §24.81 C'dir; bu kapı o yoldan önce ölçüme izin vermez.

Kullanım
  * Modül: tani_T1.py sürüm 8 (olc ve ayrım) oturum_kapisi'nı ve j4_denetimi'ni buradan alır.
  * Komut (önden kapı; tani_T3.py ve o6_istila.py DEĞİŞTİRİLMEDEN):
      python kapi_J4.py --j0 <liste.json> --jkok <J kök> -- tani_T3.py --asama olc ... --cikti <K>
      python kapi_J4.py --j0 <liste.json> --jkok <J kök> -- o6_istila.py --asama kos --nakil kopya ... --cikti <K>
    Hedef betiğin özeti BEKLENEN_HEDEF ile aynı olmalı. Kapı geçerse <K>/j4_kapi.json'a (liste; üzerine yazılmaz, eklenir)
    bu çağrının kaydı yazılır (oturum, J0, J1, J2 izleri, J4 kaydı, hedef ve özeti, argv, kucuk, utc), sonra hedef aynı
    yorumlayıcıyla alt süreçte, aynı argümanlarla koşar; çıkışı ve çıkış kodu aynen geçer; kayda bitiş zamanı ve çıkış kodu
    eklenir. Bütünlük: <K> boş değilse j4_kapi.json olmalı (kapısız ölçülmüş dosya DUR); kayıtların J0'ı karışık olamaz.
    Hedef --hiz ve --asama ayir ile kapıdan geçirilmez (veri değil; doğrudan çağrılır).
    Neden önden kapı: o6_istila.py'nin her JSON'u kendi kod özetini taşır ve J2'nin istila_kopya izi bu özeti içerir; dosya
    değişirse J3 süren bir J0'da J4 "İZ DEĞİŞTİ" verir. tani_T3.py'nin özeti okuma_T3.py'de, o6_istila.py'ninki
    acma_T2.py'de kilitli. İkisi de değiştirilmedi (§24.94).
  * --kucuk (hedef argümanlarında): yalnızca sınama; kapı yine koşar (kucuk=True izler ve J4 ister).
Çıkış kodu: hedefinki; kapı DUR'unda 2.
"""
import argparse, datetime, glob, hashlib, json, os, subprocess, sys

SURUM = 2
ZORUNLU_LISTE = ('X', 'python', 'utc', 'dosyalar', 'yeniden', 'onceki_j0', 'surum')       # J0 liste.json (ortam_J ile aynı)
ZORUNLU_J4 = ('j0_klasor', 'j0_kimligi', 'tur', 'oturum', 'kucuk', 'izler', 'kesik_ayni', 'j3_zaman', 'sonuc', 'utc',
              'surum')                                                  # J4 kaydı, ortam_J sürüm 5 ile aynı (§24.93)
BASTAN = 'j3_bastan.json'                                               # ortam_J ile aynı (§24.91)
KAPI_DOSYASI = 'j4_kapi.json'
ZORUNLU_KAPI = ('oturum', 'j0', 'j1', 'j2_izleri', 'j4', 'hedef', 'hedef_ozet', 'kapi_ozet', 'argv', 'kucuk', 'utc',
                'surum')                                                # j4_kapi.json'un her kaydı
BEKLENEN_HEDEF = {'tani_T3.py': '540743421e7a15a1', 'o6_istila.py': 'fdc41fe11365bc2a'}   # KOD_LISTESI.md
HEDEF_ASAMA = {'tani_T3.py': 'olc', 'o6_istila.py': 'kos'}
_BURA = os.path.dirname(os.path.abspath(__file__))


class Dur(Exception):
    pass


def ozet(yol):
    with open(yol, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()[:16]


def simdi():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')


def yukle(yol):
    with open(yol) as f:
        return json.load(f)


def zorunlu(d, alanlar, ad):
    eksik = [a for a in alanlar if a not in d]
    if eksik:
        raise Dur(f'{ad}: zorunlu alan eksik {eksik}')


def _zaman(x):
    return datetime.datetime.fromisoformat(x)


def oturum_kimligi():
    """Oturum (çalışma zamanı makinesi) kimliği: Linux boot_id; okunamazsa None (ortam_J ve tani_T1 ile aynı)."""
    try:
        with open('/proc/sys/kernel/random/boot_id') as f:
            return f.read().strip() or None
    except OSError:
        return None


def j0_oku(yol):
    """§24.90: J0 kaydı (ortam_J liste.json). Döner: klasör, kimlik (dosyanın SHA-256'sı, ilk 16; ortam_J.j0_kimligi), X,
    tekerlek özeti."""
    if not yol or not os.path.isfile(yol):
        raise Dur(f'J0 kaydı yok: {yol!r}')
    L = yukle(yol)
    zorunlu(L, ZORUNLU_LISTE, os.path.basename(yol))
    to = hashlib.sha256(json.dumps(L['dosyalar'], sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]
    return dict(klasor=os.path.basename(os.path.dirname(os.path.abspath(yol))), kimlik=ozet(yol), X=L['X'],
                tekerlek_ozeti=to, yeniden=L['yeniden'], onceki_j0=L['onceki_j0'])


def j4_denetimi(jk, kim, oturum, kucuk, sinir=None):
    """§24.93 (D-019 m. 4): ortam_J.j4_denetimi ile aynı kural. Bu oturumun (sinir verilirse ondan önceki) son J4 kaydı
    `gecti`; J0 kimliği kim, turu güncel tur (j3_bastan.json varsa 2), kucuk aynı; o oturumun o turdaki (sinir'den önce
    yazılmış) bütün J2 izlerini ad ve özetle kapsıyor; kayıttaki izler değişmemiş. Bütünlük DUR'u. Döner: kayda girecek
    sözlük."""
    if not oturum:
        raise Dur('oturum kimliği yok: J4 kaydı oturuma bağlanamaz (§24.93)')
    tur = 2 if os.path.exists(os.path.join(jk, BASTAN)) else 1
    kay = []
    for f in sorted(glob.glob(os.path.join(jk, 'tur*', 'j4_*.json'))):
        d = yukle(f)
        zorunlu(d, ZORUNLU_J4, os.path.basename(f))
        if d['j0_kimligi'] != kim:
            raise Dur(f"{os.path.basename(f)}: J0 {d['j0_kimligi']} ≠ {kim} (karışık kayıt; §24.91)")
        if d['oturum'] == oturum and (sinir is None or _zaman(d['utc']) <= _zaman(sinir)):
            kay.append((f, d))
    ek = '' if sinir is None else f' ({sinir} öncesinde)'
    if not kay:
        raise Dur(f"bu oturumda ({oturum}) J4 kaydı yok{ek}: Hücre B'nin J4'ü koşulmamış (§24.93)")
    f, d = max(kay, key=lambda x: (_zaman(x[1]['utc']), x[0]))
    ad = os.path.relpath(f, jk)
    if d['sonuc'] != 'gecti':
        raise Dur(f"bu oturumun son J4 kaydı{ek} {ad}: {d['sonuc']} (J4 GEÇTİ değil; §24.78 J4, §24.93)")
    if d['tur'] != tur:
        raise Dur(f"bu oturumun son J4 kaydı {ad}: tur {d['tur']}, güncel tur {tur} (§24.91, §24.93)")
    if bool(d['kucuk']) != bool(kucuk):
        raise Dur(f"bu oturumun son J4 kaydı {ad}: kucuk={d['kucuk']} (bu çağrı {kucuk})")
    t = os.path.join(jk, f'tur{tur}')
    kapsanan = {x['dosya']: x['ozet'] for x in d['izler']}
    for x, oz in kapsanan.items():
        y = os.path.join(t, x)
        if not os.path.exists(y) or ozet(y) != oz:
            raise Dur(f'{ad}: kapsadığı iz {x} yok ya da değişmiş (§24.93)')
    benim = []
    for y in sorted(glob.glob(os.path.join(t, 'iz_2*.json'))):
        z = yukle(y)
        if z.get('oturum') == oturum and (sinir is None or _zaman(z['utc']) <= _zaman(sinir)):
            benim.append(os.path.basename(y))
    if not benim:
        raise Dur(f"bu oturumda ({oturum}) tur {tur}'de J2 izi yok{ek} (§24.93)")
    disarida = [x for x in benim if x not in kapsanan]
    if disarida:
        raise Dur(f"bu oturumun J2 izleri {disarida} son J4 kaydının ({ad}) kapsamında değil: J4'ten sonra yazılmış (§24.93)")
    return dict(dosya=ad, ozet=ozet(f), utc=d['utc'], izler=benim)


def oturum_kapisi(j0_yolu, jkok, kucuk, jax_simdi, oturum):
    """§24.92, §24.93 (tani_T1 sürüm 7'nin ayrım oturumu denetimi), §24.94: ölçüm oturumu J0'la kurulmuş, bu oturumda J1
    geçmiş, J2 yazılmış ve J4 GEÇTİ olmalı. Ölçümden önce; bütünlük DUR'u. Döner: kayda girecek sözlük (j0, j1, j2_izleri,
    j4)."""
    if not jkok:
        raise Dur('--jkok gerekli: ölçüm oturumu J kayıtlarına bağlanır (§24.94)')
    j0 = j0_oku(j0_yolu)
    if j0['X'] != jax_simdi:
        raise Dur(f"J0'ın X'i {j0['X']!r}, bu oturumun jax'ı {jax_simdi!r}: kurulum tutmamış (Hücre K; §24.92)")
    if not oturum:
        raise Dur('oturum kimliği (boot_id) okunamadı: ölçüm oturumu J1\'e bağlanamaz (§24.92)')
    jk = os.path.join(jkok, j0['klasor'])
    j1 = []
    for f in sorted(glob.glob(os.path.join(jk, 'j1_*.json'))):
        d = yukle(f)
        if (d.get('oturum') == oturum and d.get('gecti') is True and d.get('j0_kimligi') == j0['kimlik']
                and (d.get('ortam') or {}).get('jax') == jax_simdi):
            j1.append(f)
    if not j1:
        raise Dur(f"{jk}: bu oturumda ({oturum}) geçmiş, bu J0'ın ve jax {jax_simdi} ile bir J1 kaydı yok (Hücre K ve B; "
                  f"§24.91 A, §24.92)")
    j2 = [f for f in sorted(glob.glob(os.path.join(jk, 'tur*', 'iz_2*.json'))) if yukle(f).get('oturum') == oturum]
    if not j2:
        raise Dur(f'{jk}: bu oturumda ({oturum}) J2 izi yok (Hücre B; §24.91 A, §24.92)')
    for f in j2:                                                        # D-019 m. 5.1 (§24.93)
        z = yukle(f)
        if z.get('j0_kimligi') != j0['kimlik'] or bool(z.get('kucuk')) != bool(kucuk):
            raise Dur(f"{os.path.relpath(f, jk)}: J2 izinin J0'ı {z.get('j0_kimligi')} / kucuk {z.get('kucuk')} (beklenen "
                      f"{j0['kimlik']} / {bool(kucuk)}; §24.93)")
    j4 = j4_denetimi(jk, j0['kimlik'], oturum, kucuk)                   # §24.93: bu oturumda J4 GEÇTİ
    return dict(j0=j0, j1=dict(dosya=os.path.basename(j1[-1]), ozet=ozet(j1[-1])),
                j2_izleri=[os.path.relpath(f, jk) for f in j2], j4=j4)


# ------------------------------------------------------------------ önden kapı (tani_T3.py, o6_istila.py; §24.94)
def _arg(argv, ad):
    for i, x in enumerate(argv):
        if x == ad and i + 1 < len(argv):
            return argv[i + 1]
        if x.startswith(ad + '='):
            return x.split('=', 1)[1]
    return None


def kapi_kayitlari(cikti):
    """<cikti>/j4_kapi.json'u okur (yoksa []). Her kayıtta ZORUNLU_KAPI; eksik ya da bozuk dosya DUR."""
    y = os.path.join(cikti, KAPI_DOSYASI)
    if not os.path.exists(y):
        return []
    try:
        L = yukle(y)
    except (OSError, ValueError) as e:
        raise Dur(f'{KAPI_DOSYASI} okunamıyor: {e}')
    if not isinstance(L, list):
        raise Dur(f'{KAPI_DOSYASI} liste değil')
    for i, d in enumerate(L):
        zorunlu(d, ZORUNLU_KAPI, f'{KAPI_DOSYASI}[{i}]')
    return L


def _kapi_yaz(cikti, L):
    os.makedirs(cikti, exist_ok=True)
    y = os.path.join(cikti, KAPI_DOSYASI); tmp = y + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(L, f, ensure_ascii=False, indent=1)
    os.replace(tmp, y)


def hedef_denetimi(hedef, hargv):
    """Hedef betik, özeti ve aşaması; döner (hedef yolu, cikti, kucuk)."""
    if hedef not in BEKLENEN_HEDEF:
        raise Dur(f'hedef {hedef!r}: yalnızca {sorted(BEKLENEN_HEDEF)} (§24.94)')
    yol = os.path.join(_BURA, hedef)
    if not os.path.exists(yol) or ozet(yol) != BEKLENEN_HEDEF[hedef]:
        raise Dur(f'{hedef} özeti {ozet(yol) if os.path.exists(yol) else "YOK"}, beklenen {BEKLENEN_HEDEF[hedef]}')
    if '--hiz' in hargv or _arg(hargv, '--asama') != HEDEF_ASAMA[hedef]:
        raise Dur(f'{hedef}: kapıdan yalnızca --asama {HEDEF_ASAMA[hedef]} geçer (--hiz ve öbürleri doğrudan; §24.94)')
    cikti = _arg(hargv, '--cikti')
    if not cikti:
        raise Dur(f'{hedef}: --cikti açıkça verilmeli (kapı kaydı oraya yazılır; §24.94)')
    return yol, cikti, '--kucuk' in hargv


def iz_kodu_denetimi(hedef, jk, izler):
    """§24.122 Ek: istila izi, koşacak kodun (o6_istila.py ve motor) izi olmalı."""
    if hedef != 'o6_istila.py':
        return
    ist = {f: ozet(os.path.join(_BURA, f)) for f in ('o6_istila.py', 'o6_jax_e.py', 'kapi_kisa.py')}
    for x in izler:
        z = (yukle(os.path.join(jk, x)).get('kod') or {})
        fark = [f for f in ist if z.get(f) != ist[f]]
        if fark:
            raise Dur(f'{x}: J2 izi başka kodla yazılmış {fark}; iz bu kod için baştan (§24.122 Ek)')


def kapi(a, hargv, jax_simdi=None, calistir=None):
    """Kapıyı denetler, kaydı yazar, hedefi koşar. Döner: hedefin çıkış kodu."""
    if not hargv:
        raise Dur('hedef betik yok (-- <betik> <argümanlar>)')
    hedef, hargv = os.path.basename(hargv[0]), list(hargv[1:])
    yol, cikti, kucuk = hedef_denetimi(hedef, hargv)
    if jax_simdi is None:
        import jax
        jax_simdi = jax.__version__
    ot = oturum_kimligi()
    L = kapi_kayitlari(cikti)
    if not L and os.path.isdir(cikti) and os.listdir(cikti):
        raise Dur(f'{cikti} boş değil ama {KAPI_DOSYASI} yok: kapısız ölçülmüş dosya olabilir (§24.94); klasör değiştirilmez, '
                  f'karar kullanıcının')
    k = oturum_kapisi(a.j0, a.jkok, kucuk, jax_simdi, ot)
    iz_kodu_denetimi(hedef, os.path.join(a.jkok, k['j0']['klasor']), k['j2_izleri'])
    eski = {d['j0']['kimlik'] for d in L}
    if eski and eski != {k['j0']['kimlik']}:
        raise Dur(f"{KAPI_DOSYASI}: önceki kayıtların J0'ı {sorted(eski)}, bu oturumunki {k['j0']['kimlik']} (aynı klasörde "
                  f"iki J0 olmaz; §24.90)")
    if any(d['hedef'] != hedef for d in L):
        raise Dur(f'{KAPI_DOSYASI}: önceki kayıtlar başka bir hedefin ({sorted({d["hedef"] for d in L})})')
    kayit = dict(oturum=ot, **k, hedef=hedef, hedef_ozet=ozet(yol), kapi_ozet=ozet(os.path.abspath(__file__)),
                 argv=[hedef] + hargv, kucuk=bool(kucuk), utc=simdi(), surum=SURUM)
    L.append(kayit); _kapi_yaz(cikti, L); n = len(L) - 1
    print(f"J4 kapısı geçti ({k['j0']['klasor']}, {k['j0']['kimlik']}; J4 {k['j4']['dosya']}); kayıt {KAPI_DOSYASI}[{n}]; "
          f"{hedef} başlıyor", flush=True)
    calistir = calistir or (lambda: subprocess.run([sys.executable, yol] + hargv, cwd=_BURA).returncode)
    kod = calistir()
    L = kapi_kayitlari(cikti)
    if len(L) <= n or L[n]['utc'] != kayit['utc'] or L[n]['oturum'] != ot:
        raise Dur(f'{KAPI_DOSYASI}[{n}] hedef koşarken değişti (bütünlük; §24.94)')
    L[n].update(bitis_utc=simdi(), cikis=kod)
    _kapi_yaz(cikti, L)
    return kod


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if '--' in argv:
        i = argv.index('--'); kendi, hargv = argv[:i], argv[i + 1:]
    else:
        kendi, hargv = argv, []
    ap = argparse.ArgumentParser()
    ap.add_argument('--j0', required=True, help='J0 kaydı (tekerlekler/<J0 klasörü>/liste.json)')
    ap.add_argument('--jkok', required=True, help='J kök klasörü (ortam_J --cikti)')
    a = ap.parse_args(kendi)
    try:
        return kapi(a, hargv)
    except Dur as e:
        print(f'DUR: {e}', flush=True)
        return 2


if __name__ == '__main__':
    sys.exit(main())
