"""
J3 denetimi (D-020 m. 4 ve Ek m. 1; kullanıcı kararları 17 Aralık 2026 12:52 ve, bu oturumdaki soruya yanıt olarak,
13:12'den önce (oturum başına gruplama); §24.96). Sürüm 1, 17 Aralık 2026. Yardımcı; birincil veri üretmez.

Neden: ortam_J sürüm 5'in J3 zaman şartı (`j3_zaman`) §24.78'in metninden gevşek: ≥ 72 saatteki tek bir iz ≥ 24 şartını da
sağlar ve izlerin ayrı oturumlardan olması istenmez (D-020 m. 4). ortam_J J3 sürerken değişmez; kapi_J4 değişirse tani_T1 de
değişmek zorunda kalır (BEKLENEN). Bu yüzden ayrı dosya: HİÇBİR DOSYA BUNU İÇE AKTARMAZ; Hücre A1'de, A1 ölçümünden önce komutla
çağrılır. kapi_J4.py'yi yalnızca okur (oturum_kapisi; değiştirmez). J2 izine girmez.

Ne ister (bu oturumun J4 GEÇTİ kaydının kapsadığı izlerden; kapi_J4.oturum_kapisi o kaydı bulur ve J0, J1, J2, J4'ü denetler):
  1. Her izin oturumu (boot_id) var; izin dosyadaki oturumu ve utc'si J4 kaydındakiyle aynı; J0 kimliği, tur ve kucuk aynı.
  2. Oturumlar: izler oturumlarına gruplanır; her oturum EN ERKEN iziyle BİR KEZ sayılır (aynı oturumun ikinci izi DUR değil,
     ikinci kez sayılmaz; kullanıcı kararı, §24.96 A). İlk oturumun en erken izine göre saat farkı h.
  3. Pencereler (§24.78 J3: aynı gün yeni çalışma zamanıyla; ≥ 24 saat; ≥ 72 saat): (0, 24), [24, 72) ve [72, ∞) saat
     pencerelerinin her birinde, ilk oturumdan başka en az bir oturum. Oturumlar gruplandığı için üç pencere üç ayrı oturumla
     dolar (bir oturum yalnızca en erken izinin penceresinde sayılır).
  4. Kesik ↔ kesintisiz: kayıtta kesik_ayni true; kayıttaki kesik izleri var (J0 kimliği ve tur aynı) ve her birinin
     istila_kopya'sı kapsanan her izin istila_kopya'sıyla aynı (bağımsız yeniden hesap).
Tutmazsa bütünlük DUR'u (§24.81 E; karar dalı değil, §24.80 A, D-015 m. 5): A1 başlamaz, yeniden deneme yok.
Sonra ne olur (veriden önce yazıldı, §24.96 A):
  * Eksik pencere hâlâ açıksa ([24, 72) için ilk izden < 72 saat geçmişse; [72, ∞) her zaman açık): o pencerede bir J3 oturumu
    daha (Hücre K, B; kesik sınama yok), sonra Hücre A1 yeniden. Yeni döngü yok: pencere başına bir oturum; o oturumun J1'i ya
    da J2'si geçmezse sınır J1'inki (§24.81 C (i): arka arkaya en çok 3 yeni çalışma zamanı).
  * Eksik pencere kapandıysa ((0, 24) her zaman, [24, 72) ilk izden ≥ 72 saat sonra): bu turda J3 tamamlanamaz; var olan dal
    J3 baştan (Hücre J3x, J0 başına bir kez; §24.91). İkinci turda da tamamlanamazsa J ve sonrası durur, karar kullanıcının.
  * Oturum kimliği olmayan iz, kayıt ↔ iz uyuşmazlığı, kesik farkı ya da eksik kesik izi: bütünlük; karar kullanıcının.
Kullanım: python j3_denetimi.py --j0 <liste.json> --jkok <J kök> --kayit <yeni json yolu> [--kucuk]
Kayıt (her durumda, üzerine yazılmaz): j0, oturum, j4, tur, izler, oturumlar, pencereler, kesik, sonuc (gecti / dur), ileti,
kod, utc, surum. Çıkış kodu: 0 geçti; 2 DUR.
"""
import argparse, datetime, hashlib, json, os, sys

SURUM = 1
PENCERELER = (('(0, 24)', 0.0, 24.0, False), ('[24, 72)', 24.0, 72.0, True), ('[72, ∞)', 72.0, float('inf'), True))
#              ad, alt, üst, alt sınır dahil mi (üst hiç dahil değil); §24.78 J3, D-020 Ek m. 1
BEKLENEN_KAPI = '674425f66380fa5c'                                      # kapi_J4.py sürüm 1 (KOD_LISTESI.md)
ZORUNLU_KESIK = ('istila_kopya', 'j0_kimligi', 'tur')                   # iz_kesik_*.json (ortam_J ZORUNLU_KESIK'in alt kümesi)
_BURA = os.path.dirname(os.path.abspath(__file__))


def ozet(yol):
    with open(yol, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()[:16]


def simdi():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')


def _zaman(x):
    return datetime.datetime.fromisoformat(x)


def kapi_yukle():
    """kapi_J4.py'yi özetini denetleyerek yükler (değiştirmez)."""
    y = os.path.join(_BURA, 'kapi_J4.py')
    if not os.path.exists(y) or ozet(y) != BEKLENEN_KAPI:
        raise RuntimeError(f'kapi_J4.py özeti {ozet(y) if os.path.exists(y) else "YOK"}, beklenen {BEKLENEN_KAPI}')
    if _BURA not in sys.path:
        sys.path.insert(0, _BURA)
    import kapi_J4
    return kapi_J4


def pencere(h):
    for ad, alt, ust, dahil in PENCERELER:
        if (alt <= h if dahil else alt < h) and h < ust:
            return ad
    return None                                                         # h = 0: ilk oturumla aynı an, pencere yok


def denetim(KJ, j0_yolu, jkok, kucuk, jax_simdi, oturum, simdi_=None):
    """Döner: kayıt sözlüğü (sonuc 'gecti'). Tutmazsa KJ.Dur; kayda giden ara bilgi e.ara'da."""
    ara = {}
    try:
        k = KJ.oturum_kapisi(j0_yolu, jkok, kucuk, jax_simdi, oturum)    # J0, J1, J2, bu oturumun J4 GEÇTİ kaydı
        ara.update(j0=k['j0'], j4=k['j4'])
        jk = os.path.join(jkok, k['j0']['klasor']); kim = k['j0']['kimlik']
        y4 = os.path.join(jk, k['j4']['dosya'])
        d = KJ.yukle(y4)
        if ozet(y4) != k['j4']['ozet']:
            raise KJ.Dur(f"{k['j4']['dosya']} kapıdan sonra değişti (bütünlük)")
        tur = d['tur']; t = os.path.join(jk, f'tur{tur}'); ara['tur'] = tur
        izler = []
        for x in d['izler']:
            yi = os.path.join(t, x['dosya'])
            if not os.path.exists(yi) or ozet(yi) != x['ozet']:
                raise KJ.Dur(f"{x['dosya']}: yok ya da J4 kaydından sonra değişmiş (§24.93)")
            z = KJ.yukle(yi)
            if not z.get('oturum'):
                raise KJ.Dur(f"{x['dosya']}: oturum kimliği yok; izin oturumu bilinmeden J3'ün ayrı oturum şartı "
                             f"denetlenemez (bütünlük; karar kullanıcının)")
            if z.get('oturum') != x.get('oturum') or z.get('utc') != x.get('utc'):
                raise KJ.Dur(f"{x['dosya']}: dosyadaki oturum/utc ({z.get('oturum')}, {z.get('utc')}) J4 kaydındakiyle "
                             f"({x.get('oturum')}, {x.get('utc')}) aynı değil (bütünlük)")
            if z.get('j0_kimligi') != kim or z.get('tur') != tur or bool(z.get('kucuk')) != bool(kucuk):
                raise KJ.Dur(f"{x['dosya']}: J0 {z.get('j0_kimligi')}, tur {z.get('tur')}, kucuk {z.get('kucuk')} "
                             f"(beklenen {kim}, {tur}, {bool(kucuk)})")
            izler.append(dict(dosya=x['dosya'], oturum=z['oturum'], utc=z['utc'], istila=z['iz']['istila_kopya']))
        if not izler:
            raise KJ.Dur(f"{k['j4']['dosya']}: kapsanan iz yok")
        ilk = {}
        for x in sorted(izler, key=lambda x: (_zaman(x['utc']), x['dosya'])):
            ilk.setdefault(x['oturum'], x)                              # oturum başına en erken iz (kullanıcı kararı, §24.96 A)
        t0 = min(_zaman(x['utc']) for x in ilk.values())
        oturumlar = []
        for ot, x in sorted(ilk.items(), key=lambda kv: (_zaman(kv[1]['utc']), kv[1]['dosya'])):
            h = (_zaman(x['utc']) - t0).total_seconds() / 3600
            oturumlar.append(dict(oturum=ot, ilk_iz=x['dosya'], utc=x['utc'], saat=round(h, 3),
                                  iz_sayisi=sum(1 for y in izler if y['oturum'] == ot), pencere=pencere(h)))
        for x in izler:
            x['saat'] = round((_zaman(x['utc']) - t0).total_seconds() / 3600, 3)
        ara.update(izler=[{a: x[a] for a in ('dosya', 'oturum', 'utc', 'saat')} for x in izler], oturumlar=oturumlar)
        dolu = {ad: [o['oturum'] for o in oturumlar if o['pencere'] == ad] for ad, *_ in PENCERELER}
        ara['pencereler'] = dolu
        eksik = [ad for ad, v in dolu.items() if not v]
        if eksik:
            gecen = ((simdi_ or datetime.datetime.now(datetime.timezone.utc)) - t0).total_seconds() / 3600
            kapali = [ad for ad in eksik if ad == '(0, 24)' or (ad == '[24, 72)' and gecen >= 72)]
            acik = [ad for ad in eksik if ad not in kapali]
            sonra = []
            if acik:
                sonra.append(f'açık pencere(ler) {acik}: o pencerede bir J3 oturumu daha (Hücre K, B), sonra Hücre A1 yeniden')
            if kapali:
                sonra.append(f'kapanmış pencere(ler) {kapali}: bu turda J3 tamamlanamaz; J3 baştan (Hücre J3x, J0 başına bir '
                             f'kez; §24.91)')
            raise KJ.Dur(f"J3 tamamlanmadı (§24.78 J3, D-020 Ek m. 1): ilk izden {gecen:.1f} saat; oturumlar (saat) "
                         f"{[(o['oturum'][:8], o['saat']) for o in oturumlar]}; eksik pencere {eksik}. Sonra: "
                         + '; '.join(sonra) + '. Yeni döngü yok (§24.96 A).')
        if d.get('kesik_ayni') is not True:
            raise KJ.Dur(f"{k['j4']['dosya']}: kesik_ayni {d.get('kesik_ayni')!r} (true olmalı; §24.78 J3)")
        if not d.get('kesik'):
            raise KJ.Dur(f"{k['j4']['dosya']}: kesik izi yok (§24.78 J3)")
        kes = []
        for ad in d['kesik']:
            yk = os.path.join(t, ad)
            if not os.path.exists(yk):
                raise KJ.Dur(f'{ad}: kesik izi yok')
            kd = KJ.yukle(yk)
            KJ.zorunlu(kd, ZORUNLU_KESIK, ad)
            if kd['j0_kimligi'] != kim or kd['tur'] != tur:
                raise KJ.Dur(f"{ad}: J0 {kd['j0_kimligi']}, tur {kd['tur']} (beklenen {kim}, {tur})")
            ayni = all(kd['istila_kopya'] == x['istila'] for x in izler)
            kes.append(dict(dosya=ad, ozet=ozet(yk), ayni=ayni))
            if not ayni:
                raise KJ.Dur(f'{ad}: istila_kopya kesintisiz izlerle aynı değil (bağımsız yeniden hesap; §24.78 J3)')
        ara['kesik'] = kes
    except KJ.Dur as e:
        e.ara = ara
        raise
    return dict(ara, sonuc='gecti', ileti='J3 tamamlandı: üç pencere üç ayrı oturumla, kesik ↔ kesintisiz aynı')


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--j0', required=True, help='J0 kaydı (tekerlekler/<J0 klasörü>/liste.json)')
    ap.add_argument('--jkok', required=True, help='J kök klasörü (ortam_J --cikti)')
    ap.add_argument('--kayit', required=True, help='denetim kaydının yolu (yeni dosya; üzerine yazılmaz)')
    ap.add_argument('--kucuk', action='store_true', help='yalnızca sınama: kucuk=True izler ve J4')
    a = ap.parse_args(argv)
    if os.path.exists(a.kayit):
        print(f'DUR: {a.kayit} var (kayıt üzerine yazılmaz)', flush=True)
        return 2
    try:
        KJ = kapi_yukle()
    except RuntimeError as e:
        print(f'DUR: {e}', flush=True)
        return 2
    import jax
    kod = {'j3_denetimi.py': ozet(os.path.abspath(__file__)), 'kapi_J4.py': ozet(os.path.join(_BURA, 'kapi_J4.py'))}
    ot = KJ.oturum_kimligi()
    try:
        s = denetim(KJ, a.j0, a.jkok, a.kucuk, jax.__version__, ot); kodu = 0
    except KJ.Dur as e:
        s = dict(getattr(e, 'ara', {}), sonuc='dur', ileti=str(e)); kodu = 2
    s.update(oturum=ot, kucuk=bool(a.kucuk), kod=kod, utc=simdi(), surum=SURUM)
    d = os.path.dirname(os.path.abspath(a.kayit))
    os.makedirs(d, exist_ok=True)
    with open(a.kayit, 'x') as f:
        json.dump(s, f, ensure_ascii=False, indent=1)
    for o in s.get('oturumlar', []):
        print(f"J3 oturum {o['oturum'][:8]}: {o['saat']} saat, {o['iz_sayisi']} iz, pencere {o['pencere']}")
    print(('J3 denetimi GEÇTİ: ' if kodu == 0 else 'DUR: ') + s['ileti'], flush=True)
    print(f'kayıt: {a.kayit}', flush=True)
    return kodu


if __name__ == '__main__':
    sys.exit(main())
