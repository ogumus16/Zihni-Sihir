"""j3_denetimi.py sürüm 1 sınamaları ve Hücre A1c12o bayt karşılaştırmasının komut sınaması (§24.96, §24.102 C; küçük gölet, CPU; sonuçlar
veri değildir). python3 test_j3_denetimi.py
J kayıtları gerçek üreticilerle kurulur (test_kapi_J4.py ile aynı düzen): J0 (ortam_J liste_yaz), J1 (ortam_J denetle --kucuk),
J2 (ortam_J iz --kucuk bir kez; öbür oturumların izleri onun kopyası, yalnızca oturum ve utc alanları değiştirilerek), J4
(ortam_J karsilastir; bu oturumun kaydı). Durduran durumların bir kısmında J4 kaydının ya da bir dosyanın TEK alanı
değiştirilir; geri konunca geçer."""
import contextlib, datetime as _dt, glob, io, json, os, re, shutil, subprocess, sys, tempfile, time
import numpy as np
import o6_degerC as dc
import ortam_J as OJ
import kapi_J4 as KJ
import j3_denetimi as J3

SONUC = []
BURA = os.path.dirname(os.path.abspath(__file__))


def chk(ad, kosul, bilgi=''):
    SONUC.append(bool(kosul)); print(f'[{"GEÇTİ" if kosul else "KALDI"}] {ad} {bilgi}', flush=True)


def jw(yol, d):
    with open(yol, 'w') as f:
        json.dump(d, f)


def oj(argv):
    with contextlib.redirect_stdout(io.StringIO()):
        return OJ.main(argv)


tmp = tempfile.mkdtemp()
try:
    import jax as _jax
    JX = _jax.__version__
    q = dc.params(4.0, True); D = dc.duzen(q)
    G_bz = dc.kinezis(q, D, -4, -1, 1).astype(np.float32); G_bl = dc.ema(q, D, 0.5, 0.01, 20, -1, 1).astype(np.float32)
    gir = os.path.join(tmp, 'es'); os.makedirs(gir)
    for ad in ('df_lam4.json', 'df_lam0.000976562.json'):
        jw(os.path.join(gir, ad), dict(G_bellekli_genom=G_bl.tolist(), G_belleksiz_genom=G_bz.tolist(),
                                       G_ozgun_bellekli_genom=G_bl.tolist()))
    tek = os.path.join(tmp, 'tekerlekler')
    adA, _ = OJ.j0_hedefi(tek, JX, False); h = os.path.join(tek, adA); os.makedirs(h)
    open(os.path.join(h, 'jax-0-py3-none-any.whl'), 'wb').write(b'tekerlek'); OJ.liste_yaz(h, JX, False, None)
    LA = os.path.join(h, 'liste.json'); KIM = OJ.j0_kimligi(LA)
    J0R = os.path.join(tmp, 'J0'); t0 = time.time()
    r = oj(['--asama', 'iz', '--cikti', J0R, '--klasor', tek, '--j0ad', adA, '--kucuk', '--girdi', gir])
    IZ0 = sorted(glob.glob(os.path.join(J0R, adA, 'tur1', 'iz_2*.json')))
    chk('0a J2 izi gerçek üreticiyle (ortam_J iz --kucuk)', r == 0 and len(IZ0) == 1, f'{time.time() - t0:.0f} s')
    z0 = json.load(open(IZ0[0]))
    SIMDI = OJ._zaman(OJ.simdi())

    def senaryo(ad, izler, kesik=True, j4=True):
        """izler: [(oturum, saat)] (saat SIMDI'ye göre, ≤ 0). Sonra bu oturum ('simdi'): J1, J2 (SIMDI), J4 (karsilastir).
        Döner: (J kök, tur1 klasörü, karsilastir çıkış kodu)."""
        JR = os.path.join(tmp, 'J_' + ad); T = os.path.join(JR, adA, 'tur1'); os.makedirs(T)
        for i, (ot, sa) in enumerate(izler):
            jw(os.path.join(T, f'iz_2000{i:02d}.json'),
               dict(z0, oturum=ot, utc=(SIMDI + _dt.timedelta(hours=sa)).isoformat(timespec='seconds')))
        if kesik:
            jw(os.path.join(T, 'iz_kesik_20000.json'), dict(istila_kopya=z0['iz']['istila_kopya'], j0_klasor=adA,
                                                            j0_kimligi=KIM, tur=1, utc=z0['utc'], surum=OJ.SURUM))
        eski = OJ.oturum_kimligi; OJ.oturum_kimligi = lambda: 'simdi'
        try:
            oj(['--asama', 'denetle', '--cikti', JR, '--klasor', tek, '--j0ad', adA, '--kucuk'])
            jw(os.path.join(T, 'iz_209900.json'), dict(z0, oturum='simdi', utc=SIMDI.isoformat(timespec='seconds')))
            k4 = oj(['--asama', 'karsilastir', '--cikti', JR, '--klasor', tek, '--j0ad', adA]) if j4 else None
        finally:
            OJ.oturum_kimligi = eski
        return JR, T, k4

    def j4_of(T):
        return sorted(glob.glob(os.path.join(T, 'j4_*.json')))[-1]

    def den(JR):
        try:
            return 'ok', J3.denetim(KJ, LA, JR, True, JX, 'simdi')
        except KJ.Dur as e:
            return 'dur', str(e)

    # 0. kural ve kapsam
    chk('0b kapi_J4 özeti beklenen (j3_denetimi yalnızca okur); PENCERELER §24.78 J3 (0, 24), [24, 72), [72, ∞)',
        KJ.ozet(os.path.join(BURA, 'kapi_J4.py')) == J3.BEKLENEN_KAPI
        and [J3.pencere(x) for x in (0, 0.01, 23.99, 24, 71.99, 72, 500)]
        == [None, '(0, 24)', '(0, 24)', '[24, 72)', '[24, 72)', '[72, ∞)', '[72, ∞)'])
    ithal = []
    for f in sorted(glob.glob(os.path.join(BURA, '*.py'))) + sorted(glob.glob(os.path.join(BURA, '..', 'defterler', '*.ipynb'))):
        if os.path.basename(f) in ('test_j3_denetimi.py', 'j3_denetimi.py'):
            continue
        s = open(f, encoding='utf-8').read()
        if re.search(r'(^|\n|\\n|")\s*(import|from)\s+j3_denetimi', s) or "__import__('j3_denetimi')" in s:
            ithal.append(os.path.basename(f))
    chk('0c hiçbir dosya j3_denetimi\'ni içe aktarmaz (ortam_E ve defterler)', not ithal, str(ithal))
    ozetler = {f: KJ.ozet(os.path.join(BURA, f)) for f in ('ortam_J.py', 'kapi_J4.py', 'tani_T1.py')}
    chk('0d ortam_J, kapi_J4, tani_T1 değişmedi (KOD_LISTESI özetleri)',
        ozetler == {'ortam_J.py': '88cc73ec1f63ffb5', 'kapi_J4.py': '674425f66380fa5c', 'tani_T1.py': '00f332e477aedb11'},
        str(ozetler))

    # 1. geçen durumlar
    JR, T, k4 = senaryo('g1', [('A', -80), ('B', -78.8), ('C', -50)])
    s = den(JR); d4 = json.load(open(j4_of(T)))
    chk('1a geçer: 0 / 1,2 / 30 / 80 saat, dört oturum; J4 gecti; her pencere bir oturum; kesik aynı',
        k4 == 0 and d4['sonuc'] == 'gecti' and s[0] == 'ok' and s[1]['pencereler'] == {'(0, 24)': ['B'], '[24, 72)': ['C'],
                                                                                        '[72, ∞)': ['simdi']}
        and s[1]['kesik'][0]['ayni'] is True and len(s[1]['izler']) == 4, str(s)[:300])
    JG1, TG1 = JR, T
    JR, T, k4 = senaryo('g2', [('A', -80), ('B', -78.8), ('B', -78.7), ('C', -50), ('C', -20)])
    s = den(JR)
    chk('1b geçer: aynı oturumun ikinci izi DUR değil, oturum bir kez sayılır (kullanıcı kararı, §24.96 A)',
        s[0] == 'ok' and [o['iz_sayisi'] for o in s[1]['oturumlar']] == [1, 2, 2, 1]
        and s[1]['pencereler']['[24, 72)'] == ['C'], str(s)[:300])
    JR, T, k4 = senaryo('g3', [('A', -96), ('B', -95), ('C', -72)])
    s = den(JR)
    chk('1c sınır: tam 24,0 saat [24, 72)\'ye düşer; geçer', s[0] == 'ok' and s[1]['pencereler']['[24, 72)'] == ['C']
        and s[1]['oturumlar'][2]['saat'] == 24.0, str(s)[:300])

    # 2. durduran durumlar (gerçek karsilastir kaydı)
    du = {}
    def bek(ad_, JR_, parca, k4_=None, k4_beklenen=None):
        x = den(JR_)
        du[ad_] = (x[0] == 'dur' and parca in x[1] and (k4_beklenen is None or k4_ == k4_beklenen), x[1][:220])
    JR, T, k4 = senaryo('d1', [('A', -80), ('B', -79)])
    bek("tek ≥ 72 izi ≥ 24'ü de sağlıyor (J4 gecti, [24, 72) boş; D-020 m. 4)", JR, "eksik pencere ['[24, 72)']", k4, 0)
    du['d1 kayıt gecti'] = (json.load(open(j4_of(T)))['sonuc'] == 'gecti', '')
    du['d1 kapanmış pencere → J3 baştan'] = ('J3 baştan' in den(JR)[1], '')
    JR, T, k4 = senaryo('d2', [('A', -80), ('A', -79), ('C', -50)])
    bek('(0, 24) yalnızca ilk oturumun ikinci iziyle (J4 gecti)', JR, "eksik pencere ['(0, 24)']", k4, 0)
    JR, T, k4 = senaryo('d3', [(None, -80), ('B', -78.8), ('C', -50)])
    bek('oturum kimliği olmayan iz (J4 gecti)', JR, 'oturum kimliği yok', k4, 0)
    JR, T, k4 = senaryo('d4', [('A', -30), ('B', -29), ('C', -5)])
    bek('≥ 72 yok: J4 tamamlanmadi → kapı DUR', JR, 'J4 GEÇTİ değil', k4, 0)
    y = j4_of(T); d = json.load(open(y)); jw(y, dict(d, sonuc='gecti'))
    bek("≥ 72 yok, J4 kaydının sonuc alanı gecti yapılınca da DUR (bağımsız); açık pencere → bir J3 oturumu daha", JR,
        'bir J3 oturumu daha')
    jw(y, d)
    JR, T, k4 = senaryo('d5', [('A', -1)])
    bek('J3 tamamlanmadı (iki iz): kapı DUR', JR, 'J4 GEÇTİ değil')
    JR, T, k4 = senaryo('d6', [('A', -80), ('B', -78.8), ('C', -50)], j4=False)
    bek('bu oturumda J4 kaydı yok: kapı DUR', JR, 'J4 kaydı yok')
    JR, T, k4 = senaryo('d7', [('A', -80), ('B', -78.8), ('C', -50)], kesik=False)
    bek('kesik sınama yok (J4 tamamlanmadi): kapı DUR', JR, 'J4 GEÇTİ değil')
    # G1'in gerçek kaydında tek alan değiştirilerek
    y = j4_of(TG1); d = json.load(open(y))
    jw(y, dict(d, izler=[dict(d['izler'][0], oturum='X')] + d['izler'][1:]))
    bek('J4 kaydındaki iz oturumu dosyadakinden farklı', JG1, 'J4 kaydındakiyle')
    jw(y, dict(d, kesik_ayni=None)); bek('kesik_ayni true değil', JG1, 'kesik_ayni')
    jw(y, dict(d, kesik=[])); bek('kayıtta kesik izi yok', JG1, 'kesik izi yok')
    jw(y, d)
    yk = os.path.join(TG1, 'iz_kesik_20000.json'); dk = json.load(open(yk))
    jw(yk, dict(dk, istila_kopya='0' * 64)); bek('kesik izinin istila_kopya\'sı farklı (bağımsız yeniden hesap)', JG1,
                                                  'bağımsız yeniden hesap')
    os.rename(yk, yk + '.x'); bek('kesik izi dosyası yok', JG1, 'kesik izi yok'); os.rename(yk + '.x', yk)
    jw(yk, dict(dk, tur=2)); bek('kesik izinin turu farklı', JG1, 'tur 2'); jw(yk, dk)
    yi = os.path.join(TG1, 'iz_200001.json'); zi = json.load(open(yi))
    with open(yi, 'a') as f:
        f.write(' ')
    bek('kapsanan iz J4\'ten sonra değişmiş: kapı DUR', JG1, 'değişmiş')
    jw(yi, zi)
    bek_ok = den(JG1)
    du['geri konunca geçer'] = (bek_ok[0] == 'ok' and json.load(open(y)) == d, str(bek_ok)[:150])
    kotu = {x: v[1] for x, v in du.items() if not v[0]}
    chk('2a DUR (A1 başlamaz): tek ≥ 72 izi, (0, 24) aynı oturumdan, oturumsuz iz, ≥ 72 yok (kapı ve bağımsız), iki iz, J4 yok, '
        'kesik yok, kayıt ↔ iz, kesik_ayni, kesik listesi, kesik farkı, kesik dosyası, kesik turu, iz değişmiş; geri konunca geçer',
        not kotu and len(du) == 18, str(kotu)[:600])

    # 3. komut: kayıt, çıkış kodu, üzerine yazmama, kapi_J4 özeti
    def ana(JR_, kayit, ot='simdi'):
        eski = KJ.oturum_kimligi; KJ.oturum_kimligi = lambda: ot
        t = io.StringIO()
        try:
            with contextlib.redirect_stdout(t):
                k_ = J3.main(['--j0', LA, '--jkok', JR_, '--kayit', kayit, '--kucuk'])
        finally:
            KJ.oturum_kimligi = eski
        return k_, t.getvalue()
    ky = os.path.join(tmp, 'kayit', 'j3_g1.json'); k_, o_ = ana(JG1, ky); kd = json.load(open(ky))
    chk('3a komut geçer (0): kayıt yazılır (sonuc gecti, oturumlar, pencereler, kesik, kod, oturum, utc)',
        k_ == 0 and kd['sonuc'] == 'gecti' and kd['oturum'] == 'simdi' and kd['kod']['kapi_J4.py'] == J3.BEKLENEN_KAPI
        and all(x in kd for x in ('j0', 'j4', 'tur', 'izler', 'oturumlar', 'pencereler', 'kesik', 'ileti', 'utc', 'surum'))
        and 'GEÇTİ' in o_, o_[-200:])
    k_, o_ = ana(JG1, ky)
    chk('3b aynı kayıt yolu: DUR (2), kayıt değişmez', k_ == 2 and 'üzerine yazılmaz' in o_ and json.load(open(ky)) == kd)
    ky2 = os.path.join(tmp, 'kayit', 'j3_d1.json'); k_, o_ = ana(os.path.join(tmp, 'J_d1'), ky2); kd2 = json.load(open(ky2))
    chk('3c komut DUR (2): kayıtta sonuc dur, ileti ve dolan pencereler', k_ == 2 and kd2['sonuc'] == 'dur'
        and kd2['pencereler']['[24, 72)'] == [] and 'DUR' in o_, o_[-200:])
    eski_b = J3.BEKLENEN_KAPI; J3.BEKLENEN_KAPI = '0' * 16
    try:
        k_, o_ = ana(JG1, os.path.join(tmp, 'kayit', 'j3_oz.json'))
    finally:
        J3.BEKLENEN_KAPI = eski_b
    chk('3d kapi_J4.py özeti beklenen değilse DUR (2)', k_ == 2 and 'kapi_J4.py özeti' in o_, o_[-150:])
    k_, o_ = ana(JG1, os.path.join(tmp, 'kayit', 'j3_ot.json'), ot=None)
    chk('3e oturum okunamazsa DUR (2)', k_ == 2 and 'okunamadı' in o_, o_[-150:])

    # 4. colab_tani.py (sürüm 10): Hücre B özeti, Hücre A1c12 sırası, Hücre A1c12o bayt karşılaştırması (D-022 m. 4)
    ct = open(os.path.join(BURA, 'colab_tani.py'), encoding='utf-8').read()
    m = re.search(r"'j3_denetimi\.py': '([0-9a-f]{16})'", ct)
    a1 = ct[ct.index('# ---- Hücre A1c12 '):ct.index('# ---- Hücre A1c12o')]
    a1o = ct[ct.index('# ---- Hücre A1c12o'):ct.index('# ---- Hücre T1 ')]
    chk("4a colab_tani: Hücre B BEKLENEN'de j3_denetimi.py özeti dosyayla aynı; Hücre A1c12'de j3_denetimi ölçümden önce ve "
        "assert'li; Hücre A1c12o'da karsilastir_kart okuma_A1'den sonra",
        m is not None and m.group(1) == KJ.ozet(os.path.join(BURA, 'j3_denetimi.py'))
        and 0 <= a1.find('j3_denetimi.py') < a1.find('olcum_A0B0_T4.py --asama olc')
        and 'assert kos(\'A1c12\', \'j3\'' in a1
        and 0 <= a1o.find('okuma_A1.py') < a1o.find('karsilastir_kart.py'))

    # 5. Hücre A1c12o'nun bayt karşılaştırması (§24.96 B): iki bağımsız gerçek ölçüm (olcum_A0B0_T4.py --kucuk, alt süreç; aynı
    # kod, aynı jax, CPU) hücredeki komutla. karsilastir_kart --kucuk ölçümü reddeder: kopyada yalnızca künyenin kucuk alanı
    # False yapılır (okuma_A1 kk() ile aynı yol).
    gir5 = os.path.join(tmp, 'es5'); os.makedirs(gir5)
    for lam in (4.0, 1 / 256):
        jw(os.path.join(gir5, f'df_lam{lam:g}.json'), dict(G_bellekli_genom=G_bl.tolist(), G_belleksiz_genom=G_bz.tolist(),
                                                          G_ozgun_bellekli_genom=G_bl.tolist()))
    def olc(ad_):
        c_ = os.path.join(tmp, ad_)
        r_ = subprocess.run([sys.executable, 'olcum_A0B0_T4.py', '--asama', 'olc', '--girdi', gir5, '--cikti', c_, '--kucuk'],
                            cwd=BURA, capture_output=True, text=True)
        assert r_.returncode == 0, r_.stderr[-300:]
        k_ = c_ + '_k'; os.makedirs(k_)
        for f in os.listdir(c_):
            if f.startswith('olcum_lam'):
                d_ = json.load(open(os.path.join(c_, f))); d_['kunye']['kucuk'] = False; jw(os.path.join(k_, f), d_)
        return k_
    t0 = time.time(); A_, B_ = olc('olc13'), olc('olcA1')
    def kk(taban, aday, cikti):
        r_ = subprocess.run([sys.executable, 'karsilastir_kart.py', '--taban', taban, '--aday', aday, '--cikti', cikti],
                            cwd=BURA, capture_output=True, text=True)
        return r_.returncode, (json.load(open(cikti)) if os.path.exists(cikti) else None), r_.stdout[-200:] + r_.stderr[-200:]
    k_, b_, o_ = kk(A_, B_, os.path.join(tmp, 'bayt1.json'))
    chk("5a iki bağımsız gerçek ölçüm (aynı kod ve jax): komut 0, 'aynı' (hepsi_birebir, 2 λ × 3 ölçü)",
        k_ == 0 and b_['hepsi_birebir'] is True and b_['en_buyuk_mutlak'] == 0.0
        and all(len([x for x in v if x != 'sure_dk']) == 3 for v in b_['tablo'].values()), f'{time.time() - t0:.0f} s; {o_}')
    f_ = sorted(x for x in os.listdir(B_) if x.startswith('olcum_lam'))[0]; y_ = os.path.join(B_, f_); d_ = json.load(open(y_))
    jw(y_, dict(d_, G_ozgun=[d_['G_ozgun'][0] + 1e-6] + d_['G_ozgun'][1:]))
    k_, b_, o_ = kk(A_, B_, os.path.join(tmp, 'bayt2.json'))
    chk("5b tek tohumda 1e-6 fark: komut yine 0 (karar dalı yok), 'fark' (hepsi_birebir false, yalnızca o hücre)",
        k_ == 0 and b_['hepsi_birebir'] is False
        and sum(not c['birebir'] for v in b_['tablo'].values() for n, c in v.items() if n != 'sure_dk') == 1, o_)
    jw(y_, dict(d_, kunye=dict(d_['kunye'], kod=dict(d_['kunye']['kod'], **{'olcum_A0B0_T4.py': '0' * 16}))))
    k_, b_, o_ = kk(A_, B_, os.path.join(tmp, 'bayt3.json'))
    chk('5c kod özeti farklı: komut ≠ 0 (DUR; hücrede bütünlük, T1\'e geçilmez), çıktı yazılmaz', k_ != 0 and b_ is None
        and 'kod özetleri farklı' in o_, o_)
    jw(y_, d_)
    k_, b_, o_ = kk(A_, B_, os.path.join(tmp, 'bayt4.json'))
    chk('5d geri konunca aynı', k_ == 0 and b_['hepsi_birebir'] is True)
finally:
    shutil.rmtree(tmp)
print(f'\n{sum(SONUC)}/{len(SONUC)} geçti', flush=True)
raise SystemExit(0 if all(SONUC) else 1)
