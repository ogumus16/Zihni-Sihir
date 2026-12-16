"""
Ö6 – 1b-bellek, tanı T1: bölünme benzetiminde kalan hücrenin sıfırlanması (§24.35 T1; tasarım §24.46 D; denetim §24.69 B1;
kayıt §24.79 B; A1–A4 ve B3 dalı §24.80 A, §24.81 B, §24.84; okuma kuralı §24.83; yeniden tabanlama dalı §24.87, §24.90;
sürüm 5 §24.91; sürüm 6 §24.92; sürüm 7 §24.93). Sürüm 7, 16 Aralık 2026 (sürüm 6 `c7be6e0e63df39a7`, sürüm 5
`3d4af4e2cc8d5080`, sürüm 4 `b6e57c84b6cd03f4`, sürüm 3 `1c1946e277513e64`, sürüm 2 `bfc6145c35625ae4`; hiçbiri koşulmadı).
Birincil veri üretmez (tanı; betimsel). o6_jax_e.py sürüm 11'i, o6_jax_e_v10.py'yi ve o6_degerC.py sürüm 6'yı DEĞİŞTİRMEDEN
kullanır.

Sürüm 7'de değişenler (§24.93; D-019 m. 4, m. 5.1 ve m. 10.1, kullanıcı kararı 16 Aralık 13:22, J0'dan önce; ölçüm,
referans kararı, ayrımın kararları, eşik ve okuma kuralı aynen):
  * ayrım oturumu (ilk ayrım ve tekrar) bu oturumun J4 kaydını ister (j4_denetimi; ortam_J sürüm 5 ile aynı kural): bu
    oturumun son j4_*.json kaydı `gecti`, J0 kimliği T1'in J0'ı, turu güncel tur, kucuk bu çağrınınki ve bu oturumun güncel
    turdaki bütün J2 izlerini ad ve özetle kapsıyor olmalı. Sürüm 6 yalnızca J2 izinin varlığına bakıyordu (§24.92 B
    sınırlılığı); J4 "İZ DEĞİŞTİ" verdikten sonra Hücre B'nin assert'i aşılırsa ilk ayrım hakkı §24.81 C (i)'nin yolundan
    önce harcanabiliyordu (D-019 m. 4). Ayrıca J2 izinin J0 kimliği ve kucuk alanı denetlenir (D-019 m. 5.1). Tutmazsa
    hesaptan önce DUR (ayrım hakkı harcanmaz). Ayrım kaydına `j4`. Zorunlu alanlar ZORUNLU_J4 (ortam_J ile aynı).

Sürüm 6'da değişenler (§24.92; D-018 m. 12.1 ve Ek m. 1, kullanıcı onayı 16 Aralık 10:24, J0'dan önce; ölçüm, referans
kararı, ayrımın kararları, eşik ve okuma kuralı aynen):
  * ayrim --j0 <liste.json> --jkok <J kök klasörü> (ilk ayrım ve tekrar): J0 kimliği T1 künyesindeki j0 ile, J0'ın X'i bu
    oturumun jax'ıyla aynı olmalı; J kayıt klasöründe (<jkok>/<J0 klasörü>/) bu oturumun boot_id'siyle geçmiş, bu J0'ın ve
    bu jax'ın bir J1 kaydı ve aynı oturumun bir J2 izi bulunmalı. Değilse hesaptan önce DUR (bütünlük; ayrım hakkı harcanmaz).
    Ayrım kaydına `j0`, `j1` (ad, özet) ve `j2_izleri` (D-018 m. 3.2).
  * referans: kullanılan her olcum_lam*.json a1_j0.json'un kosular[].lambdalar'ında olmalı (a1_bagla'dan sonra ölçülen
    λ bağsız kalmaz; D-018 m. 2.4); a1_j0.json sürüm 4 zorunlu alanları (j2_a1_yolu, oturum; ortam_J sürüm 4 ile aynı).
  * tekrarın oturum reddi iz bırakır: aynı oturum (ya da okunamayan kimlik) yüzünden reddedilen her --tekrar denemesi
    t1_ayrim_ret_<UTC>.json yazar; EN_COK_TEKRAR_RET (3) redden sonra --tekrar hesaptan önce DUR, karar kullanıcının
    (§24.91 A'nın 3 yeni çalışma zamanı sınırı; D-018 m. 4).

Sürüm 5'te değişenler (§24.91; D-017 m. 3, m. 4, m. 14.1; kullanıcı kararları 16 Aralık 07:42–08:00, veriden önce;
okuma kuralı aynen):
  * λ değeri A1 ile aynı (kullanıcı kararı 08:00): her λ df dosyasının adındaki dizgeden ölçülür (lam_deger =
    float(lam_dizge)); olcum_A0B0_T4.py de böyle ölçer. Kanonik değer (lam) yalnızca eşleme ve okuma için. Sürüm 4 λ₁'i
    1/1024 ile ölçecekti; A1 0.000976562 ile ölçtü (float32'de farklı). referans: t1 ve referansın λ değeri aynı değilse DUR.
  * ayrım (a1) A1'in kendi üreticisiyle: olcum_A0B0_T4.py --asama olc, DUR_B3 λ'ları, alt süreçte, geçici klasöre (D-017
    m. 3 (a)). Sürüm 4 sürüm 10 yolunu bu süreçte koşuyordu; program ya da süreç farkı 'ortam_farki' sayılabilirdi.
  * ayrım tekrarı (kullanıcı kararı 07:42; D-017 Ek m. 1): ilk ayrım 'ortam_farki' ise --asama ayrim --tekrar yeni bir
    oturumda bir kez (t1_ayrim_2.json; birincisi silinmez; oturum kimliği farklı olmalı). İkisinde de 'ortam_farki' →
    yarim ve yeniden tabanlama; tekrarda başka karar → o kararın dalı (okuma §24.81 B (b)/(c)). Üçüncü ayrım yok.
  * referans: A1 klasöründe a1_j0.json zorunlu (ortam_J --asama a1_bagla); J0 kimliği t1 künyesindeki j0 ile aynı olmalı
    (D-017 m. 4.2).
  * yarim: j0_yeni yeniden=True ve onceki_j0.kimlik = T1'in J0 kimliği olmalı; J0 zorunlu alanları ortam_J ile aynı (yedi)
    (D-017 m. 4.3).
  * ayrim --iz <J2 iz dosyası> (isteğe bağlı): o oturumun a1_yolu kaydı betimsel olarak t1_ayrim*.json'a.

Sürüm 4'te değişenler (§24.90; kullanıcı kararları 16 Aralık 01:26–01:27; ölçüm, referans, ayrım, okuma aynen):
  * Ortam J0 kimliğiyle tanınır (ortam_J.j0_kimligi: liste.json'ın SHA-256'sı, ilk 16). olc --j0 <liste.json> (--kucuk
    dışında zorunlu; liste.json'un X'i bu oturumun jax'ı olmalı); künyeye `j0` (klasör, kimlik, X, tekerlek özeti).
  * yarim: --jax_yeni yerine --j0_yeni <X' J0'ının liste.json'u>. Koşul X' ≠ X yerine J0 kimlikleri farklı (X' = X
    olabilir: aynı jax, yeni J0 kaydı). tekerlekler_ayni betimsel. --onceki: bu oturumun J0 kimliği yarım kaydının
    j0_yeni'si olmalı. Karışık klasör denetimi J0 kimliğini de karşılaştırır.
  * (i): ayrım kararı 'ortam_farki' doğrudan §24.81 C (iii)'e gider ("iz kalıcı değişti"; J'nin yeni oturumlarda geçmesi
    beklenmez); ileti buna göre.

Sürüm 3'te değişenler (§24.87; kullanıcı kararı D-016 Ek m. 4; ölçüm, referans, ayrım ve okuma kuralı aynen):
  * --asama yarim: ayrım kararı 'ortam_farki' (§24.81 B (a1)) ve yeniden tabanlama (§24.81 C (iii)) dalında X ile ölçülmüş
    T1 klasörüne t1_yarim.json yazılır (bir kez; X' ≠ X). Hiçbir dosya silinmez. Yarım klasör ölçülmez, referansa, ayrıma
    ve okumaya girmez.
  * --asama olc --onceki <yarım klasör>: T1 X' ile BAŞTAN, yeni klasörde. t1_yarim.json'daki jax_yeni bu oturumun jax'ı
    olmalı. Künyeye `onceki` (yarım klasörün adı, X, t1_yarim.json özeti) yazılır; --onceki yoksa `onceki` None.
    Ayrım sayacı X' klasöründe yeniden başlar (t1_ayrim.json klasör başına bir kez). Bu yeniden koşu §24.81 C (ii)'nin
    sayacına girmez. İkinci yeniden tabanlama yok: `onceki` dolu bir klasör yarım sayılamaz (DUR; karar kullanıcının).
  * Bütünlük: klasörde başka jax sürümüyle ölçülmüş t1 dosyası varsa olc durur (X ve X' karışmaz).
  * Zorunlu künye alanına `onceki` eklendi (sürüm 3 dosyaları); t1_yarim.json'un zorunlu alanları ZORUNLU_YARIM.

Sürüm 2'de değişenler (§24.84 B):
  * A2: referans dosyası olmayan λ, eksik t1 dosyası, boş klasör, eksik zorunlu alan, eksik künye alanı → DUR (sürüm 1
    sessizce geçiyordu). Zorunlu alanlar dosya türü ve sürümü başına (ZORUNLU_T1, ZORUNLU_REF).
  * Künye: sürüm 1 alanları + `ortam` (kunye_ortak.ORTAK_ADLAR; CUDA eklentisi sürümü dahil). Referansla karşılaştırma
    kunye_ortak.karsilastir ile (aile 'ortak' ↔ 'olcum'; `aygit` alanının iki anlamı, D-015 m. 6 (c)).
  * B3 kararı t1_referans.json'a yazılır: birebir / kunye_farkli / DUR_B3. DUR_B3 dalı: --asama ayrim (§24.81 B; bir kez;
    eşik 1e-4).
  * --asama oku: §24.83'ün okuma kuralı.

Ölçüm (--asama olc)
  * Her λ'da df_lam<λ>.json'dan yalnızca üç genom okunur. Standart sınama o6_degerC.tam_kazanc (BAG_TOHUM 780–791,
    TAM = 3000, N_KLON = 100, üreme yok, bölünme benzetimi açık). Motor bayrakları: ic_gurultu None, yavru_durum None,
    say_duzelt kapalı; benzetim_sifirla üç kipte: 'yok' (None), 'hep', 'yari'.
  * Her λ ayrı dosya (t1_lam<λ>.json); var olan λ atlanır. Ekrana sonuç sayısı yazılmaz.
Denetim (§24.69 B1; ölçümden önce, her λ'da): bölünme benzetimi açık, yavru_durum None; derlenmiş işlevle 'yok'ta shed > 0,
  canlı sayısı ≤ N_KLON, 'hep' ve 'yari' son enerjisi 'yok'tan farklı. Biri tutmazsa durur.
Ortam (§24.79 A): --kucuk olmadan yalnızca 'gpu', 'Tesla T4' ve XLA_FLAGS deterministik.
Çıkış kodu: 0 geçti / okunabilir / yarım kaydı yazıldı; 2 DUR ya da "T1 okunmaz".
"""
import argparse, datetime, glob, hashlib, json, os, platform as _platform, sys, time
import numpy as np

SURUM = 7
BEKLENEN = {'o6_jax_e.py': 'b9907bbd15b17ebc', 'o6_degerC.py': '3e72c2be3898b961', 'o6_kademe1.py': '1cbec5d3da7f0aa3',
            'kunye_ortak.py': '5772753bcb2cde50'}
BEKLENEN_V10 = {'o6_jax_e_v10.py': 'feddeaec49eec69c', 'olcum_A0B0_T4.py': 'ce610a4905b0f14e'}   # yalnızca ayrim
REF_KOD = {'olcum_A0B0_T4.py': 'ce610a4905b0f14e', 'o6_jax_e_v10.py': 'feddeaec49eec69c'}   # referansın künyesinde olmalı
GENOMLAR = ('G_bellekli_genom', 'G_belleksiz_genom', 'G_ozgun_bellekli_genom')
OLCU = {'G_bellekli_genom': 'G_bellekli', 'G_belleksiz_genom': 'G_belleksiz', 'G_ozgun_bellekli_genom': 'G_ozgun'}
KIPLER = {'yok': None, 'hep': 'hep', 'yari': 'yari'}
LAMBDALAR = (1 / 1024, 1 / 256, 1 / 64, 1 / 16, 1 / 4, 1.0, 4.0)      # o6_degerC.LAMBDALAR (sınanır)
KILITLI = (1 / 256, 4.0)                                                # §24.35, §24.83 C1
LAM_TOLERANS = 1e-5
KART = 'Tesla T4'
DET_BAYRAK = '--xla_gpu_deterministic_ops=true'
KUNYE_KARSILASTIR = ('jax', 'kart', 'xla_flags')                        # ortak adlar (kunye_ortak); §24.79 B3
ZORUNLU_T1 = ('yok', 'hep', 'yari', 'kunye', 'lam', 'lam_deger', 'lam_dizge', 'girdi_ozet', 'denetim')   # t1, sürüm 5–6
ZORUNLU_KUNYE_T1 = ('surum', 'kod', 'ortam', 'kucuk', 'tohumlar', 'TAM', 'N_KLON', 'TOPLU', 'onceki', 'j0')
ZORUNLU_YARIM = ('durum', 'neden', 'jax_eski', 'jax_yeni', 'j0_eski', 'j0_yeni', 'ayrim_karari', 'kucuk', 'utc',
                 'surum')                                                                      # t1_yarim.json, sürüm 5
ZORUNLU_LISTE = ('X', 'python', 'utc', 'dosyalar', 'yeniden', 'onceki_j0', 'surum')       # J0 liste.json (ortam_J ile aynı)
ZORUNLU_A1J0 = ('j0_klasor', 'j0_kimligi', 'j1_dosya', 'j1_ozet', 'a1_baslama_utc', 'kosular', 'j2_a1_yolu', 'oturum', 'utc',
                'surum')                                                # ortam_J sürüm 4 ile aynı
ZORUNLU_J4 = ('j0_klasor', 'j0_kimligi', 'tur', 'oturum', 'kucuk', 'izler', 'kesik_ayni', 'j3_zaman', 'sonuc', 'utc',
              'surum')                                                  # J4 kaydı, ortam_J sürüm 5 ile aynı (§24.93)
BASTAN = 'j3_bastan.json'                                               # ortam_J ile aynı (§24.91)
AYRIM, AYRIM_2 = 't1_ayrim.json', 't1_ayrim_2.json'                                       # §24.81 B (a); tekrar §24.91
YARIM = 't1_yarim.json'
RET_ON = 't1_ayrim_ret_'                                                 # tekrarın oturum reddi (§24.92)
EN_COK_TEKRAR_RET = 3                                                   # §24.91 A: en çok 3 yeni çalışma zamanı
YARIM_NEDENI = ("§24.81 B (a1) ayrım kararı ortam_farki → iz kalıcı değişti (§24.90 (i)) → §24.81 C (iii) yeniden "
                "tabanlama; T1 X ile yarım, X' ile baştan (§24.87; D-016 Ek m. 4)")
ZORUNLU_REF = ('G_bellekli', 'G_belleksiz', 'G_ozgun', 'kunye', 'girdi_ozet', 'lam')  # olcum_lam*.json (ce610a…)
ESIK_B3 = 1e-4                                                          # §24.81 B (kullanıcı kararı)
EPS = 0.05                                                              # §24.64 F, §24.83 C2
T90 = 1.7958848187040433                                                # t(0,95; 11)
_GUNLUK = None


class Dur(Exception):
    pass


def ozet(yol):
    with open(yol, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()[:16]


def simdi():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')


def et(lam):
    return f'lam{lam:g}'


def satir(m):
    print(m, flush=True)
    if _GUNLUK:
        with open(_GUNLUK, 'a', encoding='utf-8') as f:
            f.write(m + '\n')


def eslem(x):
    es = [L for L in LAMBDALAR if abs(x - L) / L <= LAM_TOLERANS]
    if len(es) != 1:
        raise ValueError(f'λ {x!r}: {len(es)} kanonik eşleşme')
    return es[0]


def yukle(yol):
    with open(yol) as f:
        return json.load(f)


def zorunlu(d, alanlar, ad):
    eksik = [a for a in alanlar if a not in d]
    if eksik:
        raise Dur(f'{ad}: zorunlu alan eksik {eksik}')


def ortam_denetimi(o, kucuk):
    """o: ortak adlı ortam sözlüğü (kunye_ortak.ortam())."""
    if kucuk:
        return []
    h = []
    if o.get('platform') != 'gpu':
        h.append(f"platform {o.get('platform')!r}")
    if o.get('kart') != KART:
        h.append(f"kart {o.get('kart')!r} (beklenen {KART!r})")
    if DET_BAYRAK not in str(o.get('xla_flags', '')).split():
        h.append(f"XLA_FLAGS {o.get('xla_flags')!r} ({DET_BAYRAK} yok)")
    return h


def ayar(dc, lam, kucuk, kip):
    """Ölçüm ayarı: dc.params(λ) + sürüm 11 bayrakları (yalnızca benzetim_sifirla değişir)."""
    return dict(dc.params(lam, kucuk), ic_gurultu=None, yavru_durum=None, say_duzelt=False, benzetim_sifirla=KIPLER[kip])


def ayar_denetimi(p):
    """§24.69 B1, statik yarı."""
    h = []
    if not p.get('bolunme_benzetimi', False):
        h.append('bolunme_benzetimi kapalı (benzetim_sifirla sessizce etkisiz kalır)')
    if p.get('yavru_durum') is not None:
        h.append(f"yavru_durum {p.get('yavru_durum')!r} (T1'de None olmalı)")
    return h


def etkinlik(dc, oe, p, G, tohum):
    """Ölçümün derlenmiş işleviyle tek tohum, TAM adım. Döner: (shed, en çok canlı, son E)."""
    q = dict(p, nmax=dc.NMAX_TEST, condition='0'); f = dc._fn(q, dc.TAM)
    pos = oe.test_pos(q, tohum, dc.N_KLON) if q.get('test_baslangic') == 'karisik' else None
    s = oe.init_state(q, tohum, G_init=np.repeat(np.asarray(G, np.float32)[None], dc.N_KLON, 0), pos_init=pos)
    st = oe.stack_states([s] * dc.TOPLU)
    o, E, al, sh = (np.asarray(x) for x in f(st))
    return float(sh[0]), float(o[0][:, 0].max()), E[0]


def etkinlik_denetimi(dc, oe, lam, kucuk, G, tohum):
    """§24.69 B1, dinamik yarı. Döner: hata listesi."""
    h = []
    sh0, nmax0, E0 = etkinlik(dc, oe, ayar(dc, lam, kucuk, 'yok'), G, tohum)
    if not sh0 > 0:
        h.append("'yok' kipinde shed = 0: bölünme benzetimi çalışmadı (no_repro ya da bolunme_benzetimi)")
    if nmax0 > dc.N_KLON:
        h.append(f'canlı sayısı {nmax0} > N_KLON: üreme açık (no_repro değil)')
    for kip in ('hep', 'yari'):
        sh, nm, E = etkinlik(dc, oe, ayar(dc, lam, kucuk, kip), G, tohum)
        if np.array_equal(E, E0):
            h.append(f"'{kip}' kipinde son enerji 'yok' ile aynı: benzetim_sifirla etkisiz")
        if nm > dc.N_KLON:
            h.append(f"'{kip}' kipinde canlı sayısı > N_KLON")
    return h


def df_dosyalari(girdi):
    if not girdi or not os.path.isdir(girdi):
        raise Dur(f'girdi klasörü yok: {girdi!r}')
    out = {}
    for f in sorted(os.listdir(girdi)):
        if f.startswith('df_lam') and f.endswith('.json'):
            out[eslem(float(f[len('df_lam'):-len('.json')]))] = os.path.join(girdi, f)
    if not out:
        raise Dur(f'girdi klasöründe df_lam*.json yok: {girdi}')
    return out


def lam_dizgesi(yol):
    """df_lam<dizge>.json -> dizge (A1, olcum_A0B0_T4.py, λ'yı buradan alır; §24.91)."""
    return os.path.basename(yol)[len('df_lam'):-len('.json')]


def oturum_kimligi():
    """Oturum (çalışma zamanı makinesi) kimliği: Linux boot_id; okunamazsa None (§24.91, ayrım tekrarı)."""
    try:
        with open('/proc/sys/kernel/random/boot_id') as f:
            return f.read().strip() or None
    except OSError:
        return None


def kod_denetimi(d, beklenen):
    for f, h in beklenen.items():
        yol = os.path.join(d, f)
        if not os.path.exists(yol):
            raise Dur(f'{f} yok')
        if ozet(yol) != h:
            raise Dur(f'{f} özeti {ozet(yol)}, beklenen {h}')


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


def _zaman(x):
    return datetime.datetime.fromisoformat(x)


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


def yarim_denetimi(klasor):
    """§24.87: yarım sayılmış (X) klasör ölçülmez, referansa, ayrıma ve okumaya girmez."""
    if os.path.exists(os.path.join(klasor, YARIM)):
        raise Dur(f'{klasor}: {YARIM} var; bu T1 X ile yarım sayıldı (§24.87). Okunmaz; X\' ölçümü yeni klasörde '
                  f'(--asama olc --onceki {os.path.basename(os.path.normpath(klasor))})')


def onceki_kur(a, jax_simdi, j0_simdi):
    """--onceki: yarım X klasörünü denetler, künyeye yazılacak `onceki` sözlüğünü döndürür (§24.87)."""
    if not a.onceki:
        return None
    P = a.onceki
    if os.path.realpath(P) == os.path.realpath(a.cikti):
        raise Dur('--onceki ve --cikti aynı klasör: X\' ölçümü yeni klasörde')
    yp = os.path.join(P, YARIM)
    if not os.path.exists(yp):
        raise Dur(f'--onceki {P}: {YARIM} yok (önce --asama yarim; yalnızca §24.81 C (iii) dalında)')
    y = yukle(yp)
    zorunlu(y, ZORUNLU_YARIM, YARIM)
    if y['durum'] != 'yarim' or y['ayrim_karari'] != 'ortam_farki':
        raise Dur(f"{YARIM}: durum {y['durum']!r}, ayrım kararı {y['ayrim_karari']!r}")
    if y['jax_yeni'] != jax_simdi:
        raise Dur(f"{YARIM}: jax_yeni {y['jax_yeni']!r}, bu oturum {jax_simdi!r} (X' ile ölçülmeli)")
    if not j0_simdi or j0_simdi['kimlik'] != (y['j0_yeni'] or {}).get('kimlik'):
        raise Dur(f"{YARIM}: j0_yeni {(y['j0_yeni'] or {}).get('kimlik')!r}, bu oturumun J0'ı "
                  f"{(j0_simdi or {}).get('kimlik')!r} (X' J0'ıyla ölçülmeli; --j0)")
    if bool(y['kucuk']) != bool(a.kucuk):
        raise Dur(f"{YARIM}: kucuk={y['kucuk']} (bu çağrı {a.kucuk})")
    return dict(klasor=os.path.basename(os.path.normpath(P)), jax_eski=y['jax_eski'], jax_yeni=y['jax_yeni'],
                j0_eski=y['j0_eski']['kimlik'], j0_yeni=y['j0_yeni']['kimlik'], yarim_ozet=ozet(yp), neden=y['neden'])


def karisik_denetimi(cikti, jax_simdi, onceki, j0):
    """Bütünlük (§24.87): klasördeki t1 dosyaları başka bir jax sürümüyle ya da başka bir `onceki` ile ölçülmüşse durur
    (X ve X' karışmaz; sürdürülen ölçüm aynı koşunun devamı olmalı)."""
    if not os.path.isdir(cikti):
        return
    for f in sorted(os.listdir(cikti)):
        if f.startswith('t1_lam') and f.endswith('.json'):
            ku = yukle(os.path.join(cikti, f)).get('kunye') or {}
            j = (ku.get('ortam') or {}).get('jax')
            if j != jax_simdi:
                raise Dur(f'{f}: jax {j!r}, bu oturum {jax_simdi!r}; aynı klasörde iki jax sürümü olmaz (§24.87)')
            if 'onceki' not in ku or ku['onceki'] != onceki:
                raise Dur(f'{f}: `onceki` alanı bu çağrınınkiyle aynı değil (§24.87); aynı koşunun devamı değil')
            if 'j0' not in ku or ku['j0'] != j0:
                raise Dur(f'{f}: J0 kaydı bu çağrınınkiyle aynı değil (§24.90); aynı klasörde iki J0 olmaz')


def kunye_kur(dc, a, argv):
    import jax, jaxlib
    import kunye_ortak as ko
    dev = jax.devices()[0]
    d = os.path.dirname(os.path.abspath(__file__))
    return dict(tani='T1', surum=SURUM, motor_surumu=11, jax=jax.__version__,
                jaxlib=getattr(jaxlib, '__version__', None), numpy=np.__version__, python=_platform.python_version(),
                aygit=dev.platform, device_kind=getattr(dev, 'device_kind', '?'), xla_flags=os.environ.get('XLA_FLAGS', ''),
                matmul_hassasiyeti=str(jax.config.jax_default_matmul_precision), ortam=ko.ortam(),
                kod={f: ozet(os.path.join(d, f)) for f in BEKLENEN} | {'tani_T1.py': ozet(os.path.abspath(__file__))},
                argv=list(argv), TAM=dc.TAM, N_KLON=dc.N_KLON, TOPLU=dc.TOPLU, tohumlar=list(dc.BAG_TOHUM),
                kipler=dict(KIPLER), kucuk=bool(a.kucuk), onceki=None, j0=None, baslama_utc=simdi())


def _yukle_motor(a):
    d = os.path.dirname(os.path.abspath(__file__))
    kod_denetimi(d, BEKLENEN)
    import o6_jax_e as oe
    import o6_degerC as dc
    if dc.LAMBDALAR != LAMBDALAR:
        raise Dur('o6_degerC.LAMBDALAR beklenen yedi λ değil')
    if a.kucuk:
        dc.KISA, dc.TAM, dc.N_KLON = 60, 120, 30
    return d, oe, dc


# ------------------------------------------------------------------ ölçüm
def olc(a, argv):
    d, oe, dc = _yukle_motor(a)
    kunye = kunye_kur(dc, a, argv)
    h = ortam_denetimi(kunye['ortam'], a.kucuk)
    if h:
        raise Dur('ortam denetimi geçmedi (§24.79 A): ' + '; '.join(h))
    o = kunye['ortam']
    if os.path.isdir(a.cikti):
        yarim_denetimi(a.cikti)
    if a.j0:
        kunye['j0'] = j0_oku(a.j0)
        if not a.kucuk and kunye['j0']['X'] != o['jax']:
            raise Dur(f"J0 kaydının X'i {kunye['j0']['X']!r}, bu oturumun jax'ı {o['jax']!r} (§24.90)")
    elif not a.kucuk:
        raise Dur('--j0 gerekli: ölçüm J0 kaydına bağlanır (ortam_J liste.json; §24.90)')
    kunye['onceki'] = onceki_kur(a, o['jax'], kunye['j0'])
    karisik_denetimi(a.cikti, o['jax'], kunye['onceki'], kunye['j0'])
    if kunye['onceki']:
        satir(f"yeniden tabanlama (§24.87, §24.90): T1 baştan, X' = {o['jax']} (J0 {kunye['onceki']['j0_yeni']}); yarım X "
              f"klasörü {kunye['onceki']['klasor']} (X = {kunye['onceki']['jax_eski']}, J0 {kunye['onceki']['j0_eski']})")
    satir(f"jax {o['jax']}, jaxlib {o['jaxlib']}, kart {o['kart']} ({o['platform']}), XLA_FLAGS '{o['xla_flags']}', "
          f"kod {kunye['kod']}")
    os.makedirs(a.cikti, exist_ok=True)
    dosyalar = df_dosyalari(a.girdi)
    if a.lambdalar:
        lams = [eslem(float(x)) for x in a.lambdalar.split(',')]
    else:
        if not a.kucuk and sorted(dosyalar) != sorted(LAMBDALAR):
            raise Dur(f'girdide yedi λ yok: {[et(x) for x in sorted(dosyalar)]}')
        lams = sorted(dosyalar)
    eksik = [et(L) for L in lams if L not in dosyalar]
    if eksik:
        raise Dur(f'df_lam dosyası yok: {eksik}')
    t0 = time.time()
    for lam in lams:
        dizge = lam_dizgesi(dosyalar[lam]); deger = float(dizge)   # A1 ile aynı λ değeri (§24.91)
        hedef = os.path.join(a.cikti, f't1_{et(lam)}.json')
        if os.path.exists(hedef):
            satir(f'[{et(lam)}] var, atlandı'); continue
        dd = yukle(dosyalar[lam])
        zorunlu(dd, GENOMLAR, os.path.basename(dosyalar[lam]))
        genom = {k: np.asarray(dd[k], np.float32) for k in GENOMLAR}   # yalnızca genomlar okunur
        del dd
        hatalar = [x for kip in KIPLER for x in ayar_denetimi(ayar(dc, deger, a.kucuk, kip)) if kip != 'yok']
        hatalar += etkinlik_denetimi(dc, oe, deger, a.kucuk, genom['G_bellekli_genom'], dc.BAG_TOHUM[0])
        if hatalar:
            raise Dur(f'[{et(lam)}] T1 denetimi (§24.69 B1): ' + '; '.join(hatalar))
        satir(f'[{et(lam)}] denetim geçti (bölünme benzetimi çalışıyor, üreme yok, benzetim_sifirla etkili)')
        sonuc = {kip: {OLCU[k]: dc.tam_kazanc(ayar(dc, deger, a.kucuk, kip), genom[k], dc.BAG_TOHUM).tolist()
                       for k in GENOMLAR} for kip in KIPLER}
        sonuc.update(kunye=kunye, lam=lam, lam_deger=deger, lam_dizge=dizge, girdi=os.path.basename(dosyalar[lam]),
                     girdi_ozet=ozet(dosyalar[lam]), denetim='gecti', bitis_utc=simdi())
        tmp = hedef + '.tmp'
        with open(tmp, 'w') as f:
            json.dump(sonuc, f, ensure_ascii=False)
        os.replace(tmp, hedef)
        satir(f'[{et(lam)}] bitti ({(time.time() - t0) / 60:.1f} dk)')   # sayı yazılmaz (körlük)
    satir('bitti')
    return 0


# ------------------------------------------------------------------ t1 dosyaları (A2)
def t1_dosyalari(cikti, kucuk):
    """{λ: t1 sözlüğü}. Boş klasör, eksik λ (yedi λ; --kucuk dışında), eksik alan → Dur."""
    if not os.path.isdir(cikti):
        raise Dur(f't1 klasörü yok: {cikti}')
    out = {}
    for f in sorted(os.listdir(cikti)):
        if f.startswith('t1_lam') and f.endswith('.json'):
            t1 = yukle(os.path.join(cikti, f))
            zorunlu(t1, ZORUNLU_T1, f)
            zorunlu(t1['kunye'], ZORUNLU_KUNYE_T1, f + ' künye')
            if t1['kunye']['surum'] != SURUM:
                raise Dur(f"{f}: tani_T1 sürümü {t1['kunye']['surum']} (beklenen {SURUM})")
            if t1['denetim'] != 'gecti':
                raise Dur(f'{f}: denetim {t1["denetim"]!r}')
            if bool(t1['kunye']['kucuk']) != bool(kucuk):
                raise Dur(f'{f}: kucuk={t1["kunye"]["kucuk"]} (bu çağrı {kucuk})')
            for kip in KIPLER:
                zorunlu(t1[kip], tuple(OLCU.values()), f'{f} {kip}')
            if float(t1['lam_dizge']) != t1['lam_deger'] or eslem(t1['lam_deger']) != eslem(float(t1['lam'])):
                raise Dur(f'{f}: lam, lam_deger ve lam_dizge tutarsız')
            out[eslem(float(t1['lam']))] = t1
    if not out:
        raise Dur(f't1 klasöründe t1_lam*.json yok: {cikti}')
    if not kucuk and sorted(out) != sorted(LAMBDALAR):
        raise Dur(f'yedi λ yok: {[et(x) for x in sorted(out)]}')
    return out


# ------------------------------------------------------------------ referansla birebirlik (§24.79 B3; §24.81 B)
def a1_j0_denetimi(ref, t1s):
    """§24.91 (D-017 m. 4.2): A1 klasörü J0'a a1_j0.json ile bağlı ve J0 kimliği t1'inkiyle aynı olmalı."""
    y = os.path.join(ref, 'a1_j0.json')
    if not os.path.exists(y):
        raise Dur(f'referans klasöründe a1_j0.json yok (ortam_J --asama a1_bagla; §24.91): {ref}')
    b = yukle(y)
    zorunlu(b, ZORUNLU_A1J0, 'a1_j0.json')
    for lam, t1 in t1s.items():
        j = t1['kunye']['j0']
        if not j or j.get('kimlik') != b['j0_kimligi']:
            raise Dur(f"{et(lam)}: A1'in J0'ı {b['j0_klasor']} ({b['j0_kimligi']}), t1'in {(j or {}).get('klasor')} "
                      f"({(j or {}).get('kimlik')}); referans bu J0'ın A1 ölçümü olmalı (§24.91)")
    kapsam = {x for k in b['kosular'] for x in k.get('lambdalar', [])}
    return dict(b, ozet=ozet(y)), kapsam


def referans(a):
    import kunye_ortak as ko
    yarim_denetimi(a.cikti)
    t1s = t1_dosyalari(a.cikti, a.kucuk)
    if not a.referans or not os.path.isdir(a.referans):
        raise Dur(f'referans klasörü yok: {a.referans!r}')
    a1j, kapsam = a1_j0_denetimi(a.referans, t1s)
    sonuc, kararlar = {}, []
    for lam, t1 in sorted(t1s.items()):
        yr = os.path.join(a.referans, f'olcum_{et(lam)}.json')
        if not os.path.exists(yr):
            raise Dur(f'{et(lam)}: referans dosyası yok ({yr})')
        if os.path.basename(yr) not in kapsam:
            raise Dur(f'{et(lam)}: {os.path.basename(yr)} a1_j0.json\'un ölçüm parçalarında yok (a1_bagla\'dan sonra ölçülmüş ya '
                      f'da eklenmiş; J0 ve J1 bağı yok; §24.92)')
        r = yukle(yr)
        zorunlu(r, ZORUNLU_REF, os.path.basename(yr))
        rk = r['kunye'].get('kod') or {}
        yanlis = {f: rk.get(f) for f, h in REF_KOD.items() if rk.get(f) != h}
        if yanlis:
            raise Dur(f'{et(lam)}: referansın kodu beklenen değil {yanlis} (olcum_A0B0_T4.py, sürüm 10)')
        if bool(r['kunye'].get('kucuk')) != bool(t1['kunye']['kucuk']):
            raise Dur(f'{et(lam)}: referans ve t1 kucuk alanı farklı')
        if r['girdi_ozet'] != t1['girdi_ozet']:
            raise Dur(f'{et(lam)}: girdi özeti referanstan farklı')
        if float(r['lam']) != t1['lam_deger']:
            raise Dur(f"{et(lam)}: referansın λ değeri {r['lam']!r}, t1'in {t1['lam_deger']!r} (aynı değerle ölçülmeli; §24.91)")
        try:
            fark_k = ko.karsilastir(t1['kunye'], 'ortak', r['kunye'], 'olcum', KUNYE_KARSILASTIR)
        except ko.EksikKunye as e:
            raise Dur(f'{et(lam)}: {e}')
        bir = {k: bool(np.array_equal(np.asarray(t1['yok'][k], np.float64), np.asarray(r[k], np.float64)))
               for k in OLCU.values()}
        fark = {k: float(np.max(np.abs(np.asarray(t1['yok'][k], float) - np.asarray(r[k], float))))
                for k in OLCU.values()}
        k_l = 'kunye_farkli' if fark_k else ('birebir' if all(bir.values()) else 'DUR_B3')
        kararlar.append(k_l)
        sonuc[et(lam)] = dict(karar=k_l, birebir=bir, en_buyuk_mutlak_fark=fark, kunye_farkli_alanlar=fark_k,
                              kunye_t1=ko.normal(t1['kunye'], 'ortak'), kunye_referans=ko.normal(r['kunye'], 'olcum'))
        satir(f"[{et(lam)}] 'yok' kipi referansla birebir: {all(bir.values())}; künye (jax, kart, XLA_FLAGS) aynı: "
              f"{not fark_k}")
    karar = 'DUR_B3' if 'DUR_B3' in kararlar else 'kunye_farkli' if 'kunye_farkli' in kararlar else 'birebir'
    with open(os.path.join(a.cikti, 't1_referans.json'), 'w') as f:
        json.dump(dict(karar=karar, tablo=sonuc, a1_j0=a1j, utc=simdi(), surum=SURUM), f, ensure_ascii=False, indent=1)
    if karar == 'DUR_B3':
        satir(f'DUR (§24.79 B3): künyesi aynı olduğu hâlde birebir olmayan λ: '
              f'{[k for k, v in sonuc.items() if v["karar"] == "DUR_B3"]}; sonraki adım --asama ayrim (§24.81 B), bir kez')
        return 2
    if karar == 'kunye_farkli':
        satir('referansın künyesi (jax, kart, XLA_FLAGS) farklı: T1 okunmaz (§24.83 A1); referans §24.78 A1 ölçümü olmalı')
        return 2
    satir(f'referans karşılaştırması: {len(sonuc)} λ birebir')
    return 0


def _df(a, b):
    """o6_degerC._df / olcum_A0B0_T4.df_tanim ile aynı tanım (R15-1)."""
    if a > 0:
        return (a - max(b, 0.0)) / a
    return float('-inf') if b > 0 else float('nan')


def a1_uret(d, girdi, dizgeler, kucuk):
    """(a1) A1'in kendi üreticisiyle (§24.91; D-017 m. 3 (a)): olcum_A0B0_T4.py --asama olc, alt süreçte (ortam değişkenleri,
    XLA_FLAGS dahil, aktarılır), geçici klasöre. Döner: ({dizge: üç G dizisi}, üreticinin künyesi)."""
    import subprocess, tempfile, shutil
    tmp = tempfile.mkdtemp()
    try:
        r = subprocess.run([sys.executable, 'olcum_A0B0_T4.py', '--asama', 'olc', '--girdi', os.path.abspath(girdi),
                            '--cikti', tmp, '--lambdalar', ','.join(dizgeler)] + (['--kucuk'] if kucuk else []),
                           cwd=d, capture_output=True, text=True)
        if r.returncode != 0:
            raise Dur(f'(a1) olcum_A0B0_T4.py başarısız: {(r.stdout + r.stderr)[-400:]}')
        out, ku = {}, None
        for dz in dizgeler:
            o = yukle(os.path.join(tmp, f'olcum_lam{float(dz):g}.json'))
            zorunlu(o, ZORUNLU_REF, f'(a1) olcum_lam{float(dz):g}.json')
            out[dz] = {k: o[k] for k in OLCU.values()}
            ku = o['kunye']
        return out, ku
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def ayrim_oturumu(a, t1s, o, oturum):
    """§24.92 (D-018 m. 3.2): ayrım oturumu T1'in J0'ıyla kurulmuş ve bu oturumda J1 geçmiş, J2 yazılmış olmalı; sürüm 7
    (§24.93): bu oturumun son J4 kaydı GEÇTİ ve bu oturumun J2 izlerini kapsıyor. Hesaptan önce;
    bütünlük DUR'u (ayrım hakkı harcanmaz). Döner: kayda girecek sözlük."""
    j0 = j0_oku(a.j0)
    t1j0 = {(t1['kunye']['j0'] or {}).get('kimlik') for t1 in t1s.values()}
    if t1j0 != {j0['kimlik']}:
        raise Dur(f"--j0 kimliği {j0['kimlik']}, T1'in J0'ı {sorted(map(str, t1j0))}: ayrım T1'in J0'ıyla kurulmuş oturumda (§24.92)")
    if j0['X'] != o.get('jax'):
        raise Dur(f"J0'ın X'i {j0['X']!r}, bu oturumun jax'ı {o.get('jax')!r}: kurulum tutmamış (Hücre K; §24.92)")
    if not oturum:
        raise Dur('oturum kimliği (boot_id) okunamadı: ayrım oturumu J1\'e bağlanamaz (§24.92)')
    jk = os.path.join(a.jkok, j0['klasor'])
    j1 = []
    for f in sorted(glob.glob(os.path.join(jk, 'j1_*.json'))):
        d = yukle(f)
        if (d.get('oturum') == oturum and d.get('gecti') is True and d.get('j0_kimligi') == j0['kimlik']
                and (d.get('ortam') or {}).get('jax') == o.get('jax')):
            j1.append(f)
    if not j1:
        raise Dur(f"{jk}: bu oturumda ({oturum}) geçmiş, bu J0'ın ve jax {o.get('jax')} ile bir J1 kaydı yok (Hücre K ve B; "
                  f"§24.91 A, §24.92)")
    j2 = [f for f in sorted(glob.glob(os.path.join(jk, 'tur*', 'iz_2*.json'))) if yukle(f).get('oturum') == oturum]
    if not j2:
        raise Dur(f'{jk}: bu oturumda ({oturum}) J2 izi yok (Hücre B; §24.91 A, §24.92)')
    for f in j2:                                                        # D-019 m. 5.1 (§24.93)
        z = yukle(f)
        if z.get('j0_kimligi') != j0['kimlik'] or bool(z.get('kucuk')) != bool(a.kucuk):
            raise Dur(f"{os.path.relpath(f, jk)}: J2 izinin J0'ı {z.get('j0_kimligi')} / kucuk {z.get('kucuk')} (beklenen "
                      f"{j0['kimlik']} / {bool(a.kucuk)}; §24.93)")
    j4 = j4_denetimi(jk, j0['kimlik'], oturum, a.kucuk)                 # §24.93: bu oturumda J4 GEÇTİ
    return dict(j0=j0, j1=dict(dosya=os.path.basename(j1[-1]), ozet=ozet(j1[-1])),
                j2_izleri=[os.path.relpath(f, jk) for f in j2], j4=j4)


def ayrim(a):
    """§24.81 B (a): aynı oturumda sürüm 10 ↔ referans (a1, A1'in üreticisiyle), sürüm 11 'yok' ↔ t1 (a2), ΔF farkı (a3).
    Bir kez; ilk karar 'ortam_farki' ise --tekrar ile yeni oturumda bir kez daha (§24.91)."""
    yarim_denetimi(a.cikti)
    rp = os.path.join(a.cikti, 't1_referans.json')
    if not os.path.exists(rp):
        raise Dur('t1_referans.json yok: önce --asama referans')
    rr = yukle(rp)
    if rr.get('karar') != 'DUR_B3':
        raise Dur(f"ayrım yalnızca DUR_B3 dalında koşulur (t1_referans karar {rr.get('karar')!r})")
    ilk_yol = os.path.join(a.cikti, AYRIM)
    oturum = oturum_kimligi()
    ilk = None
    if a.tekrar:
        if not os.path.exists(ilk_yol):
            raise Dur(f'--tekrar: {AYRIM} yok (önce ilk ayrım)')
        ilk = yukle(ilk_yol)
        if ilk.get('karar') != 'ortam_farki':
            raise Dur(f"--tekrar yalnızca ilk ayrım 'ortam_farki' iken (ilk karar {ilk.get('karar')!r}; §24.91)")
        hedef = os.path.join(a.cikti, AYRIM_2)
        if os.path.exists(hedef):
            raise Dur(f'{AYRIM_2} var: ayrım tekrarı bir kez; üçüncü ayrım yok (§24.91)')
        retler = sorted(glob.glob(os.path.join(a.cikti, RET_ON + '*.json')))
        if len(retler) >= EN_COK_TEKRAR_RET:
            raise Dur(f'--tekrar {len(retler)} kez oturum yüzünden reddedildi (en çok {EN_COK_TEKRAR_RET}; §24.91 A): karar '
                      f'kullanıcının')
        if oturum is None or ilk.get('oturum') is None or oturum == ilk.get('oturum'):
            with open(os.path.join(a.cikti, f"{RET_ON}{simdi().replace(':', '').replace('+0000', 'Z')}.json"), 'w') as f:
                json.dump(dict(oturum=oturum, ilk_oturum=ilk.get('oturum'), utc=simdi(), surum=SURUM), f)
            raise Dur(f"--tekrar yeni bir oturumda (J1 + J2 geçen) koşulur: oturum kimliği {oturum!r}, ilk ayrımınki "
                      f"{ilk.get('oturum')!r} (§24.91); ret {len(retler) + 1}/{EN_COK_TEKRAR_RET} kaydedildi")
    else:
        hedef = ilk_yol
        if os.path.exists(hedef):
            ek = '; ilk karar ortam_farki: yeni oturumda --tekrar (bir kez)' if yukle(hedef).get('karar') == 'ortam_farki' else ''
            raise Dur(f'{AYRIM} var: ayrım koşusu bir kez yapılır (§24.81 B); yeniden koşulmaz{ek}')
    d, oe, dc = _yukle_motor(a)
    kod_denetimi(d, BEKLENEN_V10)
    import kunye_ortak as ko
    o = ko.ortam()
    h = ortam_denetimi(o, a.kucuk)
    if h:
        raise Dur('ortam denetimi geçmedi (§24.79 A): ' + '; '.join(h))
    t1s = t1_dosyalari(a.cikti, a.kucuk)
    oturum_kaydi = ayrim_oturumu(a, t1s, o, oturum)
    lams = [lam for lam in sorted(t1s) if rr['tablo'][et(lam)]['karar'] == 'DUR_B3']
    for lam in lams:
        dosya = os.path.join(a.girdi, f"df_lam{t1s[lam]['lam_dizge']}.json")
        if not os.path.exists(dosya) or ozet(dosya) != t1s[lam]['girdi_ozet']:
            raise Dur(f'{et(lam)}: girdi özeti t1 ile aynı değil')
    v10s, a1_kunye = a1_uret(d, a.girdi, [t1s[lam]['lam_dizge'] for lam in lams], a.kucuk)
    tablo = {}
    for lam in lams:
        t1 = t1s[lam]
        r = yukle(os.path.join(a.referans, f'olcum_{et(lam)}.json'))
        dosya = os.path.join(a.girdi, f"df_lam{t1['lam_dizge']}.json")
        dd = yukle(dosya); genom = {k: np.asarray(dd[k], np.float32) for k in GENOMLAR}; del dd
        v10 = v10s[t1['lam_dizge']]
        v11 = {OLCU[k]: dc.tam_kazanc(ayar(dc, t1['lam_deger'], a.kucuk, 'yok'), genom[k], dc.BAG_TOHUM).tolist()
               for k in GENOMLAR}
        a1 = all(v10[k] == r[k] for k in OLCU.values())
        a2 = all(v11[k] == t1['yok'][k] for k in OLCU.values())
        m = {k: float(np.mean(v)) for k, v in v10.items()}; n = {k: float(np.mean(v)) for k, v in v11.items()}
        dF = abs(_df(n['G_bellekli'], n['G_belleksiz']) - _df(m['G_bellekli'], m['G_belleksiz']))
        dFo = abs(_df(n['G_ozgun'], n['G_belleksiz']) - _df(m['G_ozgun'], m['G_belleksiz']))
        tablo[et(lam)] = dict(a1_v10_referansla_birebir=a1, a2_v11_t1_ile_birebir=a2, dF_fark=dF, dF_ozgun_fark=dFo)
    if not all(v['a1_v10_referansla_birebir'] for v in tablo.values()):
        karar = 'ortam_farki'              # A1'in programı bu oturumda A1'i vermiyor (§24.90 (i), §24.91)
    elif not all(v['a2_v11_t1_ile_birebir'] for v in tablo.values()):
        karar = 'yeniden_uretilemedi'      # bütünlük DUR (§24.81 E)
    elif all(np.isfinite(v['dF_fark']) and np.isfinite(v['dF_ozgun_fark']) and v['dF_fark'] <= ESIK_B3
             and v['dF_ozgun_fark'] <= ESIK_B3 for v in tablo.values()):
        karar = 'program_farki_esik_alti'
    else:
        karar = 'program_farki_esik_ustu'
    iz = None
    if a.iz:
        z = yukle(a.iz)
        iz = dict(dosya=os.path.basename(a.iz), ozet=ozet(a.iz), a1_yolu=(z.get('iz') or {}).get('a1_yolu'),
                  ayrinti=(z.get('ayrinti') or {}).get('a1_yolu'), j0_kimligi=z.get('j0_kimligi'))
    a1u = {k: a1_kunye.get(k) for k in ('jax', 'device_kind', 'xla_flags', 'kod', 'kucuk')}
    with open(hedef, 'w') as f:
        json.dump(dict(karar=karar, esik=ESIK_B3, tablo=tablo, ortam=o, a1_ureticisi=a1u, oturum=oturum,
                       tekrar=bool(a.tekrar), ilk_karar=(ilk or {}).get('karar'), iz=iz, utc=simdi(), surum=SURUM,
                       **oturum_kaydi), f,
                  ensure_ascii=False, indent=1)
    satir(f"ayrım{' tekrarı' if a.tekrar else ''} (§24.81 B, §24.91): {karar}")
    if karar == 'ortam_farki' and not a.tekrar:
        satir("ortam_farki: yeni bir oturumda (J1 + J2 geçen) bir kez --asama ayrim --tekrar (§24.91); ikisinde de "
              "ortam_farki → §24.81 C (iii) yeniden tabanlama (§24.90 (i))")
    elif karar == 'ortam_farki':
        satir("ortam_farki iki kez: iz kalıcı değişti sayılır (§24.90 (i)) → §24.81 C (iii) yeniden tabanlama (yeni J0, J3, "
              "A1); T1 bu klasörde --asama yarim ile yarım sayılır")
    elif a.tekrar:
        satir(f"tekrarda (a1) tuttu: ilk fark oturuma özgü sayılır (kayıtta); karar {karar} dalına göre (§24.81 B (b)/(c))")
    return 0 if karar == 'program_farki_esik_alti' else 2


def son_ayrim(cikti):
    """Okuma ve yarım için geçerli ayrım kararı (§24.91). Döner: (karar, not)."""
    ap_ = os.path.join(cikti, AYRIM)
    if not os.path.exists(ap_):
        raise Dur('DUR_B3: önce --asama ayrim (§24.81 B)')
    k1 = yukle(ap_).get('karar')
    if k1 != 'ortam_farki':
        return k1, None
    a2 = os.path.join(cikti, AYRIM_2)
    if not os.path.exists(a2):
        raise Dur("ilk ayrım ortam_farki: yeni oturumda --asama ayrim --tekrar (bir kez; §24.91)")
    k2 = yukle(a2).get('karar')
    return k2, ('ilk ayrım ortam_farki, tekrarda (a1) tuttu: ilk fark oturuma özgü' if k2 != 'ortam_farki' else None)


# ------------------------------------------------------------------ yeniden tabanlama dalı (§24.87)
def yarim(a):
    """§24.81 B (a1) → C (iii): X ile ölçülmüş T1 klasörüne t1_yarim.json yazar (bir kez). Hiçbir dosya silinmez."""
    yp = os.path.join(a.cikti, YARIM)
    if os.path.exists(yp):
        raise Dur(f'{YARIM} var: yarım kaydı bir kez yazılır (§24.87)')
    t1s = t1_dosyalari(a.cikti, a.kucuk)
    if any(t1['kunye']['onceki'] for t1 in t1s.values()):
        raise Dur('bu T1 zaten yeniden tabanlamadan sonra ölçüldü: ikinci yeniden tabanlama yok; bütün T koşuları ve '
                  'zincir durur, karar kullanıcının (§24.81 C (iii), §24.87)')
    ap_ = os.path.join(a.cikti, AYRIM)
    if not os.path.exists(ap_):
        raise Dur('t1_ayrim.json yok: yarım yalnızca ayrım kararı ortam_farki iken (§24.81 B (a1), §24.87)')
    ka = yukle(ap_).get('karar')
    if ka != 'ortam_farki':
        raise Dur(f'ayrım kararı {ka!r}: yarım yalnızca ortam_farki dalında (§24.87)')
    a2 = os.path.join(a.cikti, AYRIM_2)
    if not os.path.exists(a2):
        raise Dur(f"{AYRIM_2} yok: yarım ancak ayrım tekrarı da ortam_farki iken (§24.91; --asama ayrim --tekrar)")
    ka2 = yukle(a2).get('karar')
    if ka2 != 'ortam_farki':
        raise Dur(f'ayrım tekrarının kararı {ka2!r}: yarım yalnızca iki ayrım da ortam_farki iken (§24.91)')
    jaxlar = {t1['kunye']['ortam'].get('jax') for t1 in t1s.values()}
    if len(jaxlar) != 1 or None in jaxlar:
        raise Dur(f'T1 dosyalarının jax sürümü tek değil: {sorted(map(str, jaxlar))}')
    X = jaxlar.pop()
    j0lar = {json.dumps(t1['kunye']['j0'], sort_keys=True) for t1 in t1s.values()}
    if len(j0lar) != 1 or any(t1['kunye']['j0'] is None for t1 in t1s.values()):
        raise Dur('T1 dosyalarının J0 kaydı tek değil ya da yok (§24.90)')
    j0_eski = next(iter(t1s.values()))['kunye']['j0']
    j0_yeni = j0_oku(a.j0_yeni)
    if j0_yeni['kimlik'] == j0_eski['kimlik']:
        raise Dur(f"--j0_yeni: J0 kimliği {j0_yeni['kimlik']} T1'inkiyle aynı; X' yeni bir J0 kaydı olmalı (§24.90)")
    if j0_yeni['yeniden'] is not True or (j0_yeni['onceki_j0'] or {}).get('kimlik') != j0_eski['kimlik']:
        raise Dur(f"--j0_yeni: yeniden={j0_yeni['yeniden']!r}, onceki_j0 {(j0_yeni['onceki_j0'] or {}).get('kimlik')!r}; "
                  f"yeniden tabanlama J0'ı (--yeniden) ve önceki J0'ı T1'inki ({j0_eski['kimlik']}) olmalı (§24.91)")
    kayit = dict(durum='yarim', neden=YARIM_NEDENI, jax_eski=X, jax_yeni=j0_yeni['X'], j0_eski=j0_eski, j0_yeni=j0_yeni,
                 tekerlekler_ayni=j0_yeni['tekerlek_ozeti'] == j0_eski['tekerlek_ozeti'], ayrim_karari=ka,
                 kucuk=bool(a.kucuk), lambdalar=[et(L) for L in sorted(t1s)], utc=simdi(), surum=SURUM)
    with open(yp, 'w') as f:
        json.dump(kayit, f, ensure_ascii=False, indent=1)
    satir(f"T1 (X = {X}, J0 {j0_eski['kimlik']}) yarım sayıldı (§24.87, §24.90); X' = {j0_yeni['X']} (J0 "
          f"{j0_yeni['klasor']}, {j0_yeni['kimlik']}; tekerlekler aynı: {kayit['tekerlekler_ayni']}) ile yeni klasörde "
          f"baştan: --asama olc --j0 <X' liste.json> --onceki {os.path.basename(os.path.normpath(a.cikti))}")
    return 0


# ------------------------------------------------------------------ okuma kuralı (§24.83)
def _jack(stat, diziler):
    """Eşleşmiş jackknife-t %90: bir tohum bütün dizilerden birlikte çıkarılır. stat: ortalamalar sözlüğü → sayı."""
    X = {k: np.asarray(v, float) for k, v in diziler.items()}; n = len(next(iter(X.values())))
    D = stat({k: v.mean() for k, v in X.items()})
    m = ~np.eye(n, dtype=bool)
    Dj = np.array([stat({k: v[r].mean() for k, v in X.items()}) for r in m])
    if not np.isfinite(D) or not np.all(np.isfinite(Dj)):
        return float(D), float('nan'), [float('nan')] * 2
    se = float(np.sqrt((n - 1) / n * ((Dj - Dj.mean()) ** 2).sum()))
    return float(D), se, [float(D - T90 * se), float(D + T90 * se)]


def sinif(Gm_yok, Gm_hep, ga):
    """§24.83 C2 (sırayla)."""
    if Gm_hep <= 0 < Gm_yok:
        return 'yasanamaz'
    if Gm_yok <= 0 or not np.all(np.isfinite(ga)):
        return 'tanimsiz'
    if -EPS <= ga[0] and ga[1] <= EPS:
        return 'esdeger'
    if ga[1] < 0:
        return 'dustu'
    if ga[0] > 0:
        return 'artti'
    return 'belirsiz'


OKUMA = {'dustu': "A2'nin öngörüsüyle uyumlu (bölünmede bellek kaybı ΔF'yi düşürüyor)",
         'yasanamaz': "A2'nin öngörüsüyle uyumlu (sıfırlamayla bellekli yaşanamaz)",
         'esdeger': "A1'in öngörüsüyle uyumlu (ΔF az değişti; ±0,05 içinde)",
         'artti': 'iki öngörüyle de uyumsuz (raporlanır; yorum ölçüt tartışmasında)',
         'belirsiz': 'ayırt edilmedi', 'tanimsiz': 'ayırt edilmedi (tanımsız)'}


def lam_oku(t1):
    y, hp, yr = t1['yok'], t1['hep'], t1['yari']
    out = {}
    for km, ad in (('G_bellekli', ''), ('G_ozgun', '_ozgun')):
        dz = dict(my=y[km], mh=hp[km], mr=yr[km], ny=y['G_belleksiz'], nh=hp['G_belleksiz'], nr=yr['G_belleksiz'])
        tab = lambda s: _df(s['my'], s['ny'])
        Dm = _jack(lambda s: _df(s['mh'], s['ny']) - _df(s['my'], s['ny']), dz)
        D2 = _jack(lambda s: _df(s['mh'], s['nh']) - _df(s['my'], s['ny']), dz)
        Dr = _jack(lambda s: _df(s['mr'], s['ny']) - _df(s['my'], s['ny']), dz)
        D2r = _jack(lambda s: _df(s['mr'], s['nr']) - _df(s['my'], s['ny']), dz)
        mm = {k: float(np.mean(v)) for k, v in dz.items()}
        out['dF' + ad] = dict(dF_yok=tab(mm), dF_sifir_m=_df(mm['mh'], mm['ny']), dF_sifir=_df(mm['mh'], mm['nh']),
                              dF_yari_m=_df(mm['mr'], mm['ny']), dF_yari=_df(mm['mr'], mm['nr']),
                              D_m=dict(D=Dm[0], SE=Dm[1], GA90=Dm[2], sinif=sinif(mm['my'], mm['mh'], Dm[2])),
                              D_2=dict(D=D2[0], SE=D2[1], GA90=D2[2]), D_yari_m=dict(D=Dr[0], SE=Dr[1], GA90=Dr[2]),
                              D_yari_2=dict(D=D2r[0], SE=D2r[1], GA90=D2r[2]))
    aile = {}
    for ad, k in (('bellekli', 'G_bellekli'), ('belleksiz', 'G_belleksiz'), ('ozgun', 'G_ozgun')):
        for kip in ('hep', 'yari'):
            g = _jack(lambda s: (s['k'] - s['y']) / abs(s['y']) if s['y'] != 0 else float('nan'),
                      dict(k=t1[kip][k], y=y[k]))
            aile[f'{ad}_{kip}'] = dict(g=g[0], SE=g[1], GA90=g[2])
    out['aile_degisimi'] = aile
    return out


def oku(a):
    yarim_denetimi(a.cikti)
    t1s = t1_dosyalari(a.cikti, a.kucuk)
    rp = os.path.join(a.cikti, 't1_referans.json')
    if not os.path.exists(rp):
        raise Dur('t1_referans.json yok: önce --asama referans (§24.83 A1)')
    rr = yukle(rp)
    if rr.get('karar') == 'DUR_B3':
        ka, ek = son_ayrim(a.cikti)
        if ka != 'program_farki_esik_alti':
            raise Dur(f'ayrım kararı {ka!r}: T1 okunmaz (§24.81 B (c), §24.83 D, §24.91)')
        not_ = 'program farkı (sürüm 10 ↔ sürüm 11 bayraklar kapalı), eşik altında; çalıştırma ortamı farkı' + (f' ({ek})' if ek else '')
    elif rr.get('karar') == 'birebir':
        not_ = "'yok' kipi referansla bayt düzeyinde birebir"
    else:
        raise Dur(f"referans kararı {rr.get('karar')!r}: T1 okunmaz (§24.83 A1)")
    for lam, t1 in t1s.items():
        for kip in KIPLER:
            for k in OLCU.values():
                if len(t1[kip][k]) != len(t1['kunye']['tohumlar']):
                    raise Dur(f'{et(lam)} {kip} {k}: tohum sayısı {len(t1[kip][k])}')
        if a.girdi:
            yol = os.path.join(a.girdi, f"df_lam{t1['lam_dizge']}.json")
            if not os.path.exists(yol) or ozet(yol) != t1['girdi_ozet']:
                raise Dur(f'{et(lam)}: girdi özeti diskteki df dosyasıyla aynı değil')
    kunyeler = {json.dumps({k: t1['kunye']['ortam'].get(k) for k in ('jax', 'kart', 'xla_flags')} |
                           {'kod': t1['kunye']['kod']}, sort_keys=True) for t1 in t1s.values()}
    tablo = {et(lam): lam_oku(t1) for lam, t1 in sorted(t1s.items())}
    kilitli = {et(L): tablo[et(L)]['dF']['D_m']['sinif'] for L in KILITLI if et(L) in tablo}
    gruplar = {'dustu': 'A2', 'yasanamaz': 'A2', 'esdeger': 'A1'}
    ortak = None
    if len(kilitli) == 2:
        g = [gruplar.get(s, s) for s in kilitli.values()]
        ortak = f'ortak: {g[0]}' if g[0] == g[1] else f'karışık {kilitli}; ortak karar türetilmez'
    oncekiler = {json.dumps(t1['kunye']['onceki'], sort_keys=True) for t1 in t1s.values()}
    if len(oncekiler) != 1:
        raise Dur('λ dosyalarının `onceki` alanı farklı: aynı T1 koşusu değil (§24.87)')
    onceki = next(iter(t1s.values()))['kunye']['onceki']
    sonuc = dict(kural='§24.83', EPS=EPS, referans_notu=not_, kunye_birligi=len(kunyeler) == 1,
                 kilitli=kilitli, ortak=ortak, onceki=onceki, tablo=tablo, utc=simdi(), surum=SURUM)
    with open(os.path.join(a.cikti, 't1_okuma.json'), 'w') as f:
        json.dump(sonuc, f, ensure_ascii=False, indent=1)
    satir(f'referans: {not_}; künye birliği (R22-9): {len(kunyeler) == 1}'
          + ('' if len(kunyeler) == 1 else ' (λ\'lar arası tablo betimsel, çalıştırma ortamı farkı)'))
    if onceki:
        satir(f"yeniden tabanlamadan sonra (§24.87): X' = {onceki['jax_yeni']}; X = {onceki['jax_eski']} ile ölçüm yarım "
              f"({onceki['klasor']}), okunmadı")
    satir(f"{'λ':>9} | {'ΔF_yok':>7} {'ΔF_sıf^m':>8} {'D_m':>8} {'GA90 (jk-t)':>18} sınıf | D_2 (betimsel)")
    for e, v in tablo.items():
        x = v['dF']
        satir(f"{e:>9} | {x['dF_yok']:7.4f} {x['dF_sifir_m']:8.4f} {x['D_m']['D']:+8.4f} "
              f"[{x['D_m']['GA90'][0]:+.4f}; {x['D_m']['GA90'][1]:+.4f}] {x['D_m']['sinif']} | {x['D_2']['D']:+.4f}")
    for e, s in kilitli.items():
        satir(f'kilitli {e}: {s} -> {OKUMA[s]}')
    if ortak:
        satir(ortak)
    return 0


def main(argv=None):
    global _GUNLUK
    _GUNLUK = None
    argv_kayit = list(sys.argv if argv is None else ['tani_T1.py'] + list(argv))
    ap = argparse.ArgumentParser()
    ap.add_argument('--asama', required=True, choices=['olc', 'referans', 'ayrim', 'oku', 'yarim'])
    ap.add_argument('--girdi', help='A0B0 klasörü (df_lam*.json)')
    ap.add_argument('--cikti', required=True)
    ap.add_argument('--referans', help='§24.78 A1 ölçümünün klasörü (olcum_lam*.json)')
    ap.add_argument('--lambdalar', default=None)
    ap.add_argument('--gunluk', default=None, help='ilerleme günlüğünün klasörü (sonuç klasörünün dışında)')
    ap.add_argument('--kucuk', action='store_true')
    ap.add_argument('--onceki', default=None, help="yalnızca olc, §24.87: yarım sayılmış X klasörü (X' ile baştan)")
    ap.add_argument('--j0', default=None, help='olc ve ayrim, §24.90, §24.92: J0 kaydı (tekerlekler/<J0 klasörü>/liste.json)')
    ap.add_argument('--jkok', default=None, help='yalnızca ayrim, §24.92: J kök klasörü (ortam_J --cikti)')
    ap.add_argument('--j0_yeni', default=None, help="yalnızca yarim, §24.90: X' J0'ının liste.json'u")
    ap.add_argument('--tekrar', action='store_true', help='yalnızca ayrim, §24.91: ilk ayrım ortam_farki iken, yeni oturumda')
    ap.add_argument('--iz', default=None, help='yalnızca ayrim, §24.91: o oturumun J2 iz dosyası (betimsel)')
    a = ap.parse_args(argv)
    if a.gunluk:
        os.makedirs(a.gunluk, exist_ok=True)
        _GUNLUK = os.path.join(a.gunluk, f"t1_{a.asama}_{simdi().replace(':', '').replace('+0000', 'Z')}.log")
    gerekli = dict(olc=('girdi',), referans=('referans',), ayrim=('girdi', 'referans', 'j0', 'jkok'), oku=(), yarim=('j0_yeni',))[a.asama]
    for x in gerekli:
        if not getattr(a, x):
            ap.error(f'--{x} gerekli')
    if a.onceki and a.asama != 'olc':
        ap.error('--onceki yalnızca --asama olc ile')
    if a.j0_yeni and a.asama != 'yarim':
        ap.error('--j0_yeni yalnızca --asama yarim ile')
    if a.j0 and a.asama not in ('olc', 'ayrim'):
        ap.error('--j0 yalnızca --asama olc ve ayrim ile')
    if a.jkok and a.asama != 'ayrim':
        ap.error('--jkok yalnızca --asama ayrim ile')
    if (a.tekrar or a.iz) and a.asama != 'ayrim':
        ap.error('--tekrar ve --iz yalnızca --asama ayrim ile')
    try:
        return dict(olc=lambda: olc(a, argv_kayit), referans=lambda: referans(a), ayrim=lambda: ayrim(a),
                    oku=lambda: oku(a), yarim=lambda: yarim(a))[a.asama]()
    except Dur as e:
        satir(f'DUR: {e}')
        return 2


if __name__ == '__main__':
    sys.exit(main())
