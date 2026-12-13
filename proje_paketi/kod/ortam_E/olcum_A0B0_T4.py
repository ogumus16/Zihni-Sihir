"""
A0B0 genomlarının ΔF'sinin sürüm 10 ile yeniden ölçümü ve önceden yazılmış okuma kuralı (§24.64 F; D-012 Ek m. 2; AS-42).
Yardımcı: birincil veri üretmez. ES yok; yalnızca standart sınama (o6_degerC.tam_kazanc, tohum 780–791, 3000 adım, 100 klon).

Kullanım (Colab, T4):
  python olcum_A0B0_T4.py --asama olc --girdi <es_v3 klasörü> --cikti <çıktı klasörü>   # ölçer; ekrana sayı yazmaz
  python olcum_A0B0_T4.py --asama oku --girdi <es_v3 klasörü> --cikti <çıktı klasörü>   # §24.64 F kuralını uygular
--kucuk: yalnızca sınama için (küçük gölet, kısa koşu); çıktısı okunmaz.

Ölçüm (olc):
  * Motor o6_jax_e_v10.py (sürüm 10, A0B0'ın motoru); o6_degerC.py sürüm 6 değiştirilmeden, yalnızca motor modülü
    sürüm 10'a bağlanır (dc.oe). Üç dosyanın özeti beklenenle aynı değilse durur.
  * Her λ'da df_lam<λ>.json'dan yalnızca üç genom (G_bellekli_genom, G_belleksiz_genom, G_ozgun_bellekli_genom) okunur;
    eski G değerleri, ΔF ve aralıklar bu aşamada okunmaz.
  * Her λ ayrı dosyaya yazılır (olcum_lam<λ>.json); var olan λ atlanır (kayıt noktası). Künye: jax sürümü, aygıt türü
    (device_kind), XLA_FLAGS (§24.66), kod özetleri, girdi özeti, başlama zamanı (UTC).
Okuma (oku): §24.64 F'nin kuralı (EPS, eşleşmiş jackknife-t aralıkları, sınıflama); kural ölçümden önce yazıldı ve
değiştirilmez. Eşleşmiş yüzdelik bootstrap aralığı yalnızca betimsel olarak yazılır.
"""
import argparse, datetime, hashlib, json, os, sys, time
import numpy as np

BEKLENEN = {'o6_jax_e_v10.py': 'feddeaec49eec69c', 'o6_degerC.py': '3e72c2be3898b961', 'o6_kademe1.py': '1cbec5d3da7f0aa3'}
GENOMLAR = ('G_bellekli_genom', 'G_belleksiz_genom', 'G_ozgun_bellekli_genom')
OLCU = {'G_bellekli_genom': 'G_bellekli', 'G_belleksiz_genom': 'G_belleksiz', 'G_ozgun_bellekli_genom': 'G_ozgun'}
EPS = 0.05                 # eşdeğerlik bandı, ΔF birimi (§24.64 F3)
N_LAM = 7                  # Bonferroni payı (§24.64 F4)
T90, T_BONF = 1.7958848187040433, 2.906203359932372   # t(0,95; 11), t(1 − 0,05/7; 11) (scipy.stats.t.ppf; sınanır)
N_BS, BS_TOHUM = 10000, 0  # betimsel: eşleşmiş yüzdelik bootstrap (o6_degerC._df_ga ile aynı sayı ve yöntem)


def ozet(yol):
    return hashlib.sha256(open(yol, 'rb').read()).hexdigest()[:16]


def et(lam):
    return f'lam{lam:g}'


def df_dosyalari(girdi):
    """df_lam*.json → {λ: yol}; λ dosyanın kendisinden değil adından (o6_degerC'nin yazım biçimi lam{λ:g})."""
    out = {}
    for f in sorted(os.listdir(girdi)):
        if f.startswith('df_lam') and f.endswith('.json'):
            out[float(f[len('df_lam'):-len('.json')])] = os.path.join(girdi, f)
    return out


# ------------------------------------------------------------------ ölçüm
def olc(a):
    for f, h in BEKLENEN.items():
        if ozet(f) != h:
            sys.exit(f'DUR: {f} özeti {ozet(f)}, beklenen {h}')
    import jax
    import o6_jax_e_v10 as o10
    import o6_degerC as dc
    dc.oe = o10   # sürüm 6 değiştirilmeden sürüm 10 motoruna bağlanır (A0B0'ın motoru)
    if a.kucuk:
        dc.KISA, dc.TAM, dc.N_KLON = 60, 120, 30
    dev = jax.devices()[0]
    kunye = dict(jax=jax.__version__, aygit=dev.platform, device_kind=getattr(dev, 'device_kind', '?'),
                 xla_flags=os.environ.get('XLA_FLAGS', ''),   # §24.66: ekran kartında deterministik işlemler
                 kod={f: ozet(f) for f in BEKLENEN} | {'olcum_A0B0_T4.py': ozet(__file__)},
                 baslama_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
                 TAM=dc.TAM, N_KLON=dc.N_KLON, tohumlar=list(dc.BAG_TOHUM), kucuk=a.kucuk)
    print(f"jax {kunye['jax']}, aygıt {kunye['aygit']}, kart {kunye['device_kind']}, XLA_FLAGS '{kunye['xla_flags']}', kod {kunye['kod']}", flush=True)
    os.makedirs(a.cikti, exist_ok=True)
    dosyalar = df_dosyalari(a.girdi)
    lams = [float(x) for x in a.lambdalar.split(',')] if a.lambdalar else sorted(dosyalar)
    t0 = time.time()
    for lam in lams:
        hedef = os.path.join(a.cikti, f'olcum_{et(lam)}.json')
        if os.path.exists(hedef):
            print(f'[{et(lam)}] var, atlandı', flush=True); continue
        with open(dosyalar[lam]) as f:
            d = json.load(f)
        genom = {k: np.asarray(d[k], np.float32) for k in GENOMLAR}   # yalnızca genomlar okunur
        p = dc.params(lam, a.kucuk)
        sonuc = {OLCU[k]: dc.tam_kazanc(p, genom[k], dc.BAG_TOHUM).tolist() for k in GENOMLAR}
        sonuc.update(kunye=kunye, lam=lam, girdi=os.path.basename(dosyalar[lam]), girdi_ozet=ozet(dosyalar[lam]),
                     bitis_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'))
        tmp = hedef + '.tmp'
        with open(tmp, 'w') as f:
            json.dump(sonuc, f, ensure_ascii=False)
        os.replace(tmp, hedef)
        print(f'[{et(lam)}] bitti ({(time.time() - t0) / 60:.1f} dk)', flush=True)   # sayı yazılmaz (körlük)


# ------------------------------------------------------------------ okuma kuralı (§24.64 F)
def df_tanim(a, b):
    """o6_degerC._df ile aynı tanım (R15-1): a > 0 ise goreli_kayip = (a − max(b, 0))/a (sürüm 10, R14-2); a ≤ 0 ve
    b > 0 ise −∞; ikisi de ≤ 0 ise nan. jax'sız yeniden yazıldı; eşitliği sınanır."""
    if a > 0:
        return (a - max(b, 0.0)) / a
    return float('-inf') if b > 0 else float('nan')


def jack_t(L, T):
    """Karar aralıkları (§24.64 F2): eşleşmiş jackknife (bir tohum dört diziden birlikte çıkarılır), D ± t·SE_J, sd 11.
    Döner: D, SE_J, GA90, Bonferroni aralığı. Bir jackknife değeri sonlu değilse aralıklar nan."""
    gmL, gnL, gmT, gnT = (np.asarray(x, float) for x in (L[0], L[1], T[0], T[1])); k = len(gmL)
    D = df_tanim(gmT.mean(), gnT.mean()) - df_tanim(gmL.mean(), gnL.mean())
    m = ~np.eye(k, dtype=bool)
    Dj = np.array([df_tanim(gmT[r].mean(), gnT[r].mean()) - df_tanim(gmL[r].mean(), gnL[r].mean()) for r in m])
    if not np.all(np.isfinite(Dj)) or not np.isfinite(D):
        nan = [float('nan')] * 2; return D, float('nan'), nan, nan
    se = float(np.sqrt((k - 1) / k * ((Dj - Dj.mean()) ** 2).sum()))
    return D, se, [D - T90 * se, D + T90 * se], [D - T_BONF * se, D + T_BONF * se]


def esli_bs(L, T, rng_tohum=BS_TOHUM, n=N_BS):
    """Betimsel (karara girmez): eşleşmiş tohum bootstrap'ı, aynı indeksler dört diziye. 12 tohumda yüzdelik aralık dar
    kalıyor (sahte veride %90'lık aralığın kapsamı ~%86; §24.64 F2); bu yüzden karar jack_t ile. Döner: D dağılımı."""
    gmL, gnL, gmT, gnT = (np.asarray(x, float) for x in (L[0], L[1], T[0], T[1]))
    rng = np.random.default_rng(rng_tohum); k = len(gmL)
    i = rng.integers(0, k, (n, k))   # her satır bir yeniden örnekleme; dört diziye aynı satır
    def dfv(a, b):   # df_tanim'in dizi hâli
        with np.errstate(divide='ignore', invalid='ignore'):
            return np.where(a > 0, (a - np.maximum(b, 0.0)) / np.where(a > 0, a, 1.0), np.where(b > 0, -np.inf, np.nan))
    return dfv(gmT[i].mean(1), gnT[i].mean(1)) - dfv(gmL[i].mean(1), gnL[i].mean(1))


def aralik(bs, alfa):
    ok = bs[np.isfinite(bs)]
    if len(ok) < len(bs):
        return [float('nan'), float('nan')]   # yaşanabilirlik bootstrap'ta değişiyor: aralık tanımsız
    lo, hi = np.percentile(ok, [100 * alfa / 2, 100 * (1 - alfa / 2)], method='nearest')
    return [float(lo), float(hi)]


def sinifla(D, ga90, gab, yas_degisti, eps=EPS):
    """§24.64 F4: önce yaşanabilirlik, sonra eşdeğerlik (%90), sonra fark (Bonferroni), yoksa belirsiz."""
    if yas_degisti or not np.isfinite(D):
        return 'farkli'
    if np.all(np.isfinite(ga90)) and -eps <= ga90[0] and ga90[1] <= eps:
        return 'esdeger'
    if np.all(np.isfinite(gab)) and (gab[0] > 0 or gab[1] < 0):
        return 'farkli'
    return 'belirsiz'


def lam_oku(dL, dT, eps=EPS, n_lam=N_LAM):
    out = {}
    for ad, (km, kn) in (('dF', ('G_bellekli', 'G_belleksiz')), ('dF_ozgun', ('G_ozgun', 'G_belleksiz'))):
        L = (dL[km], dL[kn]); T = (dT[km], dT[kn])
        DL = df_tanim(np.mean(L[0]), np.mean(L[1])); DT = df_tanim(np.mean(T[0]), np.mean(T[1]))
        yas = (np.mean(L[0]) > 0) != (np.mean(T[0]) > 0) or (np.mean(L[1]) > 0) != (np.mean(T[1]) > 0)
        D, se, ga90, gab = jack_t(L, T)
        out[ad] = dict(L4=DL, T4=DT, D=DT - DL, SE_jack=se, GA90=ga90, GA_bonferroni=gab, yasanabilirlik_degisti=bool(yas),
                       GA90_bootstrap_betimsel=aralik(esli_bs(L, T), 0.10), sinif=sinifla(DT - DL, ga90, gab, yas, eps))
    s = [out['dF']['sinif'], out['dF_ozgun']['sinif']]
    out['sinif'] = 'farkli' if 'farkli' in s else 'belirsiz' if 'belirsiz' in s else 'esdeger'
    out['G_goreli_fark'] = {k: float((np.mean(dT[k]) - np.mean(dL[k])) / abs(np.mean(dL[k]))) for k in OLCU.values()}
    return out


def karar(siniflar):
    """§24.64 F4: bütün λ eşdeğer → 'fark yok'; en az bir λ farklı → 'fark var'; öbür durum → 'eşdeğerlik gösterilemedi'."""
    if all(s == 'esdeger' for s in siniflar): return 'fark_yok'
    if any(s == 'farkli' for s in siniflar): return 'fark_var'
    return 'esdegerlik_gosterilemedi'


def oku(a):
    dosyalar = df_dosyalari(a.girdi); tablo = {}; kunyeler = set()
    for lam in sorted(dosyalar):
        yT = os.path.join(a.cikti, f'olcum_{et(lam)}.json')
        if not os.path.exists(yT):
            sys.exit(f'DUR: {yT} yok (yedi λ ölçülmeden okunmaz)')
        with open(dosyalar[lam]) as f: dL = json.load(f)
        with open(yT) as f: dT = json.load(f)
        if dT['girdi_ozet'] != ozet(dosyalar[lam]): sys.exit(f'DUR: {et(lam)} girdi özeti farklı')
        if dT['kunye']['kucuk'] and not a.kucuk: sys.exit('DUR: --kucuk ölçüm okunmaz')
        for k in OLCU.values():
            if len(dL[k]) != 12 or len(dT[k]) != 12: sys.exit(f'DUR: {et(lam)} {k} 12 tohum değil')
        kunyeler.add(json.dumps({k: dT['kunye'].get(k) for k in ('jax', 'device_kind', 'xla_flags', 'kod')}, sort_keys=True))
        tablo[lam] = lam_oku(dL, dT)
    if len(kunyeler) != 1: sys.exit(f'DUR: λ\'lar farklı künyelerle ölçülmüş: {kunyeler}')
    sonuc = dict(kural='§24.64 F', EPS=EPS, kunye=json.loads(kunyeler.pop()),
                 tablo={et(l): v for l, v in tablo.items()}, karar=karar([v['sinif'] for v in tablo.values()]))
    with open(os.path.join(a.cikti, 'okuma_A0B0_T4.json'), 'w') as f:
        json.dump(sonuc, f, ensure_ascii=False, indent=1)
    print(f"künye: {sonuc['kunye']}")
    print(f"{'λ':>9} | {'ΔF L4':>7} {'ΔF T4':>7} {'D':>8} {'GA90 (jk-t)':>18} {'GA Bonf.':>18} | sınıf (ΔF / özgün)")
    for l, v in tablo.items():
        x = v['dF']
        print(f"{l:9.6g} | {x['L4']:7.4f} {x['T4']:7.4f} {x['D']:+8.4f} [{x['GA90'][0]:+.4f}; {x['GA90'][1]:+.4f}] "
              f"[{x['GA_bonferroni'][0]:+.4f}; {x['GA_bonferroni'][1]:+.4f}] | {x['sinif']} / {v['dF_ozgun']['sinif']}")
    print(f"karar (§24.64 F4): {sonuc['karar']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--asama', choices=['olc', 'oku'], required=True)
    ap.add_argument('--girdi', required=True); ap.add_argument('--cikti', required=True)
    ap.add_argument('--lambdalar', default='')
    ap.add_argument('--kucuk', action='store_true')
    a = ap.parse_args()
    olc(a) if a.asama == 'olc' else oku(a)


if __name__ == '__main__':
    main()
