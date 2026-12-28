"""
İKİ DUVARLI SINAMANIN MOTORU (A; §24.130 B, Ek 4 (d); 28 Aralık 2026): o6_jax_e.py sürüm 12 + `duvar` ∈ {None, 'paralel'} + `make_engine(tani_duvar=True)`.
Modele GİRMEZ (kör hakem Sınıf 4; yalnızca A'nın ölçüm kolu); "sürüm 13" değildir, zincirin motoru o6_jax_e.py kalır. Bu dosya elle değiştirilmez:
o6_duvar.py'deki YAMA_DOSYA'nın sürüm 12 metnine uygulanmasıyla üretilir (test_o6_duvar.py bayt bayt denetler). duvar = None'da hesap sürüm 12'nin aynısıdır.
Aşağısı sürüm 12'nin kendi açıklamasıdır.

Ö6 – ortam modülü E (sürüm 12, 23 Aralık 2026; sürüm 11, 10 Aralık 2026; sürüm 10, 29 Kasım 2026; red team düzeltmeleri §24, mağara kipi §24.9, pilot hazırlığı §24.11). Kademe 1-R, Kademe 1b (bellek) ve Ö18 (rampa) için.
Kademe 1 motoru (o6_jax.py) değiştirilmez; bu dosya ondan bağımsızdır.

Kademe 1'e göre değişiklikler (gerekçeler: o6_deney_tasarimi.md §22):
  * Işık yönü girdisi (göz lekesi): gidiş yönündeki komşu hücre ile bulunulan hücre arasındaki
    göreli ışık farkı (Weber biçimi), duyu gürültüsüyle. Kimyasal için uzamsal yön algısı YOK.
  * Kaldırma kuvveti çıkışı (gaz kesecikleri): her adım, |b| ile orantılı olasılıkla bir hücre
    yukarı (b > 0) ya da aşağı (b < 0) edilgen kayma; uyurken de çalışır; küçük bedeli var.
  * Gölgeleme: bir hücredeki ışık, üstündeki sütundaki canlılarla azalır (her canlı az, fotosentetikler
    pigment nedeniyle daha çok). Suyun berraklığı depth_atten ile ayarlanır.
  * Kimyasal kaynağın alanı dip_scale ile büyütülebilir; toplam akış sabit, hücre başına akış düşer
    (yerel tükenme bölgesi ve uzaklığa göre rekabet güçlenir).
  * Uyku: uyurken duyu gürültüsü artar; uyanma bir bedel öder ve wake_steps adım sürer.
  * Hareket bedeli biyolojik aralıkta (cost_move küçük); fotosentetiklere özel ek bedel yok.
  * Kaynak geometrisi: 'dip' (Kademe 1 kayası), 'rampa' (yüzeyden dibe eğimli yüzey),
    'nokta' (dipte hareket edebilen tek kaynak: sabit, sürüklenme ya da sıçrama).
    En yüksek (adlandırılan) kimyasal akış her geometride 'dip' ile aynıdır. Gerçek giriş daha düşüktür:
    kaynak girdisi derişim C_max'a yaklaştıkça kısılır (doyma). Gerçek giriş chem_in_w sayacıyla ölçülür.
  * Tarafsız başlangıç seçeneği (özellikler ve konum).
  * Bellek sıfırlama iki düzeyde: 'h' (yalnızca yinelemeli durum; Kademe 1 ile aynı) ve
    'zaman' (yinelemeli durum + son enerji değişimi girdisi).
  * Test kipi: uyku kapalı.
  Sürüm 2 (§24):
  * light_scale: ışığın genel çarpanı (0 = karanlık gölet; 1b-bellek bu kipte yapılır).
  * Kaldırma kuvveti artık kalıcı bir durum (bst): uyanıkken ağın istediği değere buoy_tau zaman
    sabitiyle yaklaşır, uyurken değişmez; yavru annenin değerini devralır (gaz kesecikleri bölünmede
    paylaştırılır). Dikey kayma ve bedel bst'ye göre.
  * Uyanma süresince bedel uyanık düzeyindedir (hareket bedeli hariç); tek seferlik wake_cost ayrıca.
  Sürüm 3 (§24.9):
  * ortam='magara': ışık yok, günlük döngü yok (sıcaklık döngüsü, hava olayları, gece karışması kapalı;
    karışma sabit mix_cave). Sıcaklık kaynaktan gelir: kaynak sıvısı izleyicisi V, kimyasalla aynı
    kaynaktan aynı akışla çıkar, aynı biçimde yayılır ve seyrelir ama canlılarca tüketilmez (ısı
    tüketilmez). Sıcaklık = t_vent * V / V_ref (V_ref: başlangıç dengesindeki en yüksek V). Böylece
    sıcaklık ile kimyasal canlısız ortamda aynı karışım doğrusunu izler, tüketim olan yerde ayrışır.
  * Isınma süresi bozunma hızına göre: max(500, 5 / c_decay) adım (önceden sabit 500; dengeye ulaşmıyordu).
  * ablate='atik' (atık girdisi sıfır: dış/çevresel bellek ölçüsü) ve 'hepsi' ('zaman' + 'atik').
  Sürüm 4 (§24.11):
  * Gerçek kaynak girdisi sayacı (chem_in_w) ve pencere adım sayacı (win_t); reset_window ile sıfırlanır.
  * pilot_summary: yaşanabilirlik pilotu için kör özet (yalnızca nüfus, doğum, ölüm, kuşak, tuz, gerçek giriş).
  * params_1b: 1b-bellek ayar kalıbı (mağara, koşul 0, kimyasal başlangıç).
  * Mağarada ışık alanı hesaplanmaz (ışık her yerde sıfır; hız).
  * params_1b derinliği 8 katman (§24.13).
  Sürüm 5 (§24.15): ömür sayacı (ölüm yaşı toplamı ve sayısı, pencere başına); pilot özetinde 'lifespan'.
  Sürüm 6 (§24.22–§24.24; 28 Kasım 2026):
  * uptake_kappa (κ_u): hücre başına kimyasal alımı Poisson sayımıyla gerçekleşir, n ~ Poisson(κ_u · take),
    gerçek alım = min(n/κ_u, C); ortamdan bu miktar düşülür (korunum). None = eski (gürültüsüz) alım.
  * perc_scale (λ): algısal sayım ölçeği. Dış kimyasal duyusu C + z·√(C/κ_c), κ_c = λ/sensor_sd²;
    enerji değişimi algısı dE + z·√(kazanç_önceki/κ_E), κ_E = λ/(sensor_sd²·take_ref); sıcaklık gürültüsü
    2·sensor_sd/√λ. Uyurken hepsi sleep_noise_mult ile çarpılır. None = eski algı.
  * ablate='zamanE': 'zaman' + enerji düzeyi girdisi sıfır (gizli yavaş bellek kanalı tanısı, §24.23 G-3).
  * Yeni durum 'gp' (önceki adımın beslenme kazancı). Yeni gürültüler fold_in ile türetilir; iki parametre
    None iken bütün sonuçlar sürüm 5 ile birebir aynıdır.
  * Sayaçlar: kuşak ölçümü pencere başına (taşmaz); açlıktan ve yaşlılıktan ölüm sayıları.
  Sürüm 7 (§24.29, red team 10 R10-1; 28 Kasım 2026):
  * perc_scale verildiğinde öbür dış duyuların (organik madde, ışık, atık, ışık yönü) gürültüsü de 1/√λ ile
    ölçeklenir; algı hassasiyeti bütün dış duyulara aynı çarpanla uygulanır.
  * Poisson alım yalnızca canlı bulunan hücrelerde örneklenir (R10-8; ~7 kat hız). Dağılım aynı, rastgele sayı akışı farklı.
  * uptake_kappa = None iken (λ ne olursa olsun λ = 1'de) sürüm 6 ile birebir.
  Sürüm 8 (§24.30, red team 11 R11-1; 28 Kasım 2026):
  * bolunme_benzetimi: üreme kapalıyken (standart test) enerjisi e_rep'i aşan canlı, gerçek bölünmedeki gibi
    (E − body)/2'ye iner ama yavru oluşmaz (yavru göletten ayrılmış sayılır). Böylece enerji deposu evrimdekiyle
    aynı aralıkta kalır; üremesiz testte sınırsız birikip gerçekçi olmayan, gürültüsüz bir yavaş bellek olmaz.
    Varsayılan kapalı (sürüm 7 ile birebir); params_1b'de açık. Üreme açıkken etkisiz.
  Sürüm 9 (§24.31, red team 12; 28 Kasım 2026):
  * Sayım örnekleyicisi `say`: küçük ortalamada (≤ 30) tam Poisson (sabit adımlı ters dağılım; döngüsüz),
    büyükte Gauss. Alım (κ_u), algılanan kimyasal ve algılanan enerji değişimi bununla örneklenir (R12-2: Gauss
    yaklaşımının varyansı derişimi ele veriyor, düşük λ'da gerçekte olmayan bilgi sızdırıyordu). Uykuda etkin
    sayım ölçeği sleep_noise_mult² kat küçülür (gürültü sd'si sleep_noise_mult kat).
  * λ verildiğinde enerji düzeyi algısına da sensor_sd/√λ gürültü (R12-3).
  * Bölünme benzetiminde yavrunun tuzu hücreye geri verilir (R12-5; korunum) ve ayrılan enerji 'shed' sayacına yazılır.
  * Standart test ölçüsü (test_olcusu): 'kazanc' (Kademe 1: brüt kazanç / hayatta birey-adım) ya da 'net'
    (net üretim: [ayrılan enerji + Σ hayatta kalanların son enerjisi − başlangıç enerjisi] / (n0 · adım); R12-1).
  * Test başlangıcı (test_baslangic): None (eski: sıcak bölge) ya da 'karisik' (yarısı sıcak bölgede, yarısı
    kaynaktan 10–30 hücre uzakta; R12-4). params_1b: test_olcusu='net', test_baslangic='karisik'.
  Sürüm 10 (§24.32, red team 14; 29 Kasım 2026):
  * Enerji değişimi algısı: kazanç ve bedel ayrı ayrı sayılır, dEp = (sayım(κ_E·gp) − sayım(κ_E·bedel)) / κ_E.
    Sürüm 9'da dEp = sayım(gp)/κ_E − bedel idi; bedel (sıcaklık stresi dahil) gürültüsüz sızıyordu (R14-1).
  * goreli_kayip: kısıtlı değer alttan 0'da kırpılır (net üretim eksi olabilir; oran 1'i aşmasın; R14-2).
  Sürüm 11 (§24.36, §24.38 C, §24.39 D–E, §24.40 A ve D, §24.42 B–C, §24.46 D, §24.56 A, §24.59 D; 10 Aralık 2026; §24.64 havuz yuvarlaması 11 Aralık 2026).
  Dört bayrak; hepsi varsayılanda kapalı ve kapalıyken bütün sonuçlar sürüm 10 ile birebir (sınama 1):
  * ic_gurultu ∈ {None, 'sabit', 'lam'}: iç durum iki molekül havuzuyla taşınır (a, b ≥ 0; h = (a − b)/κ_h).
    'sabit': κ_h = 1/sensor_sd² (= 100; A1 (b), birincil); 'lam': κ_h = λ/sensor_sd² (A1 (a), sağlamlık).
    Güncelleme a' = a − Bin(a, τ) + say(κ_h·τ·max(tanh(pre), 0)), b için −tanh ile (`havuz_adim`). E[h'] sürüm 10'un
    deterministik güncellemesine eşit; durağan dağılım Poisson. Ablasyon ('h' ve zaman kipleri) a = b = 0. Uyku iç
    durumu etkilemez.
  * yavru_durum ∈ {None, 'kopya', 'paylas'}: üremede yavrunun iç durumu (§24.39 D tablosu).
    None = sürüm 10 (yavru h = 0, Wl = W_in(G_yavru), tek adımlık geçmiş ve B modülü durumu 0).
    'kopya' = `yavru_kopya` (tek kaynak; o6_istila.py sürüm 3 de bunu çağırır, §24.59 D): Wl = clip(Wl_e +
    (clip(W_in(G_y)) − clip(W_in(G_e)))), clip = ±5 (§24.63: ebeveyn durumu + mutasyonun fenotipik etkisi; R20-2);
    h, a, b, wp, pe_f, pe_s, pred_prev, z_prev, dE_prev, gp ebeveynden kopya.
    'paylas' (ic_gurultu ister): 'kopya' gibi, ama her havuz B ~ Bin(n, ½) ile bölünür: yavru 2B, ebeveyn 2(n − B)
    (`paylas_bol`). Bölünme benzetiminde ebeveyne aynı gürültü; 'kopya' ve None'da benzetim değişmez.
    Uyanıklık (uyanık, wake_t 0), yön (rastgele), konum, bst, yaş (0) ve E her kipte sürüm 10 ile aynı.
    S koşuluyla birlikte hata (yavrunun genomu başka bireyden gelir; §24.39 D).
  * say_duzelt (bool): `say`'ın tam dalında sayım son anlamlı terimde kırpılır (k ≤ birikimli F'nin son arttığı
    terim); float32'de u > F_son olunca dönen SAY_KMAX + 1 = 81'lik aykırı sayım kalkar (AS-15, §24.42 B). Rastgele sayı
    tüketimi değişmez; u ≤ F_son olan her örnekte sonuç düzeltmesizle aynı.
  * benzetim_sifirla ∈ {None, 'hep', 'yari'} (T1, §24.46 D): bölünme benzetiminde kalan hücre sürüm 10'un yavru
    kuralıyla sıfırlanır ('hep' her bölünmede, 'yari' ½ olasılıkla): Wl = W_in(G); h, a, b, wp, pred_prev, pe_f, pe_s,
    z_prev, dE_prev, gp = 0; uyanık; yön rastgele; E, konum, bst değişmez. yavru_durum = 'paylas' ile hata.
  * Yeni rastgelelikler yalnızca fold_in ile türetilir (var olan akışlar değişmez). Yeni durum anahtarları a, b (M×H).
  * make_engine(tani=True): çıktıya bir sütun ekler: bölünme (ya da benzetimde bölünme) anında uyuyan birey sayısı
    (sınama 10). Varsayılan kapalı; kapalıyken çıktı sürüm 10 ile aynı.
  * Havuzlar tam sayıdır (§24.64, R20-1): say ve binom Gauss dalında (ortalama > 30) havuz_adim'in sonucu ve paylas_bol'un
    B'si rastgele yuvarlanır (E korunur, ek varyans ≤ ¼ molekül²; tam dalda etkisiz). say'ın algı ve alım dalı yuvarlanmaz
    (sürüm 10'da kilitli). 'kopya'da kalıtılan doğuştan taban yeni hedefine anında geçer (gevşeme yok; anne etkisi gecikmesi modellenmez,
    §24.63 B).
  Sürüm 12 (§24.113, §24.115, §24.116 ve Ek'i; 23 Aralık 2026). Model, bayraklar ve rastgele sayı akışı değişmez; yalnızca hesap yolu:
  * d: say ve binom'un SAY_KMAX adımlık döngüsü açık yazılır (ekran kartında adım başına çekirdek başlatması kalkar). Bölen
    derleme sabiti değil veridir (`_bolenler`); derleyici bölmeyi çarpmaya çevirip yuvarlamayı değiştiremez.
  * t: üremedeki yerine yazmalarda geçersiz dizinler M yerine M + k ve unique_indices=True; dead_pred'de M + dizin (kazanan
    süzgecinden sonra her avın tek avcısı olduğu için dizinler benzersiz). Doğruluk içindir: jax 0.11.1'de deterministik ayarda
    XLA, vmap altında (r, M) dizinini (r + 1, 0) ile aynı sayıyor ve 1. ve sonraki kopyalarda 0. yuvaya yanlış enerji yazıyordu.
  * Tek kopyada ve deterministik ayarın dışında sonuçlar sürüm 11 ile birebir (test_o6_e12.py; T4: surum12_sinama.py).
  * Kural: vmap altında tek boyutlu diziye yerine yazma eklenirse geçersiz dizinler birbirinden farklı olmalı.
"""
import json as _json
import numpy as np
import jax, jax.numpy as jnp
from o6_kademe1 import DEFAULT as NP_DEFAULT, MODES, make_dirs

I_IN = 9    # organik, kimyasal, sıcaklık, ışık, enerji, atık, son enerji değişimi, ışık yönü, sabit
N_OUT = 4   # yön değiştirme, uyku isteği, değer, kaldırma kuvveti

DEFAULT_E = dict(NP_DEFAULT)
DEFAULT_E.update(
    shape=(128, 128, 32), temp_gradient=0.0, n0=600, nmax=3000, mix_night=0.4, mix_day=0.0,
    # düzeltilmiş bedeller
    cost_move=0.004, photo_move_penalty=0.0,
    # göz lekesi
    lightdir_gain=5.0, lightdir_eps=0.01,
    # kaldırma kuvveti
    buoy_rate=0.5, cost_buoy=0.001, buoy_tau=30.0,   # t_day=300 -> ~2,4 saat
    light_scale=1.0,
    # mağara kipi
    ortam='gol', mix_cave=0.0, t_vent=0.5, homo_flux=None,
    # gölgeleme: her canlı shade_body, fotosentez payı başına ek shade_k (pigment)
    shade_body=0.01, shade_k=0.05,
    # uyku
    sleep_noise_mult=5.0, wake_cost=0.2, wake_steps=20,
    # kaynak
    source='dip', dip_scale=1.0, ramp_x_bottom=24, ramp_y_len=64,
    src_R=6.0, src_speed=0.0, src_turn_sd=0.1, src_jump_rate=0.0,
    # başlangıç
    start='kimyasal',   # 'kimyasal' (Kademe 1) ya da 'tarafsiz'
    # sürüm 6: Poisson alım ve algısal sayım ölçeği (None = kapalı)
    uptake_kappa=None, perc_scale=None,
    # sürüm 8: üremesiz testte bölünme benzetimi (R11-1)
    bolunme_benzetimi=False,
    # sürüm 9: standart test ölçüsü ve başlangıcı (R12-1, R12-4)
    test_olcusu='kazanc', test_baslangic=None,
    # sürüm 11: iç gürültü, yavru durumu, sayım düzeltmesi, T1 (hepsi kapalı = sürüm 10)
    ic_gurultu=None, yavru_durum=None, say_duzelt=False, benzetim_sifirla=None,
    # A sınaması (§24.130): duvar kuralı (None = sürüm 12)
    duvar=None,
)
SAY_ESIK, SAY_KMAX = 30.0, 80


def _bolenler(key):
    """1…SAY_KMAX, float32; değeri anahtardan bağımsız, ama derleme sabiti değil (sürüm 12)."""
    s = (jax.random.key_data(key) if jnp.issubdtype(key.dtype, jax.dtypes.prng_key) else key).ravel()[0]
    return jnp.arange(1, SAY_KMAX + 1, dtype=jnp.float32) + jnp.minimum(s, 0).astype(jnp.float32)


def say(key, m, duzelt=False):
    """Poisson sayımı (float). m ≤ SAY_ESIK: tam (ters dağılım, SAY_KMAX sabit adım); m > SAY_ESIK: Gauss (m + √m z,
    alttan 0'da kırpılır). Döngüsüz olduğu için ekran kartında jax.random.poisson'dan hızlı (§24.31 R12-2).
    duzelt (sürüm 11, AS-15): sayım son anlamlı terimde kırpılır (k ≤ birikimli F'nin son arttığı terim). float32'de
    F_son < 1 olabildiği için u > F_son olunca düzeltmesiz sayım SAY_KMAX + 1 olur; düzeltme yalnızca bu olayı değiştirir."""
    m = jnp.maximum(m, 0.0); k1, k2 = jax.random.split(key)
    u = jax.random.uniform(k1, m.shape); ms = jnp.minimum(m, SAY_ESIK)
    I = _bolenler(key)
    F = pk = jnp.exp(-ms); k = (u > F).astype(jnp.float32); son = jnp.zeros_like(m)
    for j in range(SAY_KMAX):   # sürüm 12: açık döngü, işlem sırası sürüm 11 ile aynı
        pk = pk * ms / I[j]; Fn = F + pk; k = k + (u > Fn)
        if duzelt: son = jnp.where(Fn > F, jnp.float32(j + 1), son)
        F = Fn
    if duzelt: k = jnp.minimum(k, son)
    g = jnp.maximum(m + jnp.sqrt(m) * jax.random.normal(k2, m.shape), 0.0)
    return jnp.where(m <= SAY_ESIK, k, g)


def binom(key, n, q):
    """Binom sayımı Bin(n, q) (sürüm 11; float). Ortalama n·q' ≤ SAY_ESIK (q' = min(q, 1 − q)): tam (ters dağılım,
    SAY_KMAX sabit adım, son anlamlı terimde kırpma, k ≤ n); büyükte Gauss, [0, n]'de kırpılır. q > ½ simetriyle."""
    n = jnp.maximum(n, 0.0); q = jnp.clip(q, 0.0, 1.0)
    k1, k2 = jax.random.split(key)
    flip = q > 0.5; qq = jnp.where(flip, 1.0 - q, q); mu = n * qq
    u = jax.random.uniform(k1, n.shape)
    F = pk = jnp.exp(n * jnp.log1p(-qq)); r = qq / (1.0 - qq); I = _bolenler(key)
    k = (u > F).astype(jnp.float32); son = jnp.zeros_like(n)
    for j in range(SAY_KMAX):   # sürüm 12: açık döngü
        pk = jnp.maximum(pk * (n - (I[j] - 1)) / I[j] * r, 0.0); Fn = F + pk; k = k + (u > Fn)
        son = jnp.where(Fn > F, jnp.float32(j + 1), son); F = Fn
    k = jnp.minimum(jnp.minimum(k, son), n)
    g = jnp.clip(mu + jnp.sqrt(mu * (1.0 - qq)) * jax.random.normal(k2, n.shape), 0.0, n)
    x = jnp.where(mu <= SAY_ESIK, k, g)
    return jnp.where(flip, n - x, x)


def kappa_h(p):
    """Sürüm 11 iç gürültü ölçeği (§24.40 A): 'sabit' κ_h = 1/sensor_sd² (birincil); 'lam' κ_h = λ/sensor_sd²."""
    ig = p.get('ic_gurultu')
    if ig == 'sabit':
        return 1.0 / p['sensor_sd'] ** 2
    if ig == 'lam':
        if p.get('perc_scale') is None:
            raise ValueError("ic_gurultu='lam' perc_scale (λ) ister")
        return float(p['perc_scale']) / p['sensor_sd'] ** 2
    raise ValueError(f'ic_gurultu: {ig!r}')


def rastgele_yuvarla(key, x):
    """Rastgele (olasılıksal) yuvarlama (§24.64, R20-1): ⌊x⌋ + Bernoulli(x − ⌊x⌋). E = x; ek varyans f(1 − f) ≤ ¼
    (f = x − ⌊x⌋). Tam sayı x'te f = 0 olduğundan sonuç x'in kendisidir (tam dalda etkisiz)."""
    f = jnp.floor(x)
    return f + (jax.random.uniform(key, x.shape) < (x - f)).astype(x.dtype)


def havuz_adim(key, a, b, tau, pre, kh, duzelt=False):
    """İki havuzlu üretim–yıkım adımı (§24.38 C): yıkım her molekül için τ, üretim Poisson(κ_h·τ·max(±tanh(pre), 0)).
    §24.64 (R20-1): sonuç rastgele yuvarlanır; Gauss dalında da havuzlar tam sayı kalır. Anahtar fold_in(key, 5)'ten;
    k1…k4 akışları değişmez, tam dalda sonuç önceki hâlle bayt düzeyinde aynı."""
    k1, k2, k3, k4 = jax.random.split(key, 4); t = jnp.tanh(pre)
    a2 = a - binom(k1, a, tau) + say(k2, kh * tau * jnp.maximum(t, 0.0), duzelt)
    b2 = b - binom(k3, b, tau) + say(k4, kh * tau * jnp.maximum(-t, 0.0), duzelt)
    r1, r2 = jax.random.split(jax.random.fold_in(key, 5))
    return rastgele_yuvarla(r1, a2), rastgele_yuvarla(r2, b2)


def paylas_bol(key, a, b):
    """'paylas' bölünmesi (§24.38 C, §24.42 C): her havuz B ~ Bin(n, ½); yavru 2B, ebeveyn 2(n − B).
    §24.64 (R20-1): B rastgele yuvarlanır ve [0, n]'de tutulur; Gauss dalında da yavru ve ebeveyn havuzu çift.
    Anahtar fold_in(key, 5)'ten; tam dalda sonuç önceki hâlle aynı. Döner: (yavru a, yavru b, ebeveyn a, ebeveyn b)."""
    k1, k2 = jax.random.split(key)
    Ba = binom(k1, a, jnp.full_like(a, 0.5)); Bb = binom(k2, b, jnp.full_like(b, 0.5))
    r1, r2 = jax.random.split(jax.random.fold_in(key, 5))
    Ba = jnp.clip(rastgele_yuvarla(r1, Ba), 0.0, a); Bb = jnp.clip(rastgele_yuvarla(r2, Bb), 0.0, b)
    return 2.0 * Ba, 2.0 * Bb, 2.0 * (a - Ba), 2.0 * (b - Bb)


KOPYA_ANAHTAR = ('h', 'a', 'b', 'wp', 'pe_f', 'pe_s', 'pred_prev', 'z_prev', 'dE_prev', 'gp')
SIFIR_ANAHTAR = ('h', 'a', 'b', 'wp', 'pred_prev', 'pe_f', 'pe_s', 'z_prev', 'dE_prev', 'gp')


def yavru_kopya(ebeveyn, G_yavru, G_ebeveyn, H):
    """'kopya' yavru durumu (§24.39 D, §24.56 A; tek kaynak, §24.59 D). ebeveyn: bireylere göre dizinlenmiş durum
    sözlüğü (en az KOPYA_ANAHTAR ve 'Wl'); G_yavru, G_ebeveyn: (n, GL). Döner: KOPYA_ANAHTAR ve 'Wl' için yavru değerleri.
    Wl = clip(Wl_e + (clip(W_in(G_y)) − clip(W_in(G_e)))), clip = ±5 (§24.63; kilitli formül Wl_e + (W_in(G_y) − W_in(G_e))
    kırpma kaybını yavruya taşıyordu, R20-2). eta = 0'da Wl_e = clip(W_in(G_e)) olduğundan Wl_y = clip(W_in(G_y)).
    Öbürleri kopya. Uyanıklık, yaş, yön, konum, bst ve E çağıranındır."""
    a, b = layout(H)[0]['W_in']
    dW = (jnp.clip(G_yavru[:, a:b], -5, 5) - jnp.clip(G_ebeveyn[:, a:b], -5, 5)).reshape(-1, H, I_IN)
    out = {k: ebeveyn[k] for k in KOPYA_ANAHTAR}
    out['Wl'] = jnp.clip(ebeveyn['Wl'] + dW, -5, 5)
    return out
INIT_TRAITS = {'kimyasal': dict(photo=-1.0, chem=2.0, het=-1.0, pred=-3.0),
               'tarafsiz': dict(photo=0.0, chem=0.0, het=-1.0, pred=-3.0)}


def take_ref(p):
    """Kaynakta (C = 1) tek başına uyanık başlangıç kimyasal üreticisinin alımı: chem_rate · ch_c (§24.22)."""
    tr = INIT_TRAITS[p['start']]; z = np.array([tr['photo'], tr['chem'], tr['het'], tr['pred']], float)
    ez = np.exp(np.clip(z, -20, 20)); al = ez / (1 + ez.sum())
    return float(p['chem_rate'] * al[1] ** p['alloc_exp'])


def kappa_ref(p):
    """§24.22 kalibrasyon kuralı: kaynakta alımın göreli gürültüsü = dış duyunun göreli gürültüsü."""
    return 1.0 / (p['sensor_sd'] ** 2 * take_ref(p))


def layout(H):
    sizes = [('W_in', H * I_IN), ('W_h', H * H), ('tau', H), ('b_h', H),
             ('W_out', N_OUT * (I_IN + H)), ('b_out', N_OUT), ('eta', 1),
             ('photo', 1), ('chem', 1), ('het', 1), ('pred', 1), ('neutral', 1)]
    off, d = 0, {}
    for k, n in sizes:
        d[k] = (off, off + n); off += n
    return d, off


def sigmoid(z):
    return 1.0 / (1.0 + jnp.exp(-jnp.clip(z, -30, 30)))


def dip_rock(p, scale=1.0):
    """Kademe 1 kayası; scale > 1 alanı büyütür (yarıçap ve kenar şeridi genişliği ölçeklenir)."""
    shape = tuple(p['shape']); g = np.meshgrid(*[np.arange(s) for s in shape], indexing='ij')
    rock = (g[0] ** 2 + g[1] ** 2) <= (p['rock_R'] * scale) ** 2
    if p['rock_edge_len'] > 0:
        rock |= (g[0] < p['rock_edge_width'] * scale) & (g[1] < p['rock_edge_len'])
    rock &= (g[2] == shape[2] - 1)
    return rock.astype(np.float32)


def statics(p):
    shape = tuple(p['shape']); g = np.meshgrid(*[np.arange(s) for s in shape], indexing='ij')
    total = float(dip_rock(p).sum()) * p['chem_flux']     # toplam akış her zaman Kademe 1 kayasınınki
    if p['source'] == 'dip':
        d = dip_rock(p, p['dip_scale']); rock = d * total / d.sum()
    elif p['source'] == 'homojen':
        # negatif kontrol (§24.12): hacmin her hücresine eşit giriş; eğim yok. Toplam giriş homo_flux
        # (None ise adlandırılan toplam). Enerji eşlemesi için E0'da ölçülen gerçek girişe ayarlanır.
        tot = total if p.get('homo_flux') is None else float(p['homo_flux'])
        rock = np.full(shape, tot / np.prod(shape), np.float32)
    elif p['source'] == 'rampa':
        xr = np.round(g[2] * p['ramp_x_bottom'] / (shape[2] - 1)).astype(int)   # z = 0 yüzey -> x = 0
        r = ((g[0] == xr) & (g[1] < p['ramp_y_len'])).astype(np.float32)
        rock = r * total / r.sum()
    else:
        rock = np.zeros(shape, np.float32)            # 'nokta': her adımda durumdan hesaplanır
    f32 = lambda a: jnp.asarray(a, jnp.float32)
    return dict(rock=f32(rock), total_flux=np.float32(total), z=f32(g[2]),
                x=f32(g[0]), y=f32(g[1]),
                tbuf=f32(np.exp(-p['depth_temp_buffer'] * g[2])),
                toff=f32(p['temp_gradient'] * (2 * g[1] / max(shape[1] - 1, 1) - 1)))


def duvar_don(key, pos, head, mv, shp, dirs):
    """'paralel' duvar kuralı (§24.127 B): yürürken göletin dışına bakan canlının yeni yönü, öbür iki eksenin göletin içinde kalan yönlerinden
    eşit olasılıkla. Yüzde 4, kenarda 3, köşede 2 aday (her boyut ≥ 2). Duvara çarpmayanın yönü değişmez. Döner: (yön, çarpan)."""
    ic = lambda x: ((x >= 0) & (x < shp)).all(-1)
    d = dirs[head]; carpan = mv & ~ic(pos + d)
    izin = ic(pos[:, None] + dirs[None]) & ((dirs[None] * d[:, None]).sum(-1) == 0)
    n = izin.sum(1); k = jnp.minimum(jnp.floor(jax.random.uniform(key, head.shape) * n).astype(jnp.int32), n - 1)
    yeni = jnp.argmax(izin & (jnp.cumsum(izin, 1) - 1 == k[:, None]), 1).astype(head.dtype)
    return jnp.where(carpan, yeni, head), carpan


def make_engine(p, ablate=None, freeze=False, no_repro=False, sleep_off=False, tani=False, tani_duvar=False):
    """ablate: None, 'h', 'zaman', 'atik', 'hepsi' (zaman + atik) ya da 'zamanE' (zaman + enerji düzeyi girdisi).
    tani (sürüm 11): çıktıya bölünme anında uyuyan birey sayısı sütunu eklenir (sınama 10)."""
    cave = p.get('ortam', 'gol') == 'magara'
    shape = tuple(p['shape']); D = len(shape); H = p['H']; M = p['nmax']
    assert D == 3
    lay, GL = layout(H); ncell = int(np.prod(shape))
    dirs = jnp.asarray(make_dirs(D), jnp.int32); shp = jnp.asarray(shape, jnp.int32)
    UP, DOWN = 5, 4          # make_dirs: [+x, -x, +y, -y, +z, -z]; z büyüdükçe derinleşir
    cond = p['condition']; kB = 1.0 if cond == 'I' else 0.0
    ST = statics(p)
    upk = p.get('uptake_kappa'); lam = p.get('perc_scale')
    if lam is not None:
        kap_c = float(lam) / p['sensor_sd'] ** 2
        kap_E = float(lam) / (p['sensor_sd'] ** 2 * take_ref(p))
        temp_sd = 2.0 * p['sensor_sd'] / np.sqrt(float(lam))
    ZAMAN = ('zaman', 'hepsi', 'zamanE')
    # sürüm 11 bayrakları (§24.39 E, §24.42 C, §24.46 D)
    YD = p.get('yavru_durum'); IG = p.get('ic_gurultu'); SD = bool(p.get('say_duzelt', False))
    BS = p.get('benzetim_sifirla')
    if YD not in (None, 'kopya', 'paylas'): raise ValueError(f'yavru_durum: {YD!r}')
    if IG not in (None, 'sabit', 'lam'): raise ValueError(f'ic_gurultu: {IG!r}')
    if BS not in (None, 'hep', 'yari'): raise ValueError(f'benzetim_sifirla: {BS!r}')
    if YD == 'paylas' and IG is None: raise ValueError("yavru_durum='paylas' iç gürültü (ic_gurultu) ister")
    if YD is not None and cond == 'S': raise ValueError('S koşulunda yavru_durum kullanılamaz (§24.39 D)')
    if BS is not None and YD == 'paylas': raise ValueError("benzetim_sifirla ile yavru_durum='paylas' birlikte olmaz")
    DV = p.get('duvar')      # §24.130 B: None = sürüm 12; 'paralel' = yüzeye paralel dönme
    if DV not in (None, 'paralel'): raise ValueError(f'duvar: {DV!r}')
    if DV is not None and min(shape) < 2: raise ValueError("duvar='paralel' her boyutta en az 2 hücre ister")
    kh = kappa_h(p) if IG is not None else None

    def gsl(G, k):
        a, b = lay[k]; return G[:, a:b]

    def lap(A):
        Ap = jnp.pad(A, 1, mode='edge'); L = -2.0 * D * A
        for ax in range(D):
            lo = [slice(1, -1)] * D; hi = [slice(1, -1)] * D
            lo[ax] = slice(0, -2); hi[ax] = slice(2, None)
            L = L + Ap[tuple(lo)] + Ap[tuple(hi)]
        return L

    def vlap(A):
        Ap = jnp.pad(A, [(0, 0)] * (D - 1) + [(1, 1)], mode='edge')
        return Ap[..., :-2] + Ap[..., 2:] - 2.0 * A

    def flat(pos):
        return (pos[:, 0] * shape[1] + pos[:, 1]) * shape[2] + pos[:, 2]

    def gat(F, fi): return F.reshape(-1)[fi]

    def scat(fi, vals, mask):
        return jnp.zeros(ncell, jnp.float32).at[fi].add(jnp.where(mask, vals, 0.0)).reshape(shape)

    def alloc(G):
        z = jnp.stack([gsl(G, k)[:, 0] for k in MODES], 1)
        ez = jnp.exp(jnp.clip(z, -20, 20)); return ez / (1.0 + ez.sum(1, keepdims=True))

    def rock_of(src):
        if p['source'] != 'nokta':
            return ST['rock']
        d2 = (ST['x'] - src[0]) ** 2 + (ST['y'] - src[1]) ** 2
        r = ((d2 <= p['src_R'] ** 2) & (ST['z'] == shape[2] - 1)).astype(jnp.float32)
        return r * ST['total_flux'] / jnp.maximum(r.sum(), 1.0)

    def chem_input(C, rock):
        return rock * jnp.maximum(0.0, 1 - C / p['C_max'])

    def chem_update(C, rock):
        C = C + chem_input(C, rock)
        C = C + p['c_diff'] * lap(C)
        return C * (1 - p['c_decay'])

    def vent_update(V, rock):
        """Kaynak sıvısı izleyicisi (ısı): kimyasalla aynı giriş, yayılma ve seyrelme; tüketim ve doyma yok."""
        V = V + rock
        V = V + p['c_diff'] * lap(V)
        return V * (1 - p['c_decay'])

    def move_source(src, ang, key):
        k1, k2, k3, k4 = jax.random.split(key, 4)
        ang = ang + jax.random.normal(k1) * p['src_turn_sd']
        nx = src[0] + p['src_speed'] * jnp.cos(ang); ny = src[1] + p['src_speed'] * jnp.sin(ang)
        # duvardan yansıma
        ang = jnp.where((nx < 0) | (nx > shape[0] - 1), jnp.pi - ang, ang)
        ang = jnp.where((ny < 0) | (ny > shape[1] - 1), -ang, ang)
        nx = jnp.clip(nx, 0, shape[0] - 1); ny = jnp.clip(ny, 0, shape[1] - 1)
        jump = jax.random.uniform(k2) < p['src_jump_rate']
        jx = jax.random.uniform(k3) * (shape[0] - 1); jy = jax.random.uniform(k4) * (shape[1] - 1)
        return jnp.stack([jnp.where(jump, jx, nx), jnp.where(jump, jy, ny)]), ang

    def light_field(s, light):
        """Gölgeleme: her canlı shade_body, fotosentez payıyla orantılı ek shade_k; yukarıdan aşağı birikimli (kendi hücresi hariç)."""
        al = alloc(s['G']); fi = flat(s['pos'])
        dens = scat(fi, p['shade_body'] + p['shade_k'] * al[:, 0], s['alive'])
        above = jnp.cumsum(dens, axis=2) - dens
        return light * jnp.exp(-p['depth_atten'] * ST['z'] - above)

    def perceive(s, light, temp, nkey):
        """Girdiler (gürültülü); step ve sınamalar ortak kullanır."""
        pos = s['pos']; fi = flat(pos); E = s['E']
        Lf = jnp.zeros(shape, jnp.float32) if cave else light_field(s, light)
        sd = p['sensor_sd'] * jnp.where(s['asleep'], p['sleep_noise_mult'], 1.0)
        noise = jax.random.normal(nkey, (M, 6)) * sd[:, None]
        org = gat(s['F'], fi); chem = gat(s['C'], fi); waste = gat(s['W'], fi)
        light_here = gat(Lf, fi)
        if cave:
            temp_here = p['t_vent'] * gat(s['V'], fi) / s['vref']
        else:
            temp_here = temp * gat(ST['tbuf'], fi) + gat(ST['toff'], fi)
        nxt = jnp.clip(pos + dirs[s['head']], 0, shp - 1)
        ldir = jnp.zeros(M) if cave else (gat(Lf, flat(nxt)) - light_here) / (light_here + p['lightdir_eps'])
        if lam is None:
            chem_o = chem + noise[:, 1]; temp_o = temp_here + 2 * noise[:, 2]; dEp = s['dE_prev']
        else:
            if lam != 1.0:
                noise = noise.at[:, jnp.array([0, 3, 4, 5])].multiply(1.0 / np.sqrt(lam))   # sürüm 7: öbür dış duyular da aynı ölçekte (R10-1)
            slm = jnp.where(s['asleep'], p['sleep_noise_mult'], 1.0); z = noise / sd[:, None]
            # sürüm 9 (R12-2): sayım gürültüsü gerçek Poisson örneklemesiyle; uykuda etkin ölçek κ/slm²
            kc = kap_c / slm ** 2; kE = kap_E / slm ** 2
            chem_o = say(jax.random.fold_in(nkey, 3), kc * jnp.maximum(chem, 0.0), SD) / kc
            temp_o = temp_here + z[:, 2] * temp_sd * slm
            gpp = jnp.maximum(s['gp'], 0.0)
            # sürüm 10 (R14-1): bedel de sayılır; gürültüsüz bedel (sıcaklık stresi) sızıntısı kapanır
            cpp = jnp.maximum(gpp - s['dE_prev'], 0.0)
            dEp = (say(jax.random.fold_in(nkey, 1), kE * gpp, SD) - say(jax.random.fold_in(nkey, 4), kE * cpp, SD)) / kE
        dEin = jnp.tanh(p['dE_scale'] * dEp)
        if ablate in ZAMAN: dEin = jnp.zeros_like(dEin)
        Ein = E / p['e_rep']
        if lam is not None:   # sürüm 9 (R12-3): enerji düzeyi algısı da λ ölçekli gürültülü
            Ein = Ein + jax.random.normal(jax.random.fold_in(nkey, 2), (M,)) * temp_sd / 2 * slm
        if ablate == 'zamanE': Ein = jnp.zeros_like(Ein)
        win = waste + noise[:, 4]
        if ablate in ('atik', 'hepsi'): win = jnp.zeros_like(win)
        x = jnp.stack([org + noise[:, 0], chem_o, temp_o,
                       light_here + noise[:, 3], Ein, win, dEin,
                       jnp.tanh(p['lightdir_gain'] * ldir) + noise[:, 5], jnp.ones(M)], 1)
        return dict(x=x, light_here=light_here, temp_here=temp_here, waste=waste, fi=fi, Lf=Lf)

    def step(s, _):
        ks = jax.random.split(s['key'], 16); key = ks[0]
        tani_say = jnp.float32(0.0)
        t = s['t']; alive = s['alive']; E = s['E']; G = s['G']
        ph = 2 * jnp.pi * t / p['t_day']
        sd_innov = p['weather_sd'] * np.sqrt(1 - p['weather_rho'] ** 2)
        weather = p['weather_rho'] * s['weather'] + jax.random.normal(ks[1]) * sd_innov
        cloud = 1 - p['cloud_effect'] * jnp.clip(-weather / 2, 0.0, 1.0)
        light = p['light_scale'] * jnp.maximum(0.0, jnp.sin(ph)) * cloud
        temp = p['temp_amp'] * jnp.sin(ph - 2 * jnp.pi * p['temp_lag']) + weather
        if cave:
            light = jnp.float32(0.0); temp = jnp.float32(0.0)
        pos = s['pos']
        al = alloc(G); ph_a, ch_a, he_a, pr_a = al.T
        P = perceive(s, light, temp, ks[2])
        x = P['x']; fi = P['fi']; light_here = P['light_here']; temp_here = P['temp_here']; waste = P['waste']
        asleep = s['asleep']
        h = s['h']; pa, pb = s['a'], s['b']
        if ablate in ('h',) + ZAMAN: h = jnp.zeros_like(h); pa = jnp.zeros_like(pa); pb = jnp.zeros_like(pb)
        if IG is not None: h = (pa - pb) / kh
        tau = sigmoid(gsl(G, 'tau'))
        pre = (jnp.einsum('nhi,ni->nh', s['Wl'], x)
               + jnp.einsum('nhk,nk->nh', gsl(G, 'W_h').reshape(M, H, H), h) + gsl(G, 'b_h'))
        if IG is None:
            h = (1 - tau) * h + tau * jnp.tanh(pre)
        else:   # sürüm 11 (§24.38 C): iki havuzlu üretim–yıkım; E[h'] = (1 − τ)h + τ·tanh(pre)
            pa, pb = havuz_adim(jax.random.fold_in(ks[3], 21), pa, pb, tau, pre, kh, SD)
            h = (pa - pb) / kh
        if ablate in ('h',) + ZAMAN: h = jnp.zeros_like(h); pa = jnp.zeros_like(pa); pb = jnp.zeros_like(pb)
        z = jnp.concatenate([x, h], 1)
        out = jnp.einsum('noj,nj->no', gsl(G, 'W_out').reshape(M, N_OUT, I_IN + H), z) + gsl(G, 'b_out')
        # uyku: uykuya geçiş anlık; uyanma wake_steps sürer ve bedel öder
        want = sigmoid(out[:, 1]); r = jax.random.uniform(ks[3], (M,))
        wk = s['wake_t']
        go = ~asleep & (r < p['switch_rate'] * want)
        start_wake = asleep & (wk == 0) & (r < p['switch_rate'] * (1 - want))
        wk = jnp.where(start_wake, p['wake_steps'], jnp.maximum(wk - 1, 0))
        done = asleep & (wk == 0) & ~start_wake & (s['wake_t'] == 1)
        asleep = (asleep | go) & ~done
        if sleep_off:
            asleep = jnp.zeros_like(asleep); wk = jnp.zeros_like(wk); start_wake = jnp.zeros_like(start_wake)
        awake = alive & ~asleep
        cc = al ** p['alloc_exp']; ph_c, ch_c, he_c, pr_c = cc.T
        # kaynaklar
        cnt = scat(fi, 1.0, awake); share_n = jnp.maximum(gat(cnt, fi), 1.0)
        gain_ph = jnp.where(awake, p['light_rate'] * ph_c * light_here / share_n, 0.0)
        w_ch = jnp.where(awake, ch_c, 0.0); w_he = jnp.where(awake, he_c, 0.0)
        sum_ch = scat(fi, w_ch, alive); sum_he = scat(fi, w_he, alive)
        take_ch = p['chem_rate'] * s['C'] * jnp.minimum(sum_ch, 1.0)
        if upk is not None:   # molekül sayımı (Poisson); ortamdan gerçek alım düşülür
            # sürüm 7 (R10-8): sayım yalnızca canlı bulunan hücrelerde, hücre başına bir kez (temsilci = hücredeki en küçük
            # dizinli canlı). Alım yalnızca canlı bulunan hücrelerde sıfırdan büyük olduğu için dağılım sürüm 6 ile aynı;
            # ama bütün ızgarada örnekleme yapılmadığından ~7 kat hızlı. Rastgele sayı akışı sürüm 6'dan farklı.
            ar = jnp.arange(M)
            tem = jnp.full(ncell, M, jnp.int32).at[fi].min(jnp.where(alive, ar, M).astype(jnp.int32))
            rep = alive & (tem[fi] == ar)
            nmol = say(jax.random.fold_in(ks[15], 2), upk * gat(take_ch, fi), SD)   # sürüm 9: hızlı sayım
            take_ch = scat(fi, jnp.minimum(nmol / upk, gat(s['C'], fi)), rep)
        take_he = p['eat_rate'] * s['F'] * jnp.minimum(sum_he, 1.0)
        gain_ch = gat(take_ch, fi) * w_ch / jnp.maximum(gat(sum_ch, fi), 1e-9)
        gain_he = gat(take_he, fi) * w_he / jnp.maximum(gat(sum_he, fi), 1e-9)
        demand = scat(fi, p['q_salt'] * (gain_ph + gain_ch), alive)
        f_cell = jnp.where(demand > 0, jnp.minimum(1.0, s['N'] / jnp.maximum(demand, 1e-12)), 1.0)
        fc = gat(f_cell, fi); gain_ph = gain_ph * fc; gain_ch = gain_ch * fc
        N = s['N'] - demand * f_cell; C = s['C'] - take_ch * f_cell; F = s['F'] - take_he
        gain = gain_ph + gain_ch + gain_he
        gp_new = jnp.where(alive, gain, 0.0)
        # avlanma (Kademe 1 ile aynı)
        att = awake & (jax.random.uniform(ks[4], (M,)) < pr_a)
        kc = jnp.where(alive, fi, ncell)
        order = jnp.argsort(kc, stable=True); sk = kc[order]
        start = jnp.searchsorted(sk, kc, side='left'); end = jnp.searchsorted(sk, kc, side='right')
        count = end - start; ar = jnp.arange(M)
        can = att & (count >= 2)
        rr = jnp.floor(jax.random.uniform(ks[5], (M,)) * jnp.maximum(count - 1, 1)).astype(jnp.int32)
        prey = order[jnp.clip(start + rr, 0, M - 1)]
        prey = jnp.where(prey == ar, order[jnp.clip(end - 1, 0, M - 1)], prey)
        ok = can & ~att[prey] & (jax.random.uniform(ks[6], (M,)) < pr_c * (1 - pr_c[prey]))
        winner = jnp.full(M, M).at[jnp.where(ok, prey, M)].min(ar, mode='drop')
        ok = ok & (winner[prey] == ar)
        val = jnp.maximum(E[prey], 0.0) + p['body']
        gain = gain + jnp.where(ok, p['pred_gain'] * val, 0.0)
        dead_pred = jnp.zeros(M, bool).at[jnp.where(ok, prey, M + ar)].set(True, mode='drop', unique_indices=True)   # sürüm 12
        F = F + scat(fi, (1 - p['pred_gain']) * val, ok)
        kills = s['kills'] + ok.sum()
        # B modülü (Kademe 1 ile aynı)
        pe = (gain - s['pred_prev']) ** 2
        pe_f = s['pe_f'] + p['ema_fast'] * (pe - s['pe_f']); pe_s = s['pe_s'] + p['ema_slow'] * (pe - s['pe_s'])
        LP = jnp.maximum(0.0, pe_s - pe_f)
        wp = jnp.clip(s['wp'] + p['pred_lr'] * (gain - s['pred_prev'])[:, None] * s['z_prev'], -5, 5)
        pred_prev = jnp.einsum('nj,nj->n', wp, z)
        Wl = s['Wl']
        if not freeze:
            m = jnp.tanh(out[:, 2]) + kB * p['lp_gain'] * LP
            Wl = jnp.clip(Wl + (gsl(G, 'eta')[:, 0] * m)[:, None, None] * jnp.einsum('nh,ni->nhi', h, x), -5, 5)
        # yüzme (koş ve yuvarlan)
        p_tumble = sigmoid(out[:, 0] - kB * p['explore_gain'] * LP)
        tumble = awake & (jax.random.uniform(ks[7], (M,)) < p_tumble)
        head = jnp.where(tumble, jax.random.randint(ks[8], (M,), 0, 2 * D), s['head'])
        mv = awake & ~tumble
        if DV == 'paralel':   # yeni fold_in sabiti; var olan akışlar değişmez
            head, carp_ = duvar_don(jax.random.fold_in(ks[8], 401), pos, head, mv, shp, dirs)
        elif tani_duvar:
            carp_ = mv & ((pos + dirs[head] < 0) | (pos + dirs[head] >= shp)).any(1)
        once_ = pos
        pos = jnp.where(mv[:, None], jnp.clip(pos + dirs[head], 0, shp - 1), pos)
        if tani_duvar:        # nötr etikete göre (> 0 istilacı, < 0 yerleşik): yürüyüp yerinde kalan, duvara çarpan, uyanık
            et_ = gsl(G, 'neutral')[:, 0]
            duvar_say = [(x_ & y_).sum().astype(jnp.float32) for x_ in (mv & (pos == once_).all(1), carp_, awake) for y_ in (et_ > 0, et_ < 0)]
        # kaldırma kuvveti: edilgen dikey kayma (uyurken de)
        # kaldırma kuvveti durumu: uyanıkken hedefe yavaşça yaklaşır, uyurken korunur
        b = jnp.where(awake, s['bst'] + (jnp.tanh(out[:, 3]) - s['bst']) / p['buoy_tau'], s['bst'])
        bm = alive & (jax.random.uniform(ks[14], (M,)) < p['buoy_rate'] * jnp.abs(b))
        vdir = jnp.where(b > 0, UP, DOWN)
        pos = jnp.where(bm[:, None], jnp.clip(pos + dirs[vdir], 0, shp - 1), pos)
        # bedeller (A)
        stress = p['temp_cost'] * temp_here ** 2 + p['waste_harm'] * waste
        traits = p['trait_cost'] * (ph_a + ch_a + he_a) + p['pred_cost'] * pr_a + p['attack_cost'] * att
        move_c = p['cost_move'] * (1 + p['photo_move_penalty'] * ph_a) * mv
        waking = asleep & (wk > 0)     # uyanma sürecinde metabolizma uyanık düzeyinde
        cost = jnp.where(awake | waking, p['cost_base'] + stress + traits + move_c,
                         (p['cost_base'] + stress + traits) * p['sleep_factor']) + p['cost_B']
        cost = cost + p['cost_buoy'] * jnp.abs(b) + p['wake_cost'] * start_wake
        cost = jnp.where(alive, jnp.minimum(cost, jnp.maximum(E + gain, 0.0)), 0.0)
        gain = jnp.where(alive, gain, 0.0)
        dE = gain - cost; E = E + dE
        W = s['W'] + scat(fi, p['waste_prod'] * cost, alive)
        N = N + scat(fi, p['q_salt'] * cost, alive)
        age = s['age'] + 1
        starve = alive & (E <= 1e-9); old = alive & (age > p['max_age'])
        dead = starve | old | (alive & (jax.random.uniform(ks[9], (M,)) < p['extrinsic_mort'])) | (alive & dead_pred)
        F = F + scat(fi, jnp.where(dead_pred, 0.0, jnp.maximum(E, 0.0) + p['body']), dead)
        alive_start_gain = gain.sum(); n_start = alive.sum()
        d_age = jnp.where(dead, age, 0).sum().astype(jnp.float32); d_n = dead.sum().astype(jnp.float32)
        alive = alive & ~dead
        new = dict(s)
        new.update(t=t + 1, key=key, weather=weather, alive=alive, E=E, G=G, h=h, a=pa, b=pb, Wl=Wl, wp=wp,
                   pred_prev=pred_prev, pe_f=pe_f, pe_s=pe_s, asleep=asleep, wake_t=wk, bst=b, z_prev=z, dE_prev=dE, gp=gp_new,
                   head=head, pos=pos, age=age, kills=kills,
                   starved=s['starved'] + starve.sum(), old_deaths=s['old_deaths'] + old.sum(),
                   death_age_w=s['death_age_w'] + d_age, death_n_w=s['death_n_w'] + d_n)
        # üreme (D)
        if no_repro and p.get('bolunme_benzetimi', False):
            # sürüm 8 (R11-1): bölünme benzetimi; yalnızca enerji değişir, yavru yok
            spl = alive & (E > p['e_rep'])
            ayr = jnp.where(spl, (E + p['body']) / 2, 0.0)            # yavruya giden enerji + gövde
            N = N + scat(fi, p['q_salt'] * ayr, spl)                  # sürüm 9 (R12-5): yavrunun tuzu hücreye döner
            new.update(E=jnp.where(spl, (E - p['body']) / 2, E), births=s['births'] + spl.sum(), shed=s['shed'] + ayr.sum())
            if tani: tani_say = (spl & new['asleep']).sum().astype(jnp.float32)
            if YD == 'paylas':   # sürüm 11: benzetimde ebeveyne aynı paylaştırma gürültüsü (§24.40 D)
                _, _, ea, eb = paylas_bol(jax.random.fold_in(ks[11], 301), new['a'], new['b'])
                na = jnp.where(spl[:, None], ea, new['a']); nb = jnp.where(spl[:, None], eb, new['b'])
                new.update(a=na, b=nb, h=jnp.where(spl[:, None], (na - nb) / kh, new['h']))
            if BS is not None:   # sürüm 11, T1 (§24.46 D): kalan hücre sürüm 10'un yavru kuralıyla sıfırlanır
                sf = spl if BS == 'hep' else spl & (jax.random.uniform(jax.random.fold_in(ks[12], 201), (M,)) < 0.5)
                a_, b_ = lay['W_in']
                upd = {k: jnp.where(sf.reshape((M,) + (1,) * (new[k].ndim - 1)), 0.0, new[k]) for k in SIFIR_ANAHTAR}
                upd['Wl'] = jnp.where(sf[:, None, None], G[:, a_:b_].reshape(M, H, I_IN), new['Wl'])
                upd['asleep'] = new['asleep'] & ~sf; upd['wake_t'] = jnp.where(sf, 0, new['wake_t'])
                upd['head'] = jnp.where(sf, jax.random.randint(jax.random.fold_in(ks[12], 202), (M,), 0, 2 * D), new['head'])
                new.update(upd)
        if not no_repro:
            rep = alive & (E > p['e_rep'])
            rep_list = jnp.nonzero(rep, size=M, fill_value=M)[0]
            free_list = jnp.nonzero(~alive, size=M, fill_value=M)[0]
            n_rep = rep.sum(); n_free = (~alive).sum(); n_now = alive.sum()
            k = jnp.arange(M); valid = (k < n_rep) & (k < n_free)
            par = jnp.where(valid, rep_list, M + k); slot = jnp.where(valid, free_list, M + k)   # sürüm 12: benzersiz
            parc = jnp.clip(par, 0, M - 1)
            parE = (E[parc] - p['body']) / 2
            E = E.at[par].set(parE, mode='drop', unique_indices=True)
            if cond == 'S':
                alive_list = jnp.nonzero(alive, size=M, fill_value=0)[0]
                ridx = jnp.floor(jax.random.uniform(ks[10], (M,)) * jnp.maximum(n_now, 1)).astype(jnp.int32)
                src_g = alive_list[jnp.clip(ridx, 0, M - 1)]
            else:
                src_g = parc
            Gc = G[src_g] + jax.random.normal(ks[11], (M, GL)) * p['mut_sd']
            a, b_ = lay['W_in']
            setd = lambda arr, v: arr.at[slot].set(v, mode='drop', unique_indices=True)
            if tani: tani_say = (valid & new['asleep'][parc]).sum().astype(jnp.float32)
            if YD is None:   # sürüm 10 yavru kuralı
                cs = dict(Wl=Gc[:, a:b_].reshape(M, H, I_IN), h=0.0, a=0.0, b=0.0, wp=0.0, pred_prev=0.0, pe_f=0.0,
                          pe_s=0.0, z_prev=0.0, dE_prev=0.0, gp=0.0)
            else:            # sürüm 11 'kopya' / 'paylas' (§24.39 D, §24.42 C)
                cs = yavru_kopya({k: new[k][parc] for k in KOPYA_ANAHTAR + ('Wl',)}, Gc, G[parc], H)
                if YD == 'paylas':
                    ya, yb, ea, eb = paylas_bol(jax.random.fold_in(ks[11], 101), new['a'][parc], new['b'][parc])
                    cs.update(a=ya, b=yb, h=(ya - yb) / kh)
                    na = new['a'].at[par].set(ea, mode='drop', unique_indices=True); nb = new['b'].at[par].set(eb, mode='drop', unique_indices=True)
                    new.update(a=na, b=nb, h=new['h'].at[par].set((ea - eb) / kh, mode='drop', unique_indices=True))
            new.update(
                E=setd(E, parE), G=setd(G, Gc), Wl=setd(new['Wl'], cs['Wl']),
                pos=setd(new['pos'], new['pos'][parc]), age=setd(age, 0),
                head=setd(new['head'], jax.random.randint(ks[12], (M,), 0, 2 * D)),
                h=setd(new['h'], cs['h']), a=setd(new['a'], cs['a']), b=setd(new['b'], cs['b']),
                wp=setd(new['wp'], cs['wp']), pred_prev=setd(new['pred_prev'], cs['pred_prev']),
                pe_f=setd(new['pe_f'], cs['pe_f']), pe_s=setd(new['pe_s'], cs['pe_s']), asleep=setd(new['asleep'], False),
                wake_t=setd(new['wake_t'], 0), bst=setd(new['bst'], new['bst'][parc]),
                z_prev=setd(new['z_prev'], cs['z_prev']), dE_prev=setd(new['dE_prev'], cs['dE_prev']), gp=setd(new['gp'], cs['gp']),
                alive=setd(alive, True),
                births=s['births'] + valid.sum(),
                rep_age_w=s['rep_age_w'] + jnp.where(valid, age[parc], 0).sum().astype(jnp.float32),
                rep_n_w=s['rep_n_w'] + valid.sum().astype(jnp.float32))
            if cond == 'S':
                alv = new['alive']; nA = alv.sum()
                do = (t % p['shuffle_every']) == 0
                rk = jnp.where(alv, jax.random.uniform(ks[13], (M,)), 2.0)
                perm_alive = jnp.argsort(rk)
                alive_sorted = jnp.argsort(~alv, stable=True)
                dst = jnp.where((jnp.arange(M) < nA) & do, alive_sorted, M)
                new.update(G=new['G'].at[dst].set(new['G'][perm_alive], mode='drop'),
                           Wl=new['Wl'].at[dst].set(new['Wl'][perm_alive], mode='drop'))
        # kaynak ve alanlar
        src, ang = s['src'], s['src_ang']
        if p['source'] == 'nokta':
            src, ang = move_source(src, ang, ks[15])
        rock = rock_of(src)
        W = W * (1 - p['waste_decay']); W = W + p['waste_diff'] * lap(W)
        cin = chem_input(C, rock).sum()
        C = chem_update(C, rock)
        dec = p['f_decay'] * F; F = F - dec; N = N + p['q_salt'] * dec
        N = N + p['n_diff'] * lap(N)
        kmix = jnp.float32(p['mix_cave']) if cave else jnp.where(jnp.sin(ph) < 0, p['mix_night'], p['mix_day'])
        V = vent_update(s['V'], rock) if cave else s['V']
        N = N + kmix * vlap(N); C = C + kmix * vlap(C); W = W + kmix * vlap(W)
        over = jnp.maximum(N - p['N_max'], 0.0); N = N - over; S = s['S'] + over
        dis = jnp.minimum(S, p['sed_dissolve'] * jnp.maximum(p['N_max'] - N, 0.0)); S = S - dis; N = N + dis
        new.update(W=W, C=C, F=F, N=N, S=S, V=V, src=src, src_ang=ang,
                   chem_in_w=s['chem_in_w'] + cin, win_t=s['win_t'] + 1.0)
        aw = new['alive']
        cols = [aw.sum().astype(jnp.float32),
                jnp.where(aw, new['asleep'], False).sum() / jnp.maximum(aw.sum(), 1),
                temp, light, alive_start_gain, n_start.astype(jnp.float32)]
        if tani: cols.append(tani_say)
        if tani_duvar: cols += duvar_say
        outv = jnp.stack(cols)
        return new, outv

    def chunk(s, n):
        return jax.lax.scan(step, s, None, length=n)

    return dict(step=step, chunk=chunk, chem_update=chem_update, chem_input=chem_input, vent_update=vent_update, rock_of=rock_of, statics=ST, alloc=alloc,
                light_field=light_field, perceive=perceive)


_ENG, _JIT, _CHEM = {}, {}, {}


def _key(p, *extra):
    return _json.dumps(p, sort_keys=True, default=str) + repr(extra)


def cached_engine(p, ablate=None, freeze=False, no_repro=False, sleep_off=False):
    k = _key(p, ablate, freeze, no_repro, sleep_off)
    if k not in _ENG: _ENG[k] = make_engine(p, ablate, freeze, no_repro, sleep_off)
    return _ENG[k]


def cached_chunk(p, n, ablate=None, freeze=False, no_repro=False, sleep_off=False):
    k = _key(p, n, ablate, freeze, no_repro, sleep_off)
    if k not in _JIT:
        eng = cached_engine(p, ablate, freeze, no_repro, sleep_off)
        _JIT[k] = jax.jit(lambda s: eng['chunk'](s, n))
    return _JIT[k]


def warm_chem(p, src):
    """Kimyasal alanın başlangıç dengesi (500 adım, canlısız)."""
    keys = ['shape', 'source', 'rock_R', 'rock_edge_len', 'rock_edge_width', 'ramp_x_bottom', 'ramp_y_len',
            'src_R', 'chem_flux', 'C_max', 'c_diff', 'c_decay']
    k = _key({kk: p[kk] for kk in keys}, tuple(np.round(np.asarray(src), 3)))
    if k not in _CHEM:
        eng = cached_engine(dict(p, condition='0'))
        rock = eng['rock_of'](jnp.asarray(src, jnp.float32))
        C = jnp.zeros(tuple(p['shape']), jnp.float32)
        n = n_warm(p)
        _CHEM[k] = np.asarray(jax.jit(lambda C: jax.lax.fori_loop(0, n, lambda i, c: eng['chem_update'](c, rock), C))(C))
    return _CHEM[k]


def n_warm(p):
    """Isınma süresi: bozunma zaman sabitinin 5 katı (denge %99), en az 500 adım."""
    return int(max(500, 5.0 / p['c_decay']))


def warm_vent(p, src):
    """Kaynak sıvısı izleyicisinin (sıcaklık) başlangıç dengesi ve V_ref."""
    keys = ['shape', 'source', 'rock_R', 'rock_edge_len', 'rock_edge_width', 'ramp_x_bottom', 'ramp_y_len',
            'src_R', 'chem_flux', 'c_diff', 'c_decay']
    k = ('V', _key({kk: p[kk] for kk in keys}, tuple(np.round(np.asarray(src), 3))))
    if k not in _CHEM:
        eng = cached_engine(dict(p, condition='0'))
        rock = eng['rock_of'](jnp.asarray(src, jnp.float32))
        V = jnp.zeros(tuple(p['shape']), jnp.float32); n = n_warm(p)
        V = np.asarray(jax.jit(lambda V: jax.lax.fori_loop(0, n, lambda i, v: eng['vent_update'](v, rock), V))(V))
        _CHEM[k] = (V, float(V.max()))
    return _CHEM[k]


def init_state(p, seed, G_init=None, pos_init=None, src_init=None):
    shape = tuple(p['shape']); D = 3; H = p['H']; M = p['nmax']
    lay, GL = layout(H); rng = np.random.default_rng(seed)
    if src_init is None:
        src_init = (rng.uniform(0, shape[0] - 1), rng.uniform(0, shape[1] - 1)) if p['source'] == 'nokta' else (0.0, 0.0)
    src = np.asarray(src_init, np.float32)
    C = warm_chem(p, src)
    if p.get('ortam', 'gol') == 'magara':
        V, vref = warm_vent(p, src)
    else:
        V, vref = np.zeros(tuple(p['shape']), np.float32), 1.0
    if G_init is None:
        n = p['n0']; G = rng.normal(0, p['init_sd'], (n, GL))
        for k in ['eta', 'neutral']:
            a, b = lay[k]; G[:, a:b] = 0.0
        for k, v in INIT_TRAITS[p['start']].items():
            a, b = lay[k]; G[:, a:b] = v
    else:
        G = np.array(G_init, float); n = len(G)
    if pos_init is not None:
        pos = np.asarray(pos_init, np.int32)
    elif p['start'] == 'tarafsiz':
        pos = np.stack([rng.integers(0, s, n) for s in shape], 1)
    else:
        hot = np.argwhere(C > 0.3)
        if len(hot) == 0:          # homojen kaynak: sıcak bölge yok, her yere rastgele
            pos = np.stack([rng.integers(0, s, n) for s in shape], 1)
        else:
            pos = hot[rng.integers(0, len(hot), n)]

    def full(shape_, v=0.0, dt=np.float32):
        return np.full(shape_, v, dt)
    Gf = full((M, GL)); Gf[:n] = G
    posf = np.zeros((M, D), np.int32); posf[:n] = pos
    a, b = lay['W_in']
    Wl = Gf[:, a:b].reshape(M, H, I_IN).copy()
    alive = np.zeros(M, bool); alive[:n] = True
    E = full(M); E[:n] = p['e0']
    s = dict(t=np.int32(0), key=jax.random.PRNGKey(seed), weather=np.float32(0.0), alive=alive, E=E, G=Gf,
             h=full((M, H)), a=full((M, H)), b=full((M, H)), Wl=Wl, wp=full((M, I_IN + H)), pred_prev=full(M), pe_f=full(M), pe_s=full(M),
             asleep=np.zeros(M, bool), wake_t=np.zeros(M, np.int32), bst=full(M), z_prev=full((M, I_IN + H)), dE_prev=full(M), gp=full(M),
             head=rng.integers(0, 2 * D, M).astype(np.int32), pos=posf, age=np.zeros(M, np.int32),
             kills=np.int32(0), births=np.int32(0), starved=np.int32(0), old_deaths=np.int32(0),
             rep_age_w=np.float32(0), rep_n_w=np.float32(0), chem_in_w=np.float32(0), win_t=np.float32(0), death_age_w=np.float32(0), death_n_w=np.float32(0), shed=np.float32(0),
             src=src, src_ang=np.float32(rng.uniform(0, 2 * np.pi)),
             C=C.astype(np.float32), V=np.asarray(V, np.float32), vref=np.float32(vref), N=full(shape, p['N0']), S=full(shape), F=full(shape), W=full(shape))
    return jax.tree_util.tree_map(jnp.asarray, s)


def stack_states(states):
    return jax.tree_util.tree_map(lambda *xs: jnp.stack(xs), *states)


def unstack(states, i):
    return jax.tree_util.tree_map(lambda x: x[i], states)


def reset_window(states):
    """Kuşak ölçüm penceresini sıfırlar (toplu ya da tekil durum)."""
    s = dict(states)
    for k in ['rep_age_w', 'rep_n_w', 'chem_in_w', 'win_t', 'death_age_w', 'death_n_w']:
        s[k] = jnp.zeros_like(s[k])
    return s


def summary(p, s, eng):
    s = jax.tree_util.tree_map(np.asarray, s)
    lay, _ = layout(p['H']); al = s['alive']; n = int(al.sum())
    if n == 0:
        return dict(N=0, starved=int(s['starved']), old_deaths=int(s['old_deaths']))
    G = s['G'][al]

    def col(k): a, b = lay[k]; return G[:, a]
    z = np.stack([col(k) for k in MODES], 1); ez = np.exp(np.clip(z, -20, 20)); a = (ez / (1 + ez.sum(1, keepdims=True))).mean(0)
    salt = float(s['N'].sum() + s['S'].sum() + p['q_salt'] * (s['F'].sum() + s['E'][al].sum() + p['body'] * n))
    pos = s['pos'][al]
    rock = np.asarray(eng['rock_of'](jnp.asarray(s['src']))) > 0
    rc = np.argwhere(rock)
    if len(rc):
        sub = rc[np.linspace(0, len(rc) - 1, min(len(rc), 400)).astype(int)]
        dist = np.sqrt(((pos[:, None, :] - sub[None, :, :]) ** 2).sum(-1)).min(1)
        dmed = float(np.median(dist))
    else:
        dmed = float('nan')
    return dict(N=n, E=float(s['E'][al].mean()), asleep=float(s['asleep'][al].mean()),
                photo=float(a[0]), chem=float(a[1]), het=float(a[2]), pred=float(a[3]),
                eta=float(np.abs(col('eta')).mean()), neutral=float(np.abs(col('neutral')).mean()),
                eta_mean=float(col('eta').mean()), neutral_mean=float(col('neutral').mean()),
                gen_window=float(s['rep_age_w'] / max(float(s['rep_n_w']), 1.0)),
                depth_mean=float(pos[:, 2].mean()), dist_src_med=dmed, buoy_mean=float(s['bst'][al].mean()),
                temp_vent_mean=float((p['t_vent'] * s['V'].reshape(-1)[(pos[:, 0] * s['V'].shape[1] + pos[:, 1]) * s['V'].shape[2] + pos[:, 2]] / s['vref']).mean()) if p.get('ortam', 'gol') == 'magara' else float('nan'),
                salt=salt, kills=int(s['kills']), births=int(s['births']),
                starved=int(s['starved']), old_deaths=int(s['old_deaths']),
                src_x=float(s['src'][0]), src_y=float(s['src'][1]))


PILOT_KEYS = ('N', 'births', 'starved', 'old_deaths', 'gen_window', 'lifespan', 'salt', 'chem_in_rate', 'extinct')


def pilot_summary(p, s):
    """Yaşanabilirlik pilotu için KÖR özet (§24.10 D): bellek, plastisite, özellik dağılımı, kaynağa
    uzaklık ve kazanç bilgisi içermez. Pilot betikleri yalnızca bu işlevi kullanır."""
    s = jax.tree_util.tree_map(np.asarray, s)
    al = s['alive']; n = int(al.sum())
    salt = float(s['N'].sum() + s['S'].sum() + p['q_salt'] * (s['F'].sum() + s['E'][al].sum() + p['body'] * n))
    wt = max(float(s['win_t']), 1.0)
    out = dict(N=n, births=int(s['births']), starved=int(s['starved']), old_deaths=int(s['old_deaths']),
               gen_window=float(s['rep_age_w'] / max(float(s['rep_n_w']), 1.0)),
               lifespan=float(s['death_age_w'] / max(float(s['death_n_w']), 1.0)), salt=salt,
               chem_in_rate=float(s['chem_in_w']) / wt, extinct=n == 0)
    assert tuple(out) == PILOT_KEYS
    return out


KOSUL_1B = ('N', 'E0', 'E1', 'E2', 'E3')


def params_1b(kosul, speed=None, jump_rate=0.0, **ayar):
    """1b-bellek ayar kalıbı (§24.7, §24.9, §24.11). kosul: N, E0, E1, E2, E3.
    E1–E3 hızları bilgi ölçümünden sonra belirlenir; verilmezse hata verir (yanlışlıkla varsayılanla koşmasın).
    ayar: c_decay, src_R gibi pilotta seçilen değerler."""
    assert kosul in KOSUL_1B, kosul
    q = dict(DEFAULT_E)
    q.update(ortam='magara', condition='0', start='kimyasal', src_turn_sd=0.1, src_jump_rate=0.0,
             shape=(128, 128, 8),   # §24.13: mağarada dikey eksenin işlevi yok; 8 katman
             bolunme_benzetimi=True,   # §24.30 R11-1: standart testte bölünme benzetimi
             test_olcusu='net', test_baslangic='karisik')   # §24.31 R12-1, R12-4
    if kosul == 'N':
        q.update(source='homojen', src_speed=0.0)
    elif kosul == 'E0':
        q.update(source='nokta', src_speed=0.0)
    else:
        if speed is None and jump_rate == 0.0:
            raise ValueError(f'{kosul} için hız (ya da yedek sıçrama oranı) bilgi ölçümünden sonra verilmeli')
        q.update(source='nokta', src_speed=float(speed or 0.0), src_jump_rate=float(jump_rate))
    q.update(ayar)
    return q


TEST_SRC = (63.5, 63.5)   # 128'lik gölette merkez; genel durumda test_src(p)


def test_src(p):
    shape = tuple(p['shape']); return ((shape[0] - 1) / 2.0, (shape[1] - 1) / 2.0)


def standard_pond_test(p, G, pos=None, src_final=None, steps=3000, seed=777,
                       ablate=None, freeze=False, sleep_off=False):
    """Standart gölet testi: üreme kapalı, sabit tohumlu, bütün koşullar için aynı gölet.
    'nokta' kaynağında test, kaynak göletin ortasından başlayarak yapılır ve canlılar evrim sonundaki
    kaynağa göre konumlarını koruyacak biçimde kaydırılır (kaynak aynı hareket kuralıyla hareket eder)."""
    q = dict(p); q['condition'] = 'I' if p['condition'] == 'I' else '0'
    src0 = None
    if p['source'] == 'nokta':
        src0 = test_src(p)
        if pos is not None and src_final is not None:
            shape = tuple(p['shape'])
            off = np.round(np.asarray(src0) - np.asarray(src_final)).astype(int)
            pos = np.array(pos, np.int32); pos[:, 0] = np.clip(pos[:, 0] + off[0], 0, shape[0] - 1)
            pos[:, 1] = np.clip(pos[:, 1] + off[1], 0, shape[1] - 1)
    n0 = len(G)
    if pos is None and p.get('test_baslangic') == 'karisik':
        pos = test_pos(q, seed, n0, src0)
    s = init_state(q, seed, G_init=G, pos_init=pos, src_init=src0)
    f = cached_chunk(q, steps, ablate=ablate, freeze=freeze, no_repro=True, sleep_off=sleep_off)
    s, out = f(s)
    d = test_degeri(p, out, np.asarray(s['E']), np.asarray(s['alive']), float(s['shed']), n0, steps)
    d.update(survival=float(np.asarray(out)[-1, 0] / n0), asleep=float(np.asarray(out)[:, 1].mean()))
    return d


def test_pos(p, seed, n, src=None):
    """Karışık test başlangıcı (§24.31 R12-4): ilk yarı kaynak sıvısının sıcak bölgesinden (C > 0,3), öbür yarı
    kaynaktan yatayda 10–30 hücre uzaklıktaki halkadan (her derinlikte). Sıcak bölge yoksa (homojen kaynak) hepsi rastgele."""
    shape = tuple(p['shape']); rng = np.random.default_rng(10007 + int(seed))
    src = test_src(p) if src is None else src
    C = warm_chem(p, np.asarray(src, np.float32)); hot = np.argwhere(C > 0.3)
    if len(hot) == 0:
        return np.stack([rng.integers(0, s_, n) for s_ in shape], 1).astype(np.int32)
    n1 = n // 2; a = hot[rng.integers(0, len(hot), n1)]
    r = rng.uniform(10.0, 30.0, n - n1); th = rng.uniform(0, 2 * np.pi, n - n1)
    x = np.clip(np.round(src[0] + r * np.cos(th)), 0, shape[0] - 1)
    y = np.clip(np.round(src[1] + r * np.sin(th)), 0, shape[1] - 1)
    z = rng.integers(0, shape[2], n - n1)
    return np.concatenate([a, np.stack([x, y, z], 1)]).astype(np.int32)


def test_degeri(p, out, E, alive, shed, n0, steps):
    """Standart testin ölçüleri. gain: brüt kazanç / hayatta birey-adım (Kademe 1). net: net üretim =
    (ayrılan enerji + Σ hayatta kalanların son enerjisi − başlangıç enerjisi) / (n0 · adım) (§24.31 R12-1; bedeller ve
    ölüm dahil). G: p['test_olcusu']'na göre seçilen (bellek ölçüleri ve ΔF bununla hesaplanır)."""
    out = np.asarray(out); gsum = out[:, 4].sum(); nsum = out[:, 5].sum()
    gain = float(gsum / max(nsum, 1))
    net = float((shed + float(np.asarray(E)[np.asarray(alive)].sum()) - n0 * p['e0']) / (n0 * steps))
    return dict(gain=gain, net=net, G=net if p.get('test_olcusu', 'kazanc') == 'net' else gain)


# ---------------------------------------------------------------- ortak ölçüler (§24.16 F-6)
TEST_SEEDS = (777, 778, 779)
OLCU_KIPLERI = {'M_zaman': dict(ablate='zaman'), 'M_h': dict(ablate='h'), 'M_dis': dict(ablate='atik'),
                'M_hepsi': dict(ablate='hepsi'), 'M_plast': dict(freeze=True), 'M_zamanE': dict(ablate='zamanE')}


def goreli_kayip(g_tam, g_kisitli):
    """Kademe 1 ile aynı tanım: (tam kazanç - kısıtlı kazanç) / tam kazanç; tam kazanç <= 0 ise tanımsız.
    Hem evrimleşen genomların bellek ölçüleri (M_*) hem de belleğin uyum değeri (ΔF) bu işlevle hesaplanır."""
    # sürüm 10 (R14-2): kısıtlı değer alttan 0'da kırpılır; net üretim eksi olabildiği için oran 1'i aşmasın.
    # Brüt kazanç (Kademe 1 ölçüsü) hiçbir zaman eksi olmadığından o ölçüde etkisiz.
    return (g_tam - max(g_kisitli, 0.0)) / g_tam if g_tam > 0 else float('nan')


def bellek_olculeri(p, G, pos=None, src_final=None, steps=3000, seeds=TEST_SEEDS, kipler=None):
    """Standart testte tam kazanç ve her sıfırlama kipindeki göreli kayıp (tohumlar üzerinden ortalama kazanç)."""
    kipler = kipler or list(OLCU_KIPLERI)
    def g(**kw):   # sürüm 9: p['test_olcusu']'na göre ölçü (G); 'gain' anahtarı bu değeri taşır
        return float(np.mean([standard_pond_test(p, G, pos, src_final, steps, sd, **kw)['G'] for sd in seeds]))
    tam = g()
    out = {'gain': tam}
    for k in kipler:
        out[k] = goreli_kayip(tam, g(**OLCU_KIPLERI[k]))
    return out
