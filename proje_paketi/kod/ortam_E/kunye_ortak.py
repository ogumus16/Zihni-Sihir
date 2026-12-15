"""
Ortak künye ad listesi (§24.84 A; D-015 m. 6 (c), AS-42). Sürüm 1, 14 Aralık 2026. Yardımcı; veri üretmez.

Sorun: `aygit` alanı iki betik ailesinde farklı anlam taşıyor:
  * o6_istila.py ve acma_T2.py: aygit = device_kind ('Tesla T4');
  * olcum_A0B0_T4.py ve tani_T1.py sürüm 1: aygit = platform ('gpu'), kart ayrı alanda (device_kind).
Bugün her okuma kendi ailesini okuyor; aileler arası bir karşılaştırma sessizce yanlış çıkar.

Çözüm: eski dosyaların alan adları değişmez (koşulmuş kod değişmez; okunacak eski dosyalar var). Yeni betikler künyeye
ayrıca `ortam` sözlüğünü ORTAK_ADLAR ile yazar. Aileler arası her karşılaştırma `normal()` üzerinden yapılır; aile adı
açıkça verilir, bilinmeyen aile ya da eksik alan durdurur (A2: bilinmeyen durum DUR).
"""
import os, platform as _platform

SURUM = 1
ORTAK_ADLAR = ('kart', 'platform', 'jax', 'jaxlib', 'cuda_eklentisi', 'numpy', 'python', 'xla_flags',
               'matmul_hassasiyeti')
CUDA_PAKETLERI = ('jax-cuda12-plugin', 'jax_cuda12_plugin', 'jax-cuda12-pjrt', 'jax_cuda12_pjrt')

# Aile → {ortak ad: o ailenin alan adı}. Ailede karşılığı olmayan ortak ad listede yoktur (o ailede ölçülmedi).
AILELER = {
    # o6_istila.py sürüm 3 ve 4 (kosul), acma_T2.py'nin okuduğu
    'istila': dict(kart='aygit', platform='platform', jax='jax_surumu', jaxlib='jaxlib_surumu', numpy='numpy_surumu',
                   python='python_surumu', xla_flags='xla_flags', matmul_hassasiyeti='matmul_hassasiyeti'),
    # olcum_A0B0_T4.py (sürüm 10 ölçümü, koşulmuş kod; jaxlib, NumPy, matmul yazmaz)
    'olcum': dict(kart='device_kind', platform='aygit', jax='jax', xla_flags='xla_flags'),
    # tani_T1.py sürüm 1 (hiç koşulmadı; eski sınama dosyaları için)
    'tani_T1_s1': dict(kart='device_kind', platform='aygit', jax='jax', jaxlib='jaxlib', numpy='numpy',
                       python='python', xla_flags='xla_flags', matmul_hassasiyeti='matmul_hassasiyeti'),
    # yeni betikler: künyenin `ortam` alt sözlüğü (ORTAK_ADLAR)
    'ortak': {a: a for a in ORTAK_ADLAR},
}


class EksikKunye(Exception):
    """Karşılaştırılacak bir alan bir tarafta yok ya da aile bilinmiyor (A2: durdurur)."""


def _paket_surumu(adlar):
    try:
        from importlib import metadata
    except ImportError:                                  # pragma: no cover
        return None
    for ad in adlar:
        try:
            return f'{ad} {metadata.version(ad)}'
        except Exception:
            continue
    return None


def ortam():
    """Bu sürecin çalıştırma ortamı, ortak adlarla. jax yüklenir."""
    import jax, numpy as np
    dv = jax.devices()[0]
    try:
        import jaxlib
        jl = getattr(jaxlib, '__version__', None) or jaxlib.version.__version__
    except Exception:                                    # pragma: no cover
        jl = None
    return dict(kart=getattr(dv, 'device_kind', str(dv)), platform=dv.platform, jax=jax.__version__, jaxlib=jl,
                cuda_eklentisi=_paket_surumu(CUDA_PAKETLERI), numpy=np.__version__,
                python=_platform.python_version(), xla_flags=os.environ.get('XLA_FLAGS', ''),
                matmul_hassasiyeti=str(jax.config.jax_default_matmul_precision))


def normal(kunye, aile):
    """Bir ailenin künyesini ortak adlara çevirir. Döner: {ortak ad: değer}; ailede karşılığı olmayan ad yer almaz.
    'ortak' ailesinde künyenin `ortam` alt sözlüğü okunur. Bilinmeyen aile EksikKunye."""
    if aile not in AILELER:
        raise EksikKunye(f'bilinmeyen künye ailesi {aile!r}')
    kaynak = (kunye.get('ortam') or {}) if aile == 'ortak' else kunye
    out = {}
    for ortak, yerel in AILELER[aile].items():
        if yerel in kaynak:
            out[ortak] = kaynak[yerel]
    return out


def karsilastir(k1, aile1, k2, aile2, alanlar):
    """İki künyeyi ortak adlarla karşılaştırır. Döner: farklı alanların listesi (boşsa aynı).
    Bir alan bir tarafta yoksa (ya da değeri None ise) EksikKunye: eksik alan 'aynı' da 'farklı' da sayılmaz (A2)."""
    bilinmeyen = [a for a in alanlar if a not in ORTAK_ADLAR]
    if bilinmeyen:
        raise EksikKunye(f'ortak listede olmayan alan {bilinmeyen}')
    n1, n2 = normal(k1, aile1), normal(k2, aile2)
    eksik = [f'{a} ({aile1})' for a in alanlar if n1.get(a) is None] + \
            [f'{a} ({aile2})' for a in alanlar if n2.get(a) is None]
    if eksik:
        raise EksikKunye(f'künyede eksik alan: {eksik}')
    return [a for a in alanlar if n1[a] != n2[a]]
