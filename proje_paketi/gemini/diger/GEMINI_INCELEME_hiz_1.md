Ekteki JAX kodu bir yapay yaşam simülasyonu. Senden bağımsız bir hız incelemesi ve raporu istiyorum. Yalnızca çalışma hızını ve ekran kartı maliyetini incele; bilimsel tasarımı değerlendirme.

**Dosyalar:** o6_jax_e.py (motor), o6_degerC.py (üremesiz sınama ve evrim araması; `kazanclar`, `es_kos`), o6_istila.py (üremeli koşular; `denge`, `istila`), hiz_dongu.py (denediğimiz hızlandırma), o6_kademe1.py ve kunye_ortak.py (ortak tanımlar).

**Ortam:** Google Colab, Tesla T4, jax ve jaxlib 0.11.1, float32, `XLA_FLAGS=--xla_gpu_deterministic_ops=true`. Bu ayar değişmez, çünkü koşuların bayt düzeyinde tekrarlanması gerekiyor. Izgara 128 × 128 × 8.

**Ölçtüklerimiz (T4, her biri tek ölçüm):**

| Yol | Ayar | Süre |
|---|---|---|
| Üremesiz sınama (100 canlı, nmax 128), 1000 adım, aday başına | toplu (vmap) 8 | 0,51 s |
| aynı | toplu 32 | 0,23 s |
| aynı, iç gürültü açık (`ic_gurultu='sabit'`, `yavru_durum='paylas'`) | toplu 8 / 32 | 1,37 s / 0,34 s |
| `say()` ve `binom()`'daki 80 adımlık `fori_loop` açılınca (hiz_dongu.py) | toplu 8 / 32 | 0,25 s / 0,20 s |
| aynı, iç gürültü açık | toplu 8 / 32 | 0,26 s / 0,21 s |
| Üremeli koşu (nmax 3000), 100 adım, tek kopya | deterministik / varsayılan | 0,45 s / 0,43 s |
| Üremeli koşu, 100 adım, vmap ile 8 kopya | deterministik / varsayılan | 2,69 s / 0,43 s |

Döngülerin açılması bütün son durum dizilerinde bayt düzeyinde aynı sonucu verdi. T4, L4 ve A100 bu işte neredeyse aynı adım hızını veriyor. Profil almadık.

**Bizim için önemli olan:** aynı tohumla bütün durum dizilerinin bayt düzeyinde aynı kalması. Rastgele sayı akışlarını, işlem sırasını ya da modeli değiştiren bir fikrin varsa onu da yaz, ama bunu açıkça işaretle.

**Raporunda şunlar olsun:**
1. Döngüler açıldıktan sonra kalan sürenin nerede geçtiği (kod satırlarıyla) ve bunun nasıl ölçüleceği.
2. Üremeli yolda vmap altındaki 6 katlık yavaşlamaya hangi işlemlerin neden olduğu ve aynı baytları veren daha hızlı bir yazımın olup olmadığı.
3. Bulduğun bütün tasarruf olanakları, beklenen kazanca göre sıralı. Kod dışındakiler de dahil: toplu boyut, derleme, veri aktarımı, evrim aramasının akışı, oturum düzeni, kart seçimi. Her biri için: değişecek satırlar ve kod; bayt eşitliği korunur mu, neden ya da hangi koşulda bozulur; beklenen kazanç; buna ne kadar güvendiğin; riski.
4. Bayt eşitliğini bozan ama çok kazandıran yollar, ayrı bir başlıkta: neyin değişeceğiyle birlikte.
5. hiz_dongu.py'deki değişiklikte gözden kaçırdığımız bir hata ya da risk var mı?

Bir şeyi çalıştırıp ölçtüysen sonucunu ve ortamını yaz; ölçmediysen tahmin olduğunu belirt. Emin olmadığın yerde bunu söyle.
