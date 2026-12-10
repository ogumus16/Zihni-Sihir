# İkinci bağımsız inceleme: kod ve aşama C tasarımı (28 Kasım 2026)

Sen bağımsız bir hakemsin. Bir yapay yaşam deneyinin tasarımını ve kodunu inceleyeceksin. Birinci incelemen (red team 7; o6_deney_tasarimi.md §24.23) yalnızca belgelere dayanıyordu ve kod görülmemişti. Bu sefer kod da pakette. Amaç hata bulmak; onay vermek değil. Emin olmadığın yerde bunu söyle. Kodu çalıştıramıyorsan, iddialarını satır ve işlev adıyla göster ki doğrulanabilsin.

## Bağlam (kısa)

- **Deney:** 1b-bellek. Karanlık bir mağarada (128 × 128 × 8) tek hücreli canlılar bir kimyasal kaynaktan beslenir. Canlıların küçük tekrarlayan bir ağı (4 gizli birim) var; kimyasalın yönünü uzamsal olarak algılayamazlar, yalnızca zaman içinde karşılaştırabilirler.
- **Öngörü (Ö17, üçüncü yazım, §24.26):** Algısal sayım ölçeği λ ekseninde, evrimleşen bellek kullanımı (M_zaman) evrimden önce ölçülen belleğin uyum değeriyle (ΔF) sıralı olarak artar; N ve E3'te sıfıra yakındır.
- **Senin önerilerinden sonra yapılanlar:**
  - §24.24: eksenin tanımı. Gerçek alım κ_u ≈ 259'da Poisson gürültülü ve bütün koşullarda sabit; λ yalnızca algı gürültüsünü değiştirir (kimyasal, enerji değişimi ve sıcaklık kanallarında aynı ölçekte).
  - §24.25: motorun sürüm 6'sı. Bilgi değeri ΔI, λ ile tekdüze artıyor (0,017 → 0,052 bit; kaynağa yakın bantta 0,04 → 0,26).
  - §24.26: Ö17'nin yeniden yazımı, koşul seçim kuralı ve senin G-1'ine göre düzeltilmiş yorum ağacı.
  - §24.27: aşama C tasarımı ve red team 8.
  - §24.28: aşama C kodu (o6_degerC.py) ve red team 9.
- **Sırada:** Aşama C (ΔF ölçümü) Colab'da çalıştırılacak, ama ancak bu inceleme bittikten sonra. Henüz hiçbir evrim verisi ve hiçbir tam ölçekli ΔF verisi yok. Küçük gölette yapılan uçtan uca denemenin sayıları veri değildir.

## Paket

| Dosya | Ne |
|---|---|
| o6_deney_tasarimi.md | Deney günlüğünün tamamı. Asıl ilgili bölümler §24.20–§24.28; Kademe 1 bağlamı için §11–§19 |
| zeka_modeli_deney_ozeti.md | Modelin deneyle ilgili özeti. Ö17'nin oradaki hâli eski; güncel hâli §24.26'da |
| o6_jax_e.py | Simülasyon motoru, sürüm 6 (JAX). Değişiklikler: `uptake_kappa`, `perc_scale`, `take_ref`, `kappa_ref`, `perceive`, `step` içinde `upk` ve `gp`, `ablate='zamanE'` |
| o6_kademe1.py | Kilitli Kademe 1 tanımları (motor buradan varsayılanları ve yönleri alır); değiştirilmez |
| o6_bilgi.py | Bilgi değeri ΔI ölçümü, sürüm 2 (izleyici yüzücüler, lojistik bağlanım) |
| o6_bilgi_lambda.py | λ ızgarasında ΔI |
| o6_degerC.py | Aşama C: ΔF(λ) (elle yazılmış stratejiler, evrim stratejisi, bağımsız tohumlarda ΔF, rekabet doğrulaması) |
| test_o6_e6.py | Sürüm 6 sınamaları (22/22) |
| test_o6_degerC.py | Aşama C sınamaları (18/18) |

## Sorular

Her soru için şunları yaz: bulgu, önem (kritik / önemli / küçük), varsa kodda yeri (işlev ve satır), önerin.

### A. Motor (o6_jax_e.py sürüm 6)

1. **Poisson alım:** `step` içinde `take_ch`, `nmol = poisson(upk · take_ch)`, `take_ch = min(nmol / upk, C)`. Ortamdan düşülen miktar, kazanç paylaşımı ve tuz (q_salt, f_cell) bu gerçek alımla tutarlı mı? Aynı hücrede birden çok canlı varken (sum_ch > 1 kırpılması) sayım doğru yerde mi yapılıyor? Korunumu bozan bir yol görüyor musun?
2. **Algı gürültüsü (`perceive`, `lam` dalı):**
   - Kimyasal: `chem + z·√(C/κc)·slm`.
   - Sıcaklık: `z·temp_sd·slm`.
   - Enerji: `dE_prev + zE·√(gp/κE)·slm`, sonra `tanh(dE_scale · dEp)`.

   Bunlar §24.24'teki tanımlarla birebir uyuşuyor mu? `gp` (önceki adımın kazancı) yenidoğanlarda ve ölülerde doğru sıfırlanıyor mu? Gürültünün `tanh` içine girmesinin bir yanlılık yaratıp yaratmadığını değerlendir.
3. **Rastgele sayı akışları:** Yeni gürültüler `fold_in` ile türetiliyor; iki parametre None iken sonuçların sürüm 5 ile birebir aynı olduğu sınandı. Aynı anahtarın iki farklı amaçla kullanıldığı (ilişkili gürültü üreten) bir yer görüyor musun? Özellikle `noise` (z) ile `fold_in(nkey,1)` (zE) ve `fold_in(ks[15],2)` (Poisson).
4. **Bellek sıfırlama kipleri:**
   - 'zaman': h ve dEin sıfır.
   - 'zamanE': ek olarak enerji düzeyi girdisi sıfır.

   Bu kipler, zaman bilgisi taşıyan bütün hızlı kanalları kapatıyor mu? Gözden kaçan bir yol var mı (ör. `Wl` plastik ağırlıklar, `bst` kaldırma durumu, `pred_prev`, `pe_f`/`pe_s` öğrenme ilerlemesi izleri, `z_prev`, uyku durumu)?

### B. Bilgi ölçümü (o6_bilgi.py sürüm 2)

5. İzleyicilerin algısı ve kazancı motorla aynı kuralları mı izliyor (Poisson alım, algı gürültüsü, `gp`)? Sınamada kimyasal gürültü oranı 1,001 çıktı. Gözden kaçan bir fark var mı?
6. ΔI'nin hesabını denetle: eşitlik ve duvar dışlaması, öznitelikler, ridge, eğitim/sınama bölmesi, bit dönüşümü. §24.25'teki λ'ya göre artışı ölçüm hatasıyla açıklayan bir yol var mı?

### C. Aşama C (o6_degerC.py)

7. **Yapısal belleksizlik maskesi (`duzen`):** W_in, W_h, W_out'un h sütunları ve W_out[:, 6] (dEin) sıfır. Belleksiz genomun geçmişe erişebildiği başka bir yol var mı?
   - Enerji düzeyi girdisi (bilinçli olarak serbest; R8-5).
   - Uyku durumu.
   - Kaldırma durumu `bst`.
   - Değer çıkışı (out[2]) ile `eta = 0` iken bir etki.
   - Atık girdisi (canlının kendi bıraktığı iz; dış bellek).

   Bunlardan hangisi ΔF'yi anlamlı biçimde kirletebilir?
8. **R9-1 kararı:** ΔF'de bellekli ailenin en iyisi seçilirken belleksiz adaylar da sayılıyor (bellekli aile belleksizi kapsadığı için). Bu karar doğru mu? Seçim tohumlarında ΔF ≥ 0'ı zorlarken bağımsız tohumlarda bir yanlılık yaratıyor mu? E3 kuralı (ΔF'nin %90 GA üst sınırı < en yüksek ΔF'nin %10'u) bu tanımla nasıl etkilenir?
9. **Evrim stratejisi (`es_kos`):** Ters işaretli örnekleme, sıra dönüşümü, gradyan formülü, σ = 0,1 ve lr = 0,05. Parametre ölçekleri çok farklı (tau logit, ağırlıklar, b_out[1] = −10 başlangıcı); tek σ uygun mu? 100 kuşak ve 64 aday yeterli mi? Ortak rastgele sayılarla tek tohumda (777) seçim, uzun bütünleme gerektiren gürültülü uçta yanlılık yaratır mı (R8-1)?
10. **Elle yazılmış EMA filtresi (`ema`):** W_in = 1 ve tanh(chem) ile iki birim. τ ızgarası ve w ızgarası, kimyasalın gerçek değer aralığında (0–1) ve λ'nın gürültülü ucunda anlamlı bir filtre üretiyor mu? Strong ve ark. (1998) ile tutarlı mı? Eksik bir strateji (ör. dEin üzerinden kinezis, uyku temelli strateji) alt sınırı zayıflatıyor mu?
11. **ΔF'nin belirsizliği (`asama_df`):** 6 bağımsız tohumla eşleştirilmiş bootstrap. Bu, E3 ve L1/L2 seçim kuralı için yeterli mi? R9-4'teki yedek kuralı (ızgarayı aşağı uzatma, sonra 12 tohum) değerlendir.
12. **Rekabet doğrulaması (`asama_rekabet`):** Nötr gen etiketi, mutasyon kapalı, r formülü (tükenen gruba 0,5 düzeltmesi), 3 gölet, 20 000 adım. Kademe 1 rekabet testindeki tavan etkisi (§13.3: tükenen grup r'yi sabitledi) burada da olur mu? Aynı genomun kendisiyle yarışı (sürüklenme ölçeği) zorunlu bir kontrol mü olmalı?
13. **Kod hataları:** Görebildiğin her türlü hata. Örnekler: toplu değerlendirmede dolgu, `nmax`, `test_src`, tohum listeleri, JSON kayıt ve yeniden başlatma mantığı, `--kucuk` ve `--hiz` dalları, `bellek_olculeri` çağrısı, `_yalniz_bellekli`.

### D. Tasarım düzeyi

14. Aşama C sonucu (ΔF'nin λ'ya göre profili) Ö17'yi sınamak için gerekli ve yeterli bir manipülasyon denetimi mi? ΔF'nin standart testte (klon nüfusu, üreme yok) ölçülmesi, evrimdeki seçilim ortamından ne kadar uzak?
15. §24.26'daki koşul seçim kuralı ve yorum ağacı yanlışlanabilirliği yeterince koruyor mu? Önceki incelemendeki G-1 sorunu giderildi mi, yoksa yeni bir kaçış yolu açıldı mı?
16. Ön kayıttan önce yapılması gereken ama planda olmayan bir adım görüyor musun?

## Yanıt biçimi

1. Önce en fazla 5 maddelik bir özet: en önemli bulgular, önem sırasına göre.
2. Sonra sorulara sırayla yanıt.
3. En sonda, sorulmayan ama önemli bulduğun her şey.

Türkçe yanıt ver.
