# Üçüncü bağımsız inceleme: standart testin geçerliliği (28 Kasım 2026)

Sen bağımsız bir hakemsin. İkinci incelemen (red team 10, o6_deney_tasarimi.md §24.29) kodu kapsıyordu; bulguların işlendi. Ardından aşama C'nin (belleğin uyum değeri ΔF) ilk gerçek koşusu yeni bir sorun ortaya çıkardı. Koşu durduruldu ve düzeltildi (red team 11, §24.30). Bu incelemenin amacı, düzeltmenin yeterli olup olmadığını ve aynı türden başka sorunlar kalıp kalmadığını bulmak. Onay vermek değil, hata bulmak istiyoruz. Emin olmadığın yerde bunu söyle. İddialarını işlev ve satır adıyla göster.

## Ne oldu (kısa)

- Aşama C, evrimden önce, her algı düzeyi λ için bellekli ve belleksiz en iyi stratejiyi arıyor. Arama elle yazılmış stratejiler ve evrim stratejisiyle yapılıyor. ΔF şöyle tanımlı: ΔF = (G_bellekli − G_belleksiz) / G_bellekli.
- G, "standart test"te ölçülüyor: 100 klon, üreme yok, 3000 adım. Evrimleşmiş genomların bellek ölçüsü M_zaman da aynı testle ölçülüyor.
- İlk koşuda λ = 1/1024'te en iyi strateji belleksiz çıktı ve büyük ölçüde enerji düzeyi girdisine dayanıyordu (M_zamanE = 0,77). Ayrıntılar §24.30'daki tabloda.
- **Teşhis (R11-1):** Üreme kapalı olduğu için standart testte enerji bölünmeyle sıfırlanmıyor ve sınırsız birikiyor (2000 adımda 40,9; bölünme eşiği e_rep = 10). Enerji düzeyi girdisi o ana kadarki alımın gürültüsüz bir toplamına, yani testin yarattığı yapay bir yavaş belleğe dönüşüyor. Evrimde canlı e_rep'te bölünüyor. Rekabette aynı belleksiz genom hızla çöktü.
- **Düzeltme (o6_jax_e.py sürüm 8, `bolunme_benzetimi`):** Üreme kapalıyken enerjisi e_rep'i aşan canlı (E − body)/2'ye iniyor, yavru oluşmuyor. 1b'nin bütün standart test ölçülerine uygulanıyor.
- **R11-2:** Rekabette ilk 2000 adım 100 adımda bir gözleniyor.

## Paket

| Dosya | Ne |
|---|---|
| o6_deney_tasarimi.md | Deney günlüğü; özellikle §24.24–§24.30 |
| o6_jax_e.py | Motor, sürüm 8. Değişiklik: `step` içinde `no_repro and bolunme_benzetimi` bloğu; `params_1b` |
| o6_degerC.py | Aşama C, sürüm 3. Değişiklikler: `_gozlem_takvimi`, `asama_rekabet` |
| test_o6_e8.py | Sürüm 8 sınamaları (8/8) |
| test_o6_degerC.py | Aşama C sınamaları (33/33) |
| o6_kademe1.py | Kilitli Kademe 1 tanımları (motor buradan varsayılanları alır) |
| kosu_ilk.log | İlk koşunun günlüğü (λ = 1/1024 tam, λ = 1/256 yarım) |

## Sorular

Her soru için şunları yaz: bulgu, önem (kritik / önemli / küçük), varsa kodda yeri, önerin.

1. **Düzeltme doğru mu?** Bölünme benzetimi `step` içinde doğru yerde mi: ölüm denetiminden sonra mı, kazanç ve bedelle tutarlı mı? Gerçek üremedeki enerji paylaşımını (parE = (E − body)/2) birebir yansıtıyor mu? Yavrunun enerjisinin ve gövdesinin sistemden çıkması bir sorun yaratır mı (tuz dengesi, organik madde)?

2. **Yeterli mi?** Standart test (100 klon, üreme yok) ile evrimdeki ortam (~900 canlı, üreme ve ölüm, kalabalık, yerel tükenme, yeni doğanlar) arasındaki öbür farkları listele. Bunlardan hangisi ΔF'yi ya da M_zaman'ı, enerji deposu sorunu gibi gerçekçi olmayan bir bilgi kanalı ya da ödül üzerinden bozabilir? Örnekler:
   - yaş (testte sıfırlanmıyor, max_age);
   - yoğunluk ve kaynak çevresinde kalabalık;
   - testin başında herkesin aynı enerjiyle ve kaynak çevresinde başlaması;
   - yeni doğanların durumu (h, dE_prev, gp, bst sıfır);
   - uyku;
   - atık birikimi;
   - test süresi (3000 adım) ile ömür ve kuşak süresi oranı.

3. **Enerji düzeyi kanalı:** Belleksiz ailede enerji düzeyi girdisi hâlâ serbest (R8-5). Düzeltmeden sonra bu kanal açlık durumunu (e_rep/2 ile e_rep arası) taşıyor ve gürültüsüz algılanıyor. ΔF ve M_zaman "hızlı iç bellek" ölçüsü olarak kalabilir mi, yoksa bu kanal yine λ eksenini dolanan bir yol mu? Enerji algısına da λ ölçekli gürültü eklemeli miyiz? Gerekçesini yaz.

4. **Rekabet ile standart test çelişkisi:** İlk koşuda tek başına daha düşük kazanç veren bellekli genom rekabeti kazandı. Düzeltmeden sonra bu çelişki kalırsa ΔF'nin standart testle ölçülmesini sürdürmeli miyiz? Alternatif: ΔF'yi üreme açık bir düzende ölçmek, örneğin her ailenin en iyi genomuyla başlatılmış, mutasyonsuz, kısa nüfus koşularında nüfus büyüklüğü ya da büyüme hızı olarak. Bunun yararlarını ve sakıncalarını değerlendir. Ö17'nin ön kayıtlı birincil ölçüsü M_zaman de standart testte ölçülüyor; bu ikisinin tutarlılığını da düşün.

5. **Arama:** Rastgele ve Kademe 1 başlangıçlı evrim stratejisi koşuları iki ailede de ~0,10'da takıldı; en iyi çözümler elle yazılmış başlangıçlardan geldi. Bu ~0,10 çözümü büyük olasılıkla nedir? Aramanın bu yerel çözümden kurtulması için tasarımı (σ, nüfus, kuşak, başlangıçlar, kısa test uzunluğu) nasıl değiştirmeli? Değişiklik hesap yükünü ne kadar artırır?

6. **Başka sızıntılar:** Kodda, testin yapısından doğan ve bir stratejiye gerçekte olmayan bilgi ya da ödül veren başka bir yol görüyor musun? Örnekler: test kaynağın her zaman göletin ortasında olması; başlangıç konumlarının kaynak çevresindeki sıcak bölgeden seçilmesi; ortak rastgele sayılar.

7. **Sorulmayan ama önemli bulduğun her şey.**

## Yanıt biçimi

1. Önce en fazla 5 maddelik bir özet: en önemli bulgular, önem sırasına göre.
2. Sonra sorulara sırayla yanıt.
3. En sonda, sorulmayan bulgular.

Türkçe yanıt ver.
