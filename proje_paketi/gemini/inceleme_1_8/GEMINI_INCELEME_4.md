# Dördüncü bağımsız inceleme: sürüm 9 düzeltmelerinin denetimi (29 Kasım 2026)

Sen bağımsız bir hakemsin. Üçüncü incelemende (red team 12; o6_deney_tasarimi.md §24.31) altı bulgu verdin. Hepsi doğrulandı ve kodlandı; ardından kendi denetimimden (red team 13) dört bulgu daha çıktı. Bu incelemenin amacı:

1. Düzeltmelerin doğru uygulanıp uygulanmadığını denetlemek.
2. Düzeltmelerin yeni bir sorun yaratıp yaratmadığını bulmak.
3. Aşama C'nin ana koşusuna (L4'te yaklaşık 10 saat) geçmeden önce kalan engel olup olmadığını söylemek.

Onay vermek değil, hata bulmak istiyoruz. İddialarını işlev ve satır adıyla göster.

## Değişiklikler (§24.31)

- **R12-1, ölçü:** Standart testin ölçüsü artık "net üretim": (bölünmelerde ayrılan enerji + hayatta kalanların son enerjisi − başlangıç enerjisi) / (n0 · adım). İşlevler: `test_degeri`, `standard_pond_test`, `bellek_olculeri`, ve o6_degerC.py'de `kazanclar`. ΔF ve bütün M ölçüleri bununla ölçülüyor. Ö17'nin birincil ölçüsü M_zaman'ın birimi böylece değişti (veriden önce).
- **R12-2, sayım:** Yeni `say` örnekleyicisi: ortalama ≤ 30 iken tam Poisson (sabit 80 adımlı ters dağılım), daha büyükse Gauss. Alım, algılanan kimyasal (sayım/κ_c) ve algılanan enerji değişimi (gp'nin sayımı) bununla örnekleniyor. Uykuda etkin sayım ölçeği κ/slm².
- **R12-3, enerji düzeyi:** λ verildiğinde enerji düzeyi algısına sensor_sd/√λ gürültü ekleniyor.
- **R12-4, başlangıç:** `test_pos` klonların yarısını sıcak bölgeye, yarısını kaynaktan yatayda 10–30 hücre uzağa yerleştiriyor. Standart test, `kazanclar` ve rekabet (`asama_rekabet`; konumlar karıştırılarak) aynı kuralı kullanıyor.
- **R12-5, tuz:** Bölünme benzetiminde yavrunun tuzu hücreye geri veriliyor; ayrılan enerji `shed` sayacına yazılıyor.
- **R12-6, arama:** ES'te σ doğrusal olarak 0,25'ten 0,05'e iniyor (Adam ile). Başlangıçlar: `rastgele_genis`, `el_yazimi`, `el_yazimi_2` (öbür kanaldaki en iyi elle yazılmış strateji; `asama_el` içinde).
- **R13-1:** Net üretim ≤ 0 olan λ "standart testte yaşanamaz" sayılıyor ve koşul olamıyor.
- **R13-3:** ΔI (§24.25) eski algı modeliyle ölçüldü; yeniden ölçülecek.

## Paket

| Dosya | Ne |
|---|---|
| o6_deney_tasarimi.md | Deney günlüğü; özellikle §24.26–§24.31 |
| o6_jax_e.py | Motor, sürüm 9 (`say`, `perceive`, `step` içinde uptake ve bölünme benzetimi, `test_pos`, `test_degeri`, `standard_pond_test`, `params_1b`) |
| o6_degerC.py | Aşama C, sürüm 4 |
| test_o6_e9.py | Sürüm 9 sınamaları (24/24) |
| test_o6_degerC.py | Aşama C sınamaları (36/36) |
| o6_kademe1.py | Kilitli Kademe 1 tanımları |

## Sorular

Her soru için şunları yaz: bulgu, önem (kritik / önemli / küçük), varsa kodda yeri, önerin.

1. **`say` işlevi:** Ters dağılım döngüsü doğru mu? Sınır durumlarını değerlendir: m = 0, m çok küçük, m = 30 civarı, float32'de exp(−30), ve u'nun F'ye çok yakın olduğu durum. Gauss dalına geçişte (m > 30) bir süreksizlik ya da yanlılık var mı? Ortalama 30'un biraz üstünde kalan Gauss yaklaşımı, algı ekseninin sonuçlarını etkileyecek kadar sahte bilgi taşır mı?
2. **Algı:** Kimyasal algısı artık sayım/κ_c: en gürültülü uçta değerler 0 ya da ~10, ~20, … Bu ağır kuyruklu girdi, ağın (tanh'lı iç birimler, sigmoid çıkışlar) belleksiz ya da bellekli stratejilerine yapay bir avantaj ya da dezavantaj verir mi? Enerji değişimi algısında `dE_prev + (sayım(gp)/κ_E − gp)` doğru mu (gp yenidoğanda 0)?
3. **Net üretim ölçüsü:** Tanım evrimdeki uyumu temsil ediyor mu? Ölen canlının son enerjisi (organik maddeye gidiyor) ve hayatta kalanların bölünme eşiğinin altında kalan enerjisi doğru işleniyor mu? Ölçünün sıfır ya da eksi olabilmesi göreli kayıp tanımını (goreli_kayip) nasıl etkiler? R13-1 kuralı yeterli mi?
4. **Karışık başlangıç:** 10–30 hücrelik halka ve 1000 adımlık kısa test (ES seçimi) birbiriyle uyumlu mu: kaynaktan 30 hücre uzaktaki bir klonun kaynağa ulaşması için 1000 adım yeterli mi? Halka kuralı belleğin değerini (ΔF) belleğin gerçekte işe yaradığından fazla ya da az gösterebilir mi?
5. **Ölçüler arası tutarlılık:** ΔF ile M_zaman artık aynı ölçüyle ve aynı başlangıçla ölçülüyor. Evrimleşmiş genomların M_zaman ölçümünde de karışık başlangıç kullanılacak (Kademe 1'deki "evrim sonundaki konum" kuralı yerine). Bunun Ö17 sınaması açısından sakıncası var mı?
6. **Geriye kalan sızıntılar:** Sürüm 9'da λ eksenini dolanan ya da standart testin evrimden ayrışmasından doğan başka bir yol görüyor musun?
7. **Ana koşuya hazır mı?** Bir şeyi değiştirmeden koşu başlatılırsa en olası başarısızlık nedeni ne olur?
8. **Sorulmayan ama önemli bulduğun her şey.**

## Yanıt biçimi

1. Önce en fazla 5 maddelik bir özet: en önemli bulgular, önem sırasına göre.
2. Sonra sorulara sırayla yanıt.
3. En sonda, sorulmayan bulgular.

Türkçe yanıt ver.
