# Yedinci bağımsız inceleme: iç durum gürültüsünün kalibrasyonu, ağırlık sınırı, etkenlerin ayrılması ve yavru durumu (1 Aralık 2026)

## Kullanıcıya not (Gemini'ye gönderilmez)

Bu inceleme **veriye kördür**. Amaç, aşağıdaki kuralların aşama C uzun koşusunun çıktıları açılmadan, bağımsız bir hakemin görüşüyle kilitlenmesidir.

- **3 Aralık 2026 eki:** Mesaj 3 eklendi (o6_onkosul.py'nin bağımsız incelemesi; D-002, N-009). Üç mesaj aynı sohbette, sırayla; Mesaj 3, Mesaj 2'nin yanıtından sonra. Mesaj 1 ve 2 daha önce gönderildiyse yalnızca Mesaj 3'ü aynı sohbete gönder.
- İki mesajı **aynı sohbette, sırayla** gönder. Mesaj 2'yi, Gemini Mesaj 1'i yanıtladıktan sonra gönder. Gemini 6 ile aynı sohbet olabilir (ölçütü orada kendisi yazdı) ama zorunlu değil; Mesaj 1 ölçütü yeniden veriyor.
- **Ekle:** `zeka_modeli_deney_ozeti.md` (proje bilgisinde `proje_paketi/gemini/`; içindeki Ö17 eski yazım, güncel yazım Mesaj 1'de) ve isteğe bağlı `o6_jax_e.py` (sürüm 10, `feddeaec49eec69c`; sonuç içermez).
- **Eklenmeyecekler:** `o6_deney_tasarimi.md`, `o6_deney_tasarimi_2.md` (§24.39'da benim eğilimim yazılı; hakemin tarafsızlığı için verilmez), `dayanak_agi.md`, `dayanak_agi_notlar.md`, `02_GUNCEL_DURUM.md`, aşama C çıktıları ve `YZ_Deney\dayanak_agi` yansısı. Bunlarda ΔF değerleri ve rekabet sonuçları var.
- Gemini veri isterse verme: "Bu inceleme bilerek veriye kör tutuluyor."
- Yanıtları `GEMINI_INCELEME_7_yanit.md` adıyla sakla (ya da sohbete yapıştır). Değerlendirme bir çalışma oturumunda yapılır; sonuç §24.40'a kaydedilir.
- **Zamanlama:** Uzun koşunun çıktıları Gemini'nin yanıtı değerlendirilip kurallar kilitlenene kadar açılmaz. Yanıt gecikirse yedek usul (§24.37 B): iki biçim veriden önce kayda geçer, biri birincil biri sağlamlık.

---

## Mesaj 1 (ekle: zeka_modeli_deney_ozeti.md; isteğe bağlı o6_jax_e.py)

Sen bağımsız bir hakemsin. Bu inceleme bilerek veriye kör tutuluyor: deneyin hiçbir sonucunu görmeyeceksin. Senden, sonuçları bilinmeden kilitlenecek bir kalibrasyon kuralı hakkında karar istiyoruz. Bu mesajda tek bir soru var; Mesaj 2'de üç tasarım konusu daha gelecek.

### Bağlam

Proje bir kuram (ekteki özet) ve onu sınayan bir yapay yaşam simülasyonu. Karanlık bir mağarada tek kimyasal kaynak var. Canlılar 4 birimlik sızdıran yinelemeli bir ağla (iç durum h) yönetiliyor ve evrimleşiyor.

**Sınanan öngörü (Ö17, üçüncü yazım; deneyden önce kayıtlı):** Algı hassasiyeti ekseni λ boyunca, evrimleşen bellek kullanımı (M_zaman: iç durum sıfırlanınca standart sınama değerinin göreli kaybı), evrimden önce aynı koşulda ölçülen belleğin uyum değeri ΔF ile sıralı olarak artar. ΔF: bellekli strateji ailesinin eniyileyiciyle (ES) bulunan en iyisinin belleksiz ailenin en iyisine göre göreli üstünlüğü. Koşullar ΔF'den kuralla seçilir: E3 = ΔF'nin ihmal edilebilir olduğu en yüksek λ; L1, L2 ara; L3 = λ 4. Ayrıca eğimsiz bir denetim koşulu N. Yorum ağacının (d) dalı çürütücüdür: N ya da E3'te evrimleşen M_zaman eşdeğerlik sınırını aşarsa öngörü çürür. λ ızgarası {1/1024, 1/256, 1/64, 1/16, 1/4, 1, 4}.

**λ nasıl tanımlı (kayıtlı tanım):** "Canlının ölçüm aygıtının hassasiyeti." Bütün duyulara aynı çarpanla uygulanır:
- Dış kimyasal: ortalaması C olan Poisson sayımı, κ_c = λ/sd², sd = 0,1. λ = 1'de kaynakta (C = 1) 100 sayım/adım, göreli sd 0,1.
- Enerji değişimi algısı: kazanç ve bedel ayrı ayrı Poisson sayımı, κ_E = λ/(sd²·take_ref). **Kalibrasyon şablonu:** "λ = 1'de, kaynakta, göreli gürültü dış duyununkine eşit."
- Sıcaklık, enerji düzeyi, öbür dış duyular: Gauss, sd/√λ ile ölçekli.
- **Gerçek besin alımı:** Poisson sayımı, **sabit** κ_u ≈ 259; aynı şablonla λ = 1'de kalibre edildi ama λ'ya bağlanmadı. Kayıtlı gerekçe: "eksen besine, alımın ortalamasına ve varyansına dokunmaz."
- **İç durum h:** şu an gürültüsüz (float32). h ← (1−τ)·h + τ·tanh(W_in·x + W_h·h + b).

**Sorun:** Bir varsayım denetimi iç durumun gürültüsüz olduğunu kritik bir açık saydı: düşük λ'da bilgi algıda kaybolur, ama h'ye girdi mi hiç bozulmadan taşınır. Biyolojik karşılığı molekül sayılarıyla tutulan, dolayısıyla sayım gürültülü bir durum. Projenin değişiklik ölçütüne göre (Gemini 6'da birlikte yazdığımız ölçüt; özeti aşağıda) iç duruma gürültü eklemek Sınıf 3 (idealleştirme düzeltmesi) sayılabilir; **koşulu**, gürültü düzeyinin belgede tanımlı bir kalibrasyon kuralından, λ dışında serbest sayı olmadan türetilmesi. Türetilemezse Sınıf 4 (yeni yapı) olur ve tutumluluk kuralına takılır.

**Ölçüt özeti (kilitli):** Koşullar 1 → 2 → 4 → 3 sırasıyla uygulanır. 1: önceden yazılı belirtimden sapma, korunum ihlali ya da yaklaşımdan doğan sızıntı. 2: yalnızca ölçüm aracını değiştirir. 4: yeni bileşen (a), ikinci seçilim görevi (b) ya da kuramdan, fizikten veya veriden bağımsız bir kalibrasyon kuralından türetilemeyen serbest parametre (c). 3: var olan bir kanalın idealleştirmesini belgede tanımlı bir kuralla giderir. Belirsiz durum önce kör hakeme gider; hakem de karar veremezse iki biçim veriden önce kaydedilir (biri birincil, öbürü sağlamlık).

**Zamanlama:** Kural ara sonuçlar görüldükten sonra yazılıyor (iki düşük λ'nın ΔF'si; değerleri sana verilmiyor). Bu yüzden "pilot sonrası" damgalı; gürültülü ve gürültüsüz biçim ΔF düzeyinde bütün ızgarada birlikte raporlanacak. Uzun koşunun kalan çıktıları açılmadı.

### Önerilen dinamik (iki biçimde ortak)

Her iç birim iki molekül havuzuyla taşınır: a, b ≥ 0; h = (a − b)/κ_h ("tam ölçek |h| = 1 ↔ κ_h molekül"). Her adım:

  a' = a − Bin(a, τ) + Poisson(κ_h·τ·max(tanh(pre), 0))
  b' = b − Bin(b, τ) + Poisson(κ_h·τ·max(−tanh(pre), 0))

Beklenen değer eski deterministik güncellemeye eşit. Durağan dağılım Poisson: var(h) = (E[a] + E[b])/κ_h², τ'dan bağımsız (yavaş birim gürültüyü azaltmaz, yavaşlatır; düşük devirli kararlı stok). İki havuz, işaretli durumu dinlenmede (h = 0) gürültüsüz tutar. Bölünmede her havuz Bin(n, ½) ile paylaştırılır (hacim yarılanır, derişim ortalamada korunur). Ağırlıkların sayım ölçeği olmadığı için onlara gürültü eklenmez.

### İki aday kalibrasyon kuralı

İkisi de şablonu ("λ = 1'de, kaynakta, göreli gürültü dış duyununkine eşit") sağlar ve λ dışında sayı getirmez. Fark yalnızca λ ile ölçeklenip ölçeklenmemesinde.

**(a) κ_h = λ/sd²** (iç durum, algı gibi λ ile ölçeklenir).
- Lehine: Varsayım denetimindeki sorun "λ bütün duyulara uygulanıyor, iç duruma değil" asimetrisi olarak tanımlandı; (a) asimetriyi doğrudan kaldırır. λ'yı "hücrenin genel molekül ekonomisi" olarak okuyan bir yorumla tutarlı: az molekülle algılayan hücre durumunu da az molekülle tutar.
- Aleyhine: Kayıtlı λ tanımı "ölçüm aygıtının hassasiyeti"; iç durum bir ölçüm değil. Alım (κ_u) λ'dan bağımsız tutuldu; (a) iç durumu λ'ya bağlayıp alımı bağlamazsa ekseni kısmen "genel molekül bütçesi"ne çevirir ama yalnızca bir kanalda.

**(b) κ_h = 1/sd² = 100, sabit** (iç durum, alım gibi hücre düzeneğinin parçası; λ'dan bağımsız).
- Lehine: Kayıtlı λ tanımı ve alımın sabitliğiyle tutarlı. Eksenin anlamı değişmez.
- Aleyhine: Düşük λ'da iç durum algıya göre çok daha hassas kalır; varsayım denetimindeki "algıda kaybolan bilgi içeride bozulmadan taşınır" kaygısını yalnızca kısmen giderir (gürültü var ama küçük).

### Formülden çıkan sonuçlar (veri değil)

Tam sürüşte (|tanh| = 1) bir adımda en az bir molekül üretilme olasılığı 1 − exp(−κ_h·τ); bir molekülün h cinsinden büyüklüğü 1/κ_h; durağan boş kalma olasılığı exp(−κ_h):

| λ | (a) κ_h | (a) bir molekül | (a) τ = 0,5 | (a) τ = 0,05 | (a) P(boş), \|tanh\| = 1 | (b) κ_h = 100: τ = 0,05 |
|---|---|---|---|---|---|---|
| 1/1024 | 0,098 | 10,2 | 0,048 | 0,005 | 0,91 | 0,993 |
| 1/256 | 0,39 | 2,6 | 0,18 | 0,019 | 0,68 | 0,993 |
| 1/64 | 1,56 | 0,64 | 0,54 | 0,075 | 0,21 | 0,993 |
| 1/16 | 6,25 | 0,16 | 0,96 | 0,27 | 0,002 | 0,993 |
| 1/4 | 25 | 0,04 | 1,00 | 0,71 | 0 | 0,993 |
| 1 | 100 | 0,01 | 1,00 | 0,99 | 0 | 0,993 |
| 4 | 400 | 0,0025 | 1,00 | 1,00 | 0 | 0,993 |

Okuma: (a)'da yavaş (bellek) birimi düşük λ'da tek bir algı olayını çoğunlukla kaydedemez; h ayrık ve sıçramalı olur. Düşük λ'da algı da seyrek olduğu için bilgi hem dışarıda hem içeride kaybolur. (b)'de iç durumun kapasitesi λ'dan bağımsızdır; λ yalnızca algıyı etkiler.

### Sorular

Her soruya gerekçeyle yanıt ver. Literatüre dayandığın yerde kaynak göster; künyesinden emin olmadığını "doğrulanacak" diye işaretle.

1. **Hangi biçim birincil olmalı, (a) mı (b) mi?** Öbürü sağlamlık analizi olarak raporlanacak. Gerekçeni hem λ'nın kayıtlı tanımına hem biyolojiye dayandır (ör. bakteri kemotaksisinde iç durumu taşıyan proteinlerin kopya sayıları ile reseptör başına yakalanan molekül sayıları arasındaki ilişki; hücre boyutu ölçeklemesi).
2. **Sınıflama:** (a) ve (b) ayrı ayrı, kilitli ölçüte göre hangi sınıfa girer? Özellikle: (a) eksenin anlamını değiştiriyorsa bu Sınıf 3 mü, yoksa ölçütün sığmadığı ayrı bir durum mu? (b)'deki "λ = 1 değerinde sabitleme" serbest bir seçim mi?
3. **Ö17'nin sınanabilirliği:** (a) altında, ızgaranın alt ucunda belleğin kapasitesi bilginin değerinden bağımsız olarak düşerse, E3 kuralı ve (d) dalı (E3'te evrimleşen M_zaman ≈ 0) hâlâ öngörüyü çürütebilecek güçte mi? (b) altında aynı soru. Hangisi Ö17'yi daha sert bir sınamaya sokar?
4. **Üçüncü biçim:** Şablondan, λ dışında sayı getirmeyen başka bir türetim görüyor musun (ör. stokun bir adımlık sayım yerine bir zaman sabiti boyunca biriken sayımla eşlenmesi: κ_h = κ_c/τ)? Bunu ölçüt 4(c) açısından değerlendir.
5. **Dinamiğin biçimi:** İki havuzlu üretim–yıkım süreci, işaretli bir iç durum için uygun en basit fiziksel karşılık mı? Bölünmede binom paylaştırma ve "anlık yeniden büyüme" yaklaşımı (yavruya 2B molekül, derişim korunur; model hücre büyümesini taşımıyor) kabul edilebilir mi?
6. **Hakem kararı veremezse:** Yedek usul iki biçimi veriden önce kaydetmek. Bu durumda hangisinin birincil etiketi alması gerektiğini, sonuçtan bağımsız hangi ilkeyle belirlerdin?

### Yanıt biçimi

1. En fazla 5 maddelik özet (ilk madde: önerdiğin birincil biçim).
2. Sorulara sırayla yanıt.

Türkçe yanıt ver.

---

## Mesaj 2 (Mesaj 1 yanıtlandıktan sonra)

Teşekkürler. Şimdi üç tasarım konusu. Hepsi uzun koşunun çıktıları açılmadan kilitlenecek. Her birinde önce taslağı, sonra iç red team bulgularımızı veriyoruz; taslağı ve bulguları birlikte değerlendir. Bulgulara katılmak zorunda değilsin.

### A. ΔF ölçümünde ağırlık sınırı c (ölçüt: Sınıf 2 + parametre şerhi)

ΔF'nin tanımı "evrimin bu ortamda erişebileceği bellekli stratejinin değeri" olarak seçildi (Gemini 6'daki (ii)). Bu yüzden ES'in arama uzayı |θ_k| ≤ c kutusuyla sınırlanacak; iki aileye ve bütün aranan genlere (ağırlıklar, eğilimler, zaman sabiti logitleri). Evrim motoruna sınır yok. Şerh: c yalnızca evrim motorunun parametrelerinden ve koşu uzunluğundan türeyebilir.

**Taslak:** c = 3·init_sd + 3·mut_sd·√K, K = adım_evrim / kuşak_min. init_sd = 0,5; mut_sd = 0,05; adım_evrim = 10⁶ (kayıtlı alt sınır); kuşak_min = 447 adım (ekolojik ortamda ölçülen en kısa demografik kuşak süresi; bir pilot ölçümü, ΔF ya da rekabet sonucu değil). K ≈ 2237 → **c ≈ 8,59**. Gerekçe: başlangıç dağılımının 3 sd'si + K kuşaklık nötr mutasyon yürüyüşünün 3 sd'si. Elle yazılmış başlangıç filtreleri (çıkış ağırlığı 8000'e kadar) kırpılmaz; ızgara sınır içinde yeniden kurulur. ES'te adaylar ve her adımdan sonra θ kutuya izdüşürülür.

**İç red team bulguları:**
- Nötr yürüyüş ölçeği soy boyunca mutasyon birikimi için doğru, ama sürekli yönlü seçilimde geçersiz: N ≈ 500 klonal nüfusta en iyi mutantın kuşak başına ilerlemesi ~mut_sd·√(2 ln N) ≈ 0,18, K kuşakta ~390. c'nin anlamı "tek bir gende ~2000 kuşak tutarlı yönlü seçilim olmadan erişilebilir ölçek" diye açıkça yazılmalı.
- Kayıtlı kural koşu uzunluğunu en yavaş koşulun kuşağından hesaplıyor (~1,1 M olabilir → c 8,94). ΔF ön kayıttan önce ölçüleceği için c'yi ön kayıt uzunluğuna bağlamak döngü yaratır. Öneri: c, 10⁶ ile şimdi dondurulur (√K bağımlılığı zayıf).
- Duyarlılık: en iyi bellekli genomda |θ| ≥ 0,99c olan gen varsa o λ'da ΔF ayrıca 2c ile ölçülür; seçim değişirse "c'ye duyarlı" diye raporlanır.
- Ampirik denetim: daha önceki, kilitli bir deneyde (Kademe 1) seçilimsiz bir nötr gen 1 M adımda (~1870 kuşak) izlendi. Formül E|nötr| ≈ 1,7 öngörüyor; 2 kattan büyük sapma kuralı geçersiz kılar.
- z = 3 ve sd'lerin doğrusal toplanması (karesel toplamla 7,25) gelenek seçimleri; ikisi de sınırı genişletiyor.
- Girdi ağırlıkları motor içinde zaten ±5'te kırpıldığı için onlarda etkin sınır 5.
- Sınır içinde, düşük λ'da doğrusal bölge filtresi etkisizleşir (giriş kazancı 0,01 ile etkin kazanç ≤ 0,086); işe yarayan bellek tanh'ı doyuran "olay" belleği olur. El ızgarası iki filtre türü için de sınır içinde yeniden kurulmalı.
- Sınırda kırpmanın ES gradyanına etkisi: adaylar da izdüşürülürse ES, düzgünleştirilmiş kutulu amacı eniyiler; σ küçüldükçe yanlılık kaybolur. Yeniden parametreleme (θ = c·tanh φ) gereksiz.

**Sorular A:** (1) Kural ve gerekçesi şerhe uyuyor mu? (2) Nötr yürüyüşe dayanan bir sınır "erişilebilirlik" için savunulabilir bir vekil mi, yoksa daha iyi bir veriden bağımsız vekil var mı? (3) Dondurma, 2c tetiği ve nötr gen denetimi hakkında görüşün. (4) z = 3 ve doğrusal toplama.

### B. Etkenlerin ayrılması (ΔF'nin yeniden ölçümü)

ΔF yeni biçimiyle yeniden ölçülecek; üç değişiklik var: A (iç durum gürültüsü, Mesaj 1), B (ağırlık sınırı c), D (yavru durumu aktarımı; standart sınamada yalnızca bölünme benzetimi üzerinden etkili). Uzun koşu bunların eski biçimiyle yapıldı (A0B0). Birlikte değişirlerse fark hangisine ait ayrılamaz.

**Taslak zincir (ΔF düzeyi, birer birer, sıra veriden önce sabit):** A0B0 (mevcut uzun koşu; sağlamlık) → A0B1 (yalnızca sınır) → A1B1 (birincil). B'nin etkisi = A0B1 − A0B0; A'nın etkisi = A1B1 − A0B1. Önce B, çünkü ölçüm aracı (Sınıf 2); A canlının dinamiği. Tam 2×2 düzen (A1B0) ikinci bir ızgara ister; etkileşim sınırlılık olarak yazılır. Koşul seçimi (E3, L1, L2) üç halkada aynı kuralla yapılır ve raporlanır; seçim halkalar arasında değişirse değişikliğin hangi halkada olduğu yazılır. Rekabet düzeyinde (D'nin etkisinin görüldüğü yer) genomlar sabit tutulur, yalnızca yavru durumu (yok ya da aktarım) değişir.

**İç red team bulguları ve önerilen eklemeler:**
- Birebirlik: yeni motor, yeni seçenekler kapalıyken eski motorla aynı rastgele sayı akışıyla birebir aynı sonucu vermeli; yeni ES kodu c = ∞ ve eski ızgarayla eskisini birebir üretmeli. Yoksa halka farkına kod farkı karışır.
- Gürültü tabanı: ES rastlantısı halka farkı gibi görünebilir. Üç halkada aynı ES, seçim ve bağımsız tohumlar; ayrıca A1B1 iki λ'da farklı ES tohumlarıyla bir kez daha. Halka farkı bu tabanın içindeyse "ayırt edilemedi".
- Evrim düzeyinde ikinci biçim: B evrim motoruna dokunmaz; B'nin evrimdeki karşılığı başka bir motor değil, başka koşul λ'ları. Öneri: A0B0 ile A0B1 arasında seçim farklıysa, A0B0'ın seçip A1B1'in seçmediği λ'larda birincil motorla ek evrim; A0B1 ile A1B1 arasında farklıysa, A0B1'in seçtiği λ'larda iç gürültüsüz motorla evrim. İkinci biçim beş koşulun tamamında koşulmadıkça betimseldir; Ö17'nin sınaması birincil biçimdedir.
- Evrim öncesi rekabet ön koşulunun kararını birincil biçim verir; öbür biçim raporlanır.
- Mesaj 1'de iki biçim kaydedilirse zincire bir halka daha eklenir (A1'in öbür biçimi, B1 ile).

**Sorular B:** (1) Zincirin sırası ve tasarımı etkenleri ayırmak için yeterli mi? (2) Gürültü tabanı önerisi (iki λ, bir ek ES koşusu) yeterli mi; daha iyi bir ölçüt var mı? (3) Evrim düzeyindeki ikinci biçim kuralı hakkında görüşün.

### C. Yavru durumu (yeni motor sürümü)

Modelin D kuralı: "Öğrenen ve üreyen birim aynıysa öğrenilen durum da aktarılır." Literatüre göre hücre içi durum bölünmede sıfırlanmaz, paylaştırılır (Huh ve Paulsson 2011; Lambert ve Kussell 2014; Kaufmann ve ark. 2007). Mevcut motorda yavru: iç durum 0, öğrenilmiş girdi ağırlıkları genomdan yeniden, öğrenme modülü durumları 0; ebeveyn her şeyini korur. Gemini 6 bunu Sınıf 1 (Wl, wp) ve Sınıf 3 (h) diye sınıflamıştı. Ölçütün Ek 2 (d) maddesi gereği üreme kodunun tamamı aynı belirtime göre denetlendi.

**Önerilen kural tablosu (yeni motor):**

| Durum | Şu an yavru / ebeveyn | Öneri |
|---|---|---|
| Enerji | (E − gövde)/2 iki tarafa | Değişmez (miktar paylaştırılır) |
| Genom | Yavru mutasyonlu, ebeveyn aynı | Değişmez (D kapsamı dışı) |
| Öğrenilmiş girdi ağırlıkları Wl | Yavru genomdan | Wl_ebeveyn + (W_in(yavru genomu) − W_in(ebeveyn genomu)), ±5 |
| İç durum h | Yavru 0 | Mesaj 1'deki havuzlar binom paylaştırılır (iç gürültü yoksa kopya) |
| Öğrenme modülü (tahmin ağırlıkları, hata ortalamaları) | Yavru 0 | Kopya (bu deneyde davranışa girmiyor) |
| Tek adımlık geçmiş (önceki tahmin, önceki girdi vektörü, önceki enerji değişimi ve kazancı) | Yavru 0 | Kopya (yavru o adımda ebeveynin parçasıydı; ebeveyn de korur). Etkisi en çok bir adım |
| Uyku | Yavru uyanık | Değişmez (bölünme pratikte yalnızca uyanıkken olur; sınama ile gösterilecek) |
| Kaldırma (gaz kesecikleri) | Kopya | Değişmez |
| Yüzme yönü | Yavru rastgele | Değişmez (fiziksel yön, öğrenilen durum değil) |
| Yaş | Yavru 0, ebeveyn sürer | Değişmez (kuşak ölçüsü ebeveynin doğumdan beri yaşı = demografik kuşak; ölüm yaşı en büyük yaşın çok altında) |

Ek: genomların bireyler arasında karıştırıldığı bir denetim koşulunda (bu deneyde kullanılmıyor) yavru durumu aktarımı yasaklanır, çünkü genom ve durum farklı bireylerden gelir. Yeni durum değişkenlerinin (havuzlar) üreme kodunda yazılmaması, ölü bir bireyin bayat değerinin yavruya geçmesine yol açar; bütünlük sınaması eklenecek. Bölünme benzetiminde (standart sınama) ebeveyne aynı paylaştırma gürültüsü uygulanır.

**Sorular C:** (1) Tablo D kuralına ve literatüre uygun mu; eksik ya da yanlış satır var mı? (2) Tek adımlık geçmişin kopyalanması mı, sıfırlanması mı (her iki tarafta) daha savunulabilir? (3) Ebeveyn–yavru asimetrisinin kalan kısmı (yaş, genom mutasyonu yalnızca yavruda, yüzme yönü) ölçülen niceliklere (bellek kullanımı, rekabet) yanlılık getirir mi? (4) Her satırın kilitli ölçütteki sınıfı.

### Yanıt biçimi

A, B, C için sırayla: kısa hüküm (kabul / değişiklikle kabul / ret), gerekçe, önerdiğin değişiklikler, kayda geçmesi gerekenler.

Türkçe yanıt ver.

---

## Mesaj 3 (Mesaj 2 yanıtlandıktan sonra; ek: o6_onkosul.py, test_o6_onkosul.py, o6_degerC.py)

*Kullanıcıya not (Gemini'ye gönderilmez):* 3 Aralık 2026'da eklendi (D-002, N-008, N-009). Usule göre bir ölçütün kodu red team ve Gemini incelemesinden geçmeli. o6_onkosul.py ikisinden de geçmedi. Ekler sonuç içermez: o6_onkosul.py sürüm 1 `e1a44d6fb09a7e41`, test_o6_onkosul.py `29f3fe8df1e42a2d`, o6_degerC.py sürüm 6 `3e72c2be3898b961`. **Hiçbir rekabet_<λ>.json dosyasını ekleme**, L3 dahil. Mesaj 2'nin yanıtı gelmeden gönderme. Yanıt GEMINI_INCELEME_7_yanit.md'ye eklenir.

Son konu: bir karar ölçütünün kodu. Bu da veriye kör: kod, değerlendireceği rekabet çıktıları açılmadan yazılıp kilitlendi; o çıktılar hâlâ kapalı. Ekte üç dosya var: kod (o6_onkosul.py), sentetik sınamaları (test_o6_onkosul.py) ve kodun okuduğu dosyayı yazan aşama C kodu (o6_degerC.py; ilgili yerler `_r` ve `asama_rekabet`).

### Bağlam

Koşul seçiminden önce bir ön koşul var (rekabet ön koşulu): en yüksek λ'da (L3 = 4), evrimden önce ES ile bulunan en iyi özgün bellekli strateji (yalnızca bellekli ailenin kendi adayları arasından) ile en iyi belleksiz strateji, üremeli ve mutasyonsuz olarak aynı gölette 20 000 adım yarıştırılıyor. Üç bağımsız gölet (tohum) var, her grup 100 klonla başlıyor, gözlem takvimi sabit. Ölçü Lenski hızı: r = [ln(n_A/n0) − ln(n_B/n0)] / (t/1000). Sıfır sayıya 0,5 düzeltmesi uygulanıyor. Denetim için her gölette aynı genomun iki kopyası kendisiyle yarışıyor; bu yarış sürüklenmeden gelen r'yi ölçüyor. Ön koşul, belleğin en elverişli koşulda rekabette gerçekten üstün olup olmadığını sınıyor; sonucu koşul seçiminin ve yorum ağacının girdisi.

**Eski kural (R16-3).** Bellekli–belleksiz değeri v_i, iki grubun da ≥ 10 canlı olduğu son gözlemdeki r'dir (r_tukenme_oncesi). Böyle bir gözlem yoksa dönem sonundaki r kullanılır (r_1000adim). Eşik, kendisiyle yarışın üç gölette dönem sonundaki |r| değerlerinin en büyüğü. Kural her gölette v_i > eşik olunca geçer.

**Bulunan kusur (AS-28).** v_i kısa bir pencerede ölçülüyor (tükenmeden önce), eşik ise uzun pencerede (20 000 adım). Sürüklenmeden gelen r yaklaşık 1/√t ile küçülüyor. Bu yüzden eşik kısa penceredeki sürüklenmeyi birkaç kat hafife alabiliyor.

**Yeni kural (kilitli; ölçüm aracı düzeltmesi, Sınıf 2).** t*_i, v_i'nin ölçüldüğü an. Kendisiyle yarışın r'si aynı formülle t*_i anındaki gözlemden hesaplanıyor. Gözlem takvimi iki yarışta aynı. Belgede iki uç durum tanımsızdı; ikisi de veriden önce kararla kapandı:
- t* biçimi. 'metin': tükenme yoksa t* = dönem sonu. 'ilke': t* her zaman v_i'nin ölçüldüğü an. İkisi yalnızca şu durumda ayrışıyor: tükenme yok ama dönem sonunda bir grup 1–9 canlıda.
- Eşik biçimi. 'metin': e = max_i |r_kendi_i(t*_i)|, yani her tohumun kendi t*'ı. 'golet': e_i = max_j |r_kendi_j(t*_i)|, yani gölet başına, üç denetim göletinin t*_i'deki en büyüğü.
- Birincil: 'ilke'/'golet'. Öbür üç karışım ve eski kural da her zaman raporlanıyor.

Kod yalnızca rekabet_<λ>.json dosyasını okuyor. Kayıtlı r değerlerini ve tükenme bayrağını seriden yeniden hesaplayıp karşılaştırıyor. Uyuşmazlık olursa, tohumlar ya da gözlem takvimleri farklıysa duruyor.

### Sorular

1. **Uygulama:** Kod yukarıdaki kuralları (eski, yeni, dört biçim, birincil) doğru uyguluyor mu? `_r` ve "son iki grup" seçimi o6_degerC.py'deki `asama_rekabet` ile birebir mi? JSON alanlarının (seri, r_1000adim, r_tukenme_oncesi, tukenme, tohum) yazıldığı yerle okunduğu yer uyuşuyor mu? Satır göstererek yanıt ver.
2. **Uç durumlar:** Hangi girdide kod yanlış karar verir ya da durmadan geçer? Özellikle şunlara bak:
   - t* çok erkense (ilk gözlemler) 1/t büyütmesi;
   - kendisiyle yarışta t* anında bir grubun 0 ya da < 10 canlı olması (0,5 düzeltmesi);
   - v_i'nin NaN olabildiği bir yol;
   - eşiğin 0 olması;
   - eşitlik (kesin >);
   - dönem uzunluğunun ya da n0'ın JSON'dan değil varsayılandan gelmesi (`--n0 100`; o6_degerC'deki N_KLON ile uyumu; `--kucuk` denemesinde N_KLON 30 oluyor ve JSON n0'ı yazmıyor).
3. **Kuralın kendisi:** Üç gölette "en büyük |r|" eşiği, sürüklenmenin sıfır dağılımı için savunulabilir bir vekil mi? Üç gözlemin en büyüğünün yanlış pozitif oranı yaklaşık ne olur, ve "her gölette geçmeli" koşuluyla birleşince güç ne olur? 'golet' biçimi (aynı t*'da üç denetimin en büyüğü) 'metin' biçimine göre daha mı sağlam? Veriye bakmadan önerilebilecek daha iyi bir eşik varsa (ör. denetim r'lerinin t'ye göre √t ölçeklemesi) yalnızca öneri olarak yaz. Kural kilitli; değişiklik ancak yeni bir kayıtla olur.
4. **Sınamalar:** 11 sentetik sınama hangi hataları yakalamaz? Eklenmesi gereken sınamaları sırala; en çok kararı değiştirebilecek olan önce gelsin.
5. **Bağlar:** Bu kodun sonucu koşul seçimine ve yorum ağacına giriyor. Kodda ya da kuralda Mesaj 2'deki değişikliklerle (B: ağırlık sınırı c; C: yavru durumu aktarımı) çakışan ya da onlardan sonra yeniden kilitlenmesi gereken bir yer görüyor musun? Örneğin yavru durumu aktarılınca kendisiyle yarışın sürüklenmesi değişir mi?

### Yanıt biçimi

Kısa hüküm (kabul / değişiklikle kabul / ret). Sonra sorulara sırayla yanıt ver; kod hatası varsa satırını ve en küçük düzeltmeyi yaz. Kayda geçmesi gerekenlerle bitir.

Türkçe yanıt ver.
