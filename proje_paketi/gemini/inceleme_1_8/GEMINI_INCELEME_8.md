# Sekizinci bağımsız inceleme: motor sürüm 11, tanı tasarımları, iki basamaklı tetik taslağı, kart türü ve yeniden ölçüm kuralı (11 Aralık 2026)

## Kullanıcıya not (Gemini'ye gönderilmez)

- **Kapsam (§24.64 A1, D-012 Ek m. 1):** Gemini 8 = motor sürüm 11 ve tanılar. Ölçüt, sürüm 7, koşul seçimi işlevi, zincir ve AS-20 metni Gemini 9'a (ölçüt tartışmasından sonra) kalır.
- İki mesaj, **aynı sohbette, sırayla**. Mesaj 2'yi Gemini Mesaj 1'i yanıtladıktan sonra gönder.
- **Ekle (Mesaj 1):** `o6_jax_e.py` (sürüm 11, `b9907bbd15b17ebc`), `test_o6_e11.py` (`b985401c9323cab8`), `zeka_modeli_deney_ozeti.md`. Hepsi YZ_Deney\özet\Gemini kontrolleri\gemini_paketi_8\'de. Kod sonuç içermez.
- **Ekle (Mesaj 2):** `olcum_A0B0_T4.py` (`9e12e612c6dadccd`; sonuç içermez).
- **Eklenmeyecekler:** günlükler (o6_deney_tasarimi*.md, gunluk/), dayanak_agi.md ve notlar, 02_GUNCEL_DURUM.md, YZ_Deney\dayanak_agi yansısı, sonuclar_C ve özet\acilis_*, özet\inceleme_A0B0. Bunlarda A0B0'ın ΔF ve rekabet sonuçları, T2'nin sonuçları ve genom incelemesi var.
- Gemini veri isterse verme: "Bu inceleme bilerek veriye kör tutuluyor."
- **Ek mesaj (11 Aralık 08:12, §24.65 A):** dosyanın sonunda. Mesaj 1'i henüz göndermediysen Mesaj 1'in sonuna ekle; gönderdiysen Mesaj 2'den önce ayrı mesaj olarak gönder.
- Yanıtları `GEMINI_INCELEME_8_yanit.md` adıyla sakla ya da sohbete yapıştır. Değerlendirme bir çalışma oturumunda yapılır.
- **Zamanlama:** tanılar (T1, T3, T2 × 'kopya') yanıtı beklemeden başlayabilir. Yanıt tanıların kod yolunda değişiklik isterse etkilenen tanı yeniden koşulur ve damgalanır (§24.64 E1 m. 3). Zincir ve A1 halkaları (`ic_gurultu` açık) Gemini 8 değerlendirilmeden koşulmaz.

---

## Mesaj 1 (ekle: o6_jax_e.py, test_o6_e11.py, zeka_modeli_deney_ozeti.md)

Sen bağımsız bir hakemsin. Bu inceleme bilerek veriye kör tutuluyor: deneyin hiçbir sonucunu görmeyeceksin. Bu mesajda bir motor sürümünün kodunu ve iki kural değişikliğini inceliyorsun. Mesaj 2'de tanı tasarımları gelecek.

### Bağlam

Proje bir kuram (ekteki özet) ve onu sınayan bir yapay yaşam simülasyonu. Karanlık bir mağarada tek kimyasal kaynak var. Canlılar 4 birimlik sızdıran yinelemeli bir ağla (iç durum h) yönetiliyor. Deney 1b, belleğin değerini algı hassasiyeti ekseni λ boyunca ölçüyor.
- **ΔF:** bellekli strateji ailesinin eniyileyiciyle (ES) bulunan en iyisinin belleksiz ailenin en iyisine göre standart sınamadaki göreli üstünlüğü.
- **Standart sınama:** 100 klon, üreme yok; bölünme benzetimi açık (enerjisi eşiği aşan birey yarı enerjiye iner, yavru oluşmaz). 3000 adım, 12 bağımsız tohum (780–791). Ölçü net üretim G.
- Sürüm 10 motoru kilitli ve bir koşuda kullanıldı (aşağıda A0B0).
- Sürüm 11 dört bayrak ekliyor. Bayraklar kapalıyken sürüm 10 ile bayt düzeyinde aynı (sınama 1, 12).

**Bayraklar.**

| Bayrak | Değerler | Kullanım |
|---|---|---|
| `ic_gurultu` | None, 'sabit' (κ_h = 1/sd² = 100), 'lam' (κ_h = λ/sd²) | A1: iç durum iki molekül havuzuyla taşınır (birincil 'sabit') |
| `yavru_durum` | None, 'kopya', 'paylas' | yavrunun iç durumu; birincil 'paylas' (iç gürültü ister) |
| `say_duzelt` | False, True | Poisson sayımının float32 aykırı değerinin düzeltmesi |
| `benzetim_sifirla` | None, 'hep', 'yari' | tanı T1 (Mesaj 2) |

**Halkalar (zincir; bilgi için).**
- A0B0: sürüm 10, sınırsız ES. Koşuldu ve açıldı; sonuçları sana verilmiyor.
- A0B0': `say_duzelt` açık.
- A0B1: sınırlı ES (aşama C sürüm 7; bu incelemenin konusu değil).
- A1B1: `ic_gurultu` 'sabit' ve 'paylas'; birincil.
- A1aB1: 'lam'; sağlamlık.
- Zincir halkaları henüz koşulmadı.

**Tanılar (Mesaj 2).** T1, T3 ve T2 × 'kopya', A0B0 genomlarıyla. Kullandıkları yollar:
- T1: `benzetim_sifirla`.
- T3 ve T2 × 'kopya': `yavru_durum='kopya'` (`yavru_kopya` işlevi ve üremedeki 'kopya' dalı).
- Üçünde de `ic_gurultu` None, `say_duzelt` kapalı. Tanılar birincil veri üretmez, ama sonuçları sonraki bir ölçüt tartışmasına girdi oluyor.

### İki havuzlu iç durum (A1; sürüm 11'in birincil yolu)

h = (a − b)/κ_h. Her adım:

  a' = a − Bin(a, τ) + Poisson(κ_h·τ·max(tanh(pre), 0)), b için −tanh ile.

- E[h'] eski deterministik güncellemeye eşit; durağan dağılım Poisson.
- 'paylas'ta bölünmede her havuz B ~ Bin(n, ½) ile paylaşılır: yavru 2B, ebeveyn 2(n − B).
- Örnekleyiciler `say` (Poisson) ve `binom`: ortalama ≤ 30'da tam (ters dağılım, 80 sabit adım), üstünde Gauss, [0, n]'de kırpılır.
- `say`'ın Gauss dalı sürüm 10'da algı ve alım için kilitli.

### Kural değişikliği 1 (R20-1, 11 Aralık; ic_gurultu açık hiçbir koşudan önce): havuzlarda rastgele yuvarlama

**Sorun.** Gauss dalında havuzlar tam sayı olmuyordu. 'paylas'ın 2(n − B)'si de çift olmuyordu. Beklenen değer ve varyans korunuyordu.

**Karar.** `havuz_adim`'in sonucu ve `paylas_bol`'un B'si rastgele yuvarlanır: x → ⌊x⌋ + Bernoulli(x − ⌊x⌋). Ayrıntılar:
- Tam dalda x zaten tam sayı; yuvarlama kimlik. Önceki hâlle bayt düzeyinde aynı (sınandı).
- Yeni rastgelelik `fold_in(key, 5)` ile türetiliyor; var olan akışlar değişmiyor.
- Ek varyans f(1 − f) ≤ ¼ molekül².
- Yuvarlama yalnızca Gauss dalından sonra iş görür. O zaman havuz yaklaşık 30/τ'nun üstündedir. Durağan varyansa katkı kabaca ≤ %0,83.

**İki bilinen bedel.**
1. Varyans eki.
2. Algı ve alım dalı (kilitli) Gauss dalında kesirli sayım üretmeye devam ediyor. Havuzlar tam sayı; iki kanalda "molekül sayısı" farklı ayrıklıkta.

Bu değişiklik §24.37 ölçütüyle (Gemini 6'da birlikte yazdığımız sınıflama) Sınıf 1 sayıldı: önceden yazılı belirtimden (havuzlar molekül sayısı), yaklaşımdan doğan sapmanın giderilmesi.

### Kural değişikliği 2 (R20-2, 10 Aralık; ilgili veri yokken): 'kopya' yavrusunun öğrenilebilir girdi ağırlıkları Wl

- Motor Wl'yi her adımda ±5'te kırpar. W_in genomun doğuştan girdi ağırlıkları; ES sınırsızken |W_in| > 5 olabilir.
- **Eski kural:** Wl_y = Wl_e + (W_in(G_y) − W_in(G_e)), ±5'te kırpılır. |W_in| > 5 olan bir gende Wl_e − W_in(G_e) öğrenilmiş bir fark değil, kırpma kaybıdır; eski kural onu yavruya taşıyordu.
  - Mutasyonlu soyda bu, 5'te yansıyan tek yönlü bir aşınmaya yol açar.
  - Nakilde (istilacı ile yerleşiğin genomları farklı) istilacıya yerleşiğin kırpma kaybı aktarılır.
- **Yeni kural:** Wl_y = clip(Wl_e + (clip(W_in(G_y)) − clip(W_in(G_e)))), clip = ±5. Okunuşu: yavrunun durumu = ebeveynin durumu + mutasyonun fenotipik etkisi.
  - eta = 0'da yavru clip(W_in(G_y)) alır; bu, sürüm 10'un yavrusunun bir adım sonraki Wl'si.
  - Doyum bölgesindeki mutasyonlar sessizdir.
- **Biyolojik dayanak (bizim okumamız):**
  - Bölünmede yavruya fiziksel olarak var olan durum geçer: E. coli'de lac proteinleri (Lambert ve Kussell 2014), mayada galaktoz belleği (Zacharioudakis ve ark. 2007).
  - Doyumdaki mutasyonların sessizliği için Kacser ve Burns 1981 benzetmesi.
- **Bilinen sınırlılık:** kalıtılan doğuştan taban yeni genomun hedefine anında geçer. Gerçek hücrede bu birkaç kuşakta, protein yıkımı ve seyrelmeyle olur (gevşeme). Anne etkisi gecikmesi (Kirkpatrick ve Lande 1989) modellenmiyor. Bu yüzden "evrimsel atalet görülmedi" türünden bir cümle bu modelden kurulamaz.
- **Kapsam bulgusu (bizim denetmenimiz, koddan):** 1b'nin üremeli bütün ölçüleri mutasyonsuz (mut_sd = 0) koşuluyor. Bu ölçüler rekabet, istila (T2, T2 × 'kopya') ve T3. Üremede G_y = G_e olduğu için iki formül özdeş. Fark yalnızca evrimde (mutasyon) ve genomlardan birinde |W_in| > 5 olan nakilde çıkar.

### Sorular

**S1. Kod incelemesi (önce tanıların yolları).** Ekteki o6_jax_e.py'de hata, yanlış belgelenmiş davranış ya da sınamaların kaçırdığı bir yol var mı? Öncelik sırası:
- (a) `benzetim_sifirla` ('hep', 'yari'; benzetim dalında kalan hücre sürüm 10'un yavru kuralıyla sıfırlanır);
- (b) `yavru_kopya` ve üremedeki 'kopya' dalı (tanılar bunu kullanıyor);
- (c) iki havuzlu iç durum, 'paylas' ve R20-1'in yuvarlaması (birincil halkalar);
- (d) `say_duzelt`.

Sınamalar (1)–(14) ekte (bulut CPU'sunda 71/71). Rastgelelik yalnızca `fold_in` ile türetildi; var olan akışların değişmediğini kontrol et. Ölü yuvalardaki bayat değerlerin yavruya geçmediğini de kontrol et (sınama 2).

**S2. R20-1.**
- Rastgele yuvarlama doğru çözüm mü? Sınıf 1 sayılması uygun mu?
- Algı dalıyla ayrıklık farkı (kilitli algı Gauss'ta kesirli, havuzlar tam sayı) bir tutarsızlık olarak sorun mu?
- Daha iyi bir seçenek var mı? Ör. bütün havuz sayımlarını Gauss dalı olmadan tam binom/Poisson örneklemek (hız bedeli) ya da sınırlılık olarak bırakmak.

**S3 (G-c). R20-2'nin biyolojik ve hesapsal uygunluğu.**
- "Ebeveyn durumu + mutasyonun fenotipik etkisi" doğru soyutlama mı?
- Kırpılmış değere göre ölçülen öğrenilmiş fark tutarlı mı?
- Gözden kaçan bir durum var mı (ör. eta > 0'da öğrenmenin Wl'yi sınıra itmesi)?

**S4 (G-a, doğrulama sorusu).** 1b'nin üremeli bütün ölçüleri mut_sd = 0 ile koşuluyor; bu yüzden G_y = G_e ve kalıtılan doğuştan taban kaymıyor. Gevşemenin yokluğu bu ölçülerde devreye girmez.
- Bu çıkarım doğru mu?
- 1b'de G_y ≠ G_e olan bir yol kaldı mı? Ör. T2 × 'kopya' naklinde istilacı ile yerleşiğin genomu farklı. Kullanılan genomlarda |W_in| < 5 olduğu bize bildirildi; değeri sana verilmiyor.

**S5. Katalogda olmayan bir bağ var mı?** Bir kod yolunun, bizim yazmadığımız bir biçimde başka bir ölçüyü ya da kararı etkilemesi.

**Önceden yazılı karar kuralları.**
- S1'de tanıların yolunda bir hata bulunursa etkilenen tanı yeniden koşulur ve damgalanır.
- S3'te "uygun değil" ya da S4'te "tehdit var" denirse modele hemen yapı eklenmez. Ekleme projenin tutumluluk kuralına ve sınıflama ölçütüne bağlıdır: ön kayıtlı bir öngörünün tutmaması ya da yeni, sınanabilir bir öngörü gerekir. Karar kullanıcınındır.
- Hiçbir öneri otomatik uygulanmaz; değerlendirme belgeye yazılır.

---

## Mesaj 2 (ekle: olcum_A0B0_T4.py)

Bu mesajda üç tanı tasarımı, bir tetik kuralı taslağı ve bir aygıt kuralı var. Hepsi veriye kör.

### Tanıların sorusu (deneyden önce kayıtlı)

Bir ara gözlemde ΔF yüksek olan λ'larda bellekli strateji standart sınamada üstün, ama karışık rekabette geriliyordu. İki açıklama kayıtlıydı:
- **A1:** yoğunluğa bağlı bir mekanizma. Bellek düşük yoğunlukta işe yarar, kalabalıkta yaramaz (r–K benzeri).
- **A2:** yavru belleği. Sürüm 10'da yavru boş bellekle doğar. Standart sınamada (üremesiz) bu bedel yoktur, rekabette vardır.

A1 ile A2 birbirini dışlamaz. Tanıların λ'ları 1/256 ve 4; öbür beşi betimsel. Kilitli öngörüler:
- A2 doğruysa T1'de ΔF düşer ve T3'te rekabet işareti bellek lehine döner.
- A1 doğruysa T2'de bellekli istilacının üstünlüğü kaybolur, T1 ise ΔF'yi az değiştirir.

Genomlar: A0B0'ın her λ'daki en iyi bellekli, özgün bellekli ve belleksiz genomları (sınırsız ES). Değerleri sana verilmiyor.

**T1 (A2; `benzetim_sifirla`).**
- Standart sınamada her bölünme benzetiminde kalan hücre, sürüm 10'un yavru kuralıyla sıfırlanır: Wl = W_in(G); h, tek adımlık geçmiş ve B modülü durumu 0; uyanık. E, konum ve kaldırma kuvveti değişmez.
- 'hep' her bölünmede uygulanır → ΔF_sıfır. 'yari' ½ olasılıkla uygulanır → ΔF_yarı. 'yari', büyüyen nüfusta rastgele izlenen bir soyun bölünmelerinin yarısında yavru tarafında olmasının benzetimi.
- Aynı koşuda bayrak None ile ΔF yeniden hesaplanır; eski değerle birebir olmalı (denetim).
- **Yorum sınırı:** ΔF_sıfır, yavru belleğinin ekolojideki etkisinin ölçüsü değil, A2 için en fazla bir üst sınırdır. Standart sınamada bölünme ~28 adımda bir; ekolojide sıklık farklı.

**T2 (A1; sürüm 10; koşuldu, sonuçları verilmiyor).**
- Yerleşik belleksiz nüfusun dengesinde yer değiştirmeli istila uygulanır: m = 10 birey istilacı genomla değiştirilir.
- Ortak rastgele sayılı bir kontrol kolu var (istilacı = yerleşik genom). Ölçü, havuzlanmış soy büyümesi r̂ (1000 adımda, R = 8 kopya, E = 48 denge); Δ = r̂_sınanan − r̂_kontrol, %90 bootstrap aralığı.
- İstilacı sürüm 10'un yenidoğan durumuyla başlar. Yavruları da boş bellekle doğar. Bu yüzden T2, A1'i A2'den ayıramaz.

**T2 × 'kopya' (sürüm 11, `yavru_durum='kopya'`).**
- **İstilacının başlangıç durumu:** yerine geçtiği yerleşiğin iç durumunun kopyası. Wl 'kopya' formülüyle (R20-2) hesaplanır. h, tek adımlık geçmiş ve B modülü yerleşikten gelir. Uyanık, yaş 0.
- Kontrol kolunda genom değişmediği için iç durum da değişmez.
- Belleksiz yerleşiğin h'si koddan tam 0. Bu yüzden bellekli istilacı da h = 0 ile başlar; gerçek bir mutantın belleksiz ebeveynden alacağı durum budur. T2'den farkı, istilacının **yavrularının** ebeveyn durumuyla doğmasıdır.
- Düzeneğin geri kalanı T2 ile aynı.
- **Kilitli okuma** (λ 1/256 ve 4; belleksiz yerleşik; W = 1000; Δ_kopya'nın GA90'ı):

| Δ_kopya'nın GA90'ı | Okuma |
|---|---|
| alt uç > 0 | A2 yeterli: aktarımla bellekli istilacı giriyor; yoğunluk mekanizması gerekmiyor |
| 0'ı içerir | A2'nin katkısı büyük, ayrım zayıf |
| üst uç < 0 | A2 tek başına yetmez; yoğunluğa bağlı bir mekanizma gerekir (A1 bunlardan biri; özgül mekanizması gösterilmiş olmaz) |

  - İkinci satırın "katkı büyük" okuması, T2'deki karşılık hücrenin durumuna bağlı bir koşul taşıyor. Bu koşul önceden yazıldı; değeri sana verilmiyor.
  - İki λ farklı satıra düşerse sonuç "karışık" yazılır. Çoklu düzeltme yok.

**T3 (A2; sürüm 11 'kopya').**
- Rekabet, A0B0 genomlarıyla: özgün bellekli ve belleksiz, ayrıca kendisiyle denetim. Tohumlar 777–779, 20 000 adım.
- Karşılaştırma: aynı genomlar ve tohumlarla sürüm 10 rekabeti. Fark yalnızca yavru durumunun aktarımı.
- 'paylas' A0B0 genomlarıyla anlamlı değil: iç gürültü genomun davranışını da değiştirir. Bu yüzden ayrı bir karşılaştırmada birincil genomlarla yapılacak.

### İki basamaklı 2c tetiği (taslak; kilidi sonraki ölçüt tartışmasından sonra)

- Sınırlı ES'te genler [−c, c] kutusunda; c = 8,59. Bir λ'da en iyi genomlardan birinde |θ| ≥ 0,99c olan bir gen varsa ölçü c'ye duyarlı olabilir.
- **Eski kural:** iki aile 2c ile yeniden aranır (pahalı).
- **Taslak.** S = sınırdaki genler.
  - S boşsa tetik yok.
  - S yalnızca uyku sapması b_out[1]'lerden oluşuyorsa **ucuz basamak** uygulanır: üç genomda b_out[1] := −2c yapılır ve G aynı 12 tohumda ortak rastgele sayılarla yeniden ölçülür.
  - Öbür durumlarda **tam basamak** (2c ile ES) uygulanır.
- **Ucuz basamakta muafiyet** (tam basamak atlanır). Üç koşul birlikte:
  1. ΔF_−2c − ΔF ve ΔF_özgün_−2c − ΔF_özgün farklarının eşleşmiş bootstrap (yüzdelik) GA90'ı 0'ı içerir.
  2. T varsa iki aralık da [−T, T] içindedir. T, birincil halkanın iki λ'daki üç ES tekrarının ΔF aralığından hesaplanır (en büyük eksi en küçük). Karar anında T yoksa koşul sonradan geriye dönük denetlenir.
  3. Koşul seçim kuralı yeniden hesaplanınca aynı sonucu verir.
- **Pozitif denetim R2:** uykuyu kullanan iki elle yazılmış genomda aynı değişiklik, eşleşmiş G farkının GA90'ı 0'ı dışlamalı. R2 tutmazsa ucuz basamak kapalı kalır.
- **Tam basamakta "değişti":** iki koşul birlikte: |fark| > T ve dF_GA90 aralıkları ayrık. Aynı kural halka farklarında da kullanılıyor ("ayırt edilme kuralı").

### Kart türü kuralı ve bir yeniden ölçüm (ölçümden önce yazıldı)

- **Kart türü kuralı:** ekran kartı koşuları Colab'da. Zincir halkaları, taban tohumları ve tanılar aynı kart türünde (Tesla T4) koşulur. Kart türü (`device_kind`) her sonuç dosyasının künyesinde.
- **İstisna:** A0B0 Colab L4'te koşuldu (künyede yalnızca "gpu"). Zincirin ilk farkı (A0B0 → A0B0') bu yüzden aygıt farkı içerebilir.
- **TF32 sorusu:** JAX'te `Precision.DEFAULT`'un float32 matris çarpımını A100/H100'de TF32 ile yaptığı yazılı. L4 (Ada) ve motordaki küçük einsum'lar için bu doğrulanmadı. T4'te (Turing) TF32 yok.

**Yeniden ölçüm (ekteki olcum_A0B0_T4.py).**
- A0B0'ın genomları sürüm 10 ile T4'te yeniden ölçülür: yalnızca standart sınama, aynı 12 tohum. Her λ'da D = ΔF_T4 − ΔF_L4.
- **Aralık: eşleşmiş jackknife-t.** Bir tohum dört diziden birlikte çıkarılır. GA90 = D ± t(0,95; 11)·SE_J; Bonferroni aralığı t(1 − 0,05/7; 11) ile.
- **Eşdeğerlik bandı:** ε = 0,05 ΔF birimi. A0B0'ın kendi raporlanmış ΔF aralıklarının genişliğine göre seçildi: aygıt etkisi o belirsizliğin yaklaşık iki katını geçmiyorsa önemsiz sayılır. Değerler sana verilmiyor.
- **Sınıflama** (her λ'da ΔF ve ΔF_özgün; λ'nın sınıfı ikisinin kötüsü):
  - yaşanabilirlik değişti → farklı;
  - GA90 ⊂ [−ε, ε] → eşdeğer;
  - Bonferroni aralığı 0'ı dışlıyor → farklı;
  - öbür → belirsiz.
- **Karar:** yedi λ eşdeğer → "fark yok"; bir λ farklı → "fark var"; öbür → "eşdeğerlik gösterilemedi".
- **Karşılık:** "fark yok" dışındaki iki sonuçta zincirin taban halkasının değeri olarak T4 ölçümü kullanılır, L4 değerleri yan yana raporlanır. T hesaplanınca aynı aralıklar [−T, T]'ye karşı da okunur.
- **Ölçmediği şey:** ES'in aygıt bileşeni (L4'te bulunan genomlar ile T4'te bulunacaklar). Bu, arama gürültüsünden ayrılamıyor.

**Bir yan bulgu (bizim; sahte veride).** 12 tohumla eşleşmiş yüzdelik bootstrap aralığının kapsamı düşük çıktı:
- normal dağılımlı sahte veride, D = 0 iken %90'lık aralığın kapsamı ~0,86;
- %98,6'lık (Bonferroni) aralığınki ~0,95;
- eşleşmiş jackknife-t'de ~0,90 ve ~0,98.

Projenin öbür aralıkları (dF_GA90, ayırt edilme kuralı, tetik taslağının eşleşmiş bootstrap'ı) aynı yöntemi kullanıyor (10 000 yeniden örnekleme, 'nearest' yüzdelik).

### Sorular

**S6. Tanı tasarımları.**
- T1, T3 ve T2 × 'kopya' A1 ile A2'yi ayırmak için yeterli mi?
- Kilitli okumalarda (özellikle T2 × 'kopya' tablosu ve T1'in yorum sınırı) bir mantık hatası, gizli varsayım ya da kaçan bir karıştırıcı var mı?
- T3'ün mutasyonsuz rekabeti A2'yi sınamak için uygun mu?

**S7. İki basamaklı tetik taslağı.**
- Ucuz basamağın muafiyet koşulları (özellikle 0'ı içeren bir aralığın düşük güçte muafiyeti kolaylaştırması) yeterince tutucu mu?
- R2 pozitif denetimi uygun mu?
- Taslakta düzeltilmesi gereken bir şey var mı?

**S8. Kart türü ve yeniden ölçüm kuralı.**
- ε = 0,05, jackknife-t ve sınıflama uygun mu?
- "Eşdeğerlik gösterilemedi" sonucunun karşılığı (taban halkanın T4 değeri) doğru mu?
- TF32 sorusunu nasıl doğrulamamızı önerirsin (Colab'da L4 bulunamıyor)?
- İleride T4 dışı kartta `jax_default_matmul_precision='highest'` ile koşmak yeterli bir önlem mi?

**S9. Bootstrap bulgusu.**
- 12 tohumda yüzdelik bootstrap'ın düşük kapsamı bilinen bir sonuç mu? Birkaç kaynak gösterebilirsen yaz; künyeleri kendimiz doğrulayacağız.
- Projenin halka karşılaştırmasındaki ayırt edilme kuralı (|fark| > T ve dF_GA90'ların ayrıklığı) için bunun anlamı ne?
- Aralık yöntemi değiştirilmeli mi? Değiştirilecekse hangi yöntem: jackknife-t, BCa, studentized bootstrap?
- Not: bu yalnızca henüz koşulmamış halkalar için ve veriden önce değiştirilebilir. A0B0'ın raporlanmış aralıkları değişmez, yalnızca yeniden hesaplanabilir.

**S10. Katalogda olmayan bir bağ var mı?**

---

## Ek mesaj (Mesaj 1'e ek; S2 ile birlikte oku)

S2'ye bir ayrıntı: `paylas_bol`'daki rastgele yuvarlama, `havuz_adim`'dekiyle aynı işlev ama etkisi dört kat. B yuvarlanıyor, yavru 2B alıyor; bu yüzden yavru havuzunun ek varyansı 4·f(1 − f) ≤ 1 molekül² (havuz_adim'de f(1 − f) ≤ ¼). Parite için B'nin kendisi tam sayı olmalı; 2B'yi yuvarlamak çiftliği sağlamaz, yani bu çarpan kaçınılmaz.

Büyüklük: yuvarlama yalnızca Gauss dalında (n > 60) iş görür; bölünmenin kendi gürültüsüne (var(2B) = n) göre ek pay en kötü durumda 1/n < %1,7, tipik ~%1,1. Ebeveyn ve yavrunun yuvarlama gürültüsü tam ters ilişkili; toplam molekül korunur. Sonuç, gerçek tam sayılı binomdan %1–2 aşırı yayılma.

Bunu sınırlılık olarak yazdık. S2'deki sorulara ek olarak: birincil yolda ('paylas') bu aşırı yayılma kabul edilebilir mi, yoksa `paylas_bol`'da Gauss dalı olmadan tam binom örneklemek (n ≤ ~400 için ters dağılım adım sayısını artırmak) daha mı doğru?

