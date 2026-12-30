# Altıncı bağımsız inceleme: "model yapısı" ile "simülasyon düzeltmesi" arasındaki ölçüt (29 Kasım 2026)

## Kullanıcıya not (Gemini'ye gönderilmez)

Bu inceleme **veriye kördür**. Amaç, ölçütün sonuçlar bilinmeden konmasıdır.

- Aşağıdaki üç mesajı **aynı sohbette, sırayla** gönder. Bir sonrakini, Gemini öncekini yanıtladıktan sonra gönder.
- Mesaj 1 ile birlikte yalnızca `zeka_modeli_deney_ozeti.md` dosyasını ekle (adında "ö" değil "o" var; proje bilgisinde `proje_paketi/gemini/` altında). Bu dosyadaki Ö17 metni eski yazımdır; güncel yazım Mesaj 1'in içinde verildi. İstersen `o6_jax_e.py` dosyasını da (sürüm 10, `feddeaec49eec69c`) ekleyebilirsin; bu dosya sonuç içermez.
- **Eklenmeyecekler:** `o6_deney_tasarimi.md`, `dayanak_agi.md`, `dayanak_agi_notlar.md`, `02_GUNCEL_DURUM.md` ve aşama C'nin çıktıları. Bu dosyalarda ΔF değerleri ve rekabet sonuçları var. `YZ_Deney\dayanak_agi` yansısı da bu inceleme için **kullanılmaz**.
- Gemini veri isterse verme. "Bu inceleme bilerek veriye kör tutuluyor" de.
- Yanıtları `GEMINI_INCELEME_6_yanit.md` adıyla sakla. Değerlendirme bir çalışma oturumunda yapılır ve sonuç §24.36'ya kaydedilir.

---

## Mesaj 1 (ekle: zeka_modeli_deney_ozeti.md)

Sen bağımsız bir hakemsin. Bu kez kod ya da sonuç değil, bir **yöntem ilkesi** inceleyeceksin. İnceleme bilerek veriye kör tutuluyor. Deneyin hiçbir sonucunu görmeyeceksin. Ölçütü, hangi sonuca yol açacağını bilmeden önermeni istiyoruz.

### Bağlam

Proje iki katmanlı:

1. **Model** (`zeka_modeli.md`; ekteki özet): Zekânın doğada ortaya çıkışını açıklayan, literatüre dayalı bir kuram. Kurallar A, B, C, D ve Ortam. Öngörüler Ö1…Ö19.
2. **Simülasyon:** Modelin öngörülerini sınayan bir yapay yaşam ortamı (JAX). Karanlık bir mağarada tek bir kimyasal kaynak var. Canlılar 4 birimlik sızdıran yinelemeli bir ağla yönetiliyor ve evrimleşiyor.

Sınanan öngörü (Ö17, üçüncü yazım; deneyden önce kayıtlı): Algı hassasiyeti ekseni λ boyunca, evrimleşen bellek kullanımı (M_zaman: iç durum sıfırlanınca standart sınama değerinin göreli kaybı), evrimden önce aynı koşulda ölçülen "belleğin uyum değeri" (ΔF) sırasıyla artar. ΔF'nin tanımı: bellekli strateji ailesinin eniyileyiciyle (evrim stratejisi, ES) bulunan en iyisinin, belleksiz ailenin en iyisine göre göreli üstünlüğü. En düşük λ koşulunda ve eğimsiz bir denetim koşulunda M_zaman sıfıra eşdeğerdir. (Ekteki özette Ö17'nin daha eski bir yazımı var; geçerli olan buradaki yazımdır.)

### Tutumluluk kuralı

Projenin kuralı (proje talimatları, sözcüğü sözcüğüne):

> Modele yeni bir yapı ancak ön kayıtlı bir öngörü tutmadığında, ekleme yeni ve sınanabilir bir öngörü getirdiğinde ve sınamadan önce kayda geçtiğinde eklenir.

**Kuralın kökeni:** Kural ilk olarak modelin kendisi için, "iç içe tekrar eden yapıların sayısı" bağlamında konmuştu (zeka_modeli.md §10, 19 Kasım 2026). Gerekçesi Lakatos'un ilerleyen ve gerileyen program ayrımıydı: yapı sayısı serbest kalırsa hipotez her şeyi açıklar ve yanlışlanamaz olur. Kural sonra genelleştirilerek proje talimatlarına girdi.

**Simülasyon değişiklikleri** ise red team incelemesinden geçerek, kayda geçerek ve veriden önce yapılıyor. Bunlar tutumluluk kuralının üç koşulunu beklemiyor.

**Sorun:** Bir değişikliğin "modele yeni yapı" mı yoksa "simülasyonun düzeltilmesi" mi olduğunu belirleyen yazılı bir ölçüt yok. Şimdiye kadar her durumda ayrı karar verildi.

### Simülasyonda gürültü nasıl uygulanıyor

Tek bir boyutsuz parametre λ, "canlının ölçüm aygıtının hassasiyeti" olarak tanımlanıyor ve bütün duyulara aynı çarpanla uygulanıyor:

- Dış kimyasal algısı: ortalaması C olan bir Poisson sayımı, κ_c = λ/sd² ile ölçekli (sd = 0,1).
- Enerji değişimi algısı (iç duyu): bir önceki adımın kazancı ve bedeli ayrı ayrı Poisson sayımıyla, κ_E = λ/(sd²·take_ref) ile. Kalibrasyon kuralı: λ = 1'de, kaynakta, enerji algısının göreli gürültüsü dış duyununkine eşit.
- Sıcaklık, enerji düzeyi (iç duyu), organik madde, atık ve ışık: Gauss gürültü, sd/√λ ile ölçekli (sıcaklıkta 2·sd/√λ).
- Gerçek besin alımı: Poisson sayımı, sabit κ_u ≈ 259. λ'ya bağlı değil; böylece eksen besine ve enerji varyansına dokunmuyor.
- **İç durum h** (4 sızdıran birim; h ← (1−τ)·h + τ·tanh(W_in·x + W_h·h + b)): **gürültüsüz**, float32 hassasiyetinde. λ'dan etkilenmiyor.
- **Ağırlıklar:** Girdi ağırlıkları, plastisite kodunun yan etkisi olarak ±5'te kırpılıyor. Yinelemeli ve çıkış ağırlıklarına sınır yok. Ağırlık büyüklüğünün ya da iç durumu korumanın bir enerji bedeli yok. Evrimde başlangıç ağırlıkları N(0; 0,5), mutasyon sd'si 0,05. ES'in başlangıçları arasında elle yazılmış filtreler var ve bunların çıkış ağırlığı tasarım gereği en çok 8000'e çıkabiliyor (giriş kazancı küçük, çıkış kazancı büyük bir yapı).

### Geçmiş sınıflamalar (kronolojik; o günkü gerekçeleriyle)

1. **Sıcaklığa bağlı hızlar (26 Kasım):** Yayılmanın ve metabolizmanın sıcaklıkla hızlanması (Stokes–Einstein, Q10) **eklenmedi**. Gerekçe: tutumluluk kuralı; ikinci bir görev (ısıl uzmanlaşma) yaratıp bellek sorusunu karıştırır; °C eşlemesi dayanaksız yeni bir parametre olur. Raporda sınırlılık olarak yazılacak.
2. **Gerçek alıma Poisson gürültüsü (R6-9, 28 Kasım):** "Modele yeni yapı değil, simülasyondaki var olan bir kanalın idealleştirmesinin düzeltilmesi" sayıldı. Yine de gerekçesiyle veriden önce kayda geçti. Yeni parametre κ_u, veriden önce yazılmış bir kalibrasyon kuralıyla belirlendi.
3. **Dış duyunun gürültü biçimi (R6-6, aynı gün):** Dış duyu Gauss olarak bırakıldı; gerekçe tutumluluk ("değişiklik yalnızca gürültüsüz olan kanala"). Sonraki bir turda (R12-2) dış duyu da gerçek Poisson sayımına çevrildi; gerekçe, Gauss gürültünün varyans üzerinden bilgi sızdırmasıydı.
4. **Sıcaklık algısının da λ ile ölçeklenmesi (28 Kasım):** "Isıl algının fiziği sayım değil, ama ölçüm aygıtının hassasiyeti bütün çevre duyularına aynı çarpanla uygulanır." Açıkça "bir tasarım seçimi" olarak kayda geçti.
5. **Bölünme benzetimi (R11-1):** Üremesiz standart sınamada enerjinin sınırsız birikmesini önlemek için eklendi; ölçüm aracının düzeltmesi sayıldı.
6. **İç duruma gürültü (bekliyor):** Bir varsayım denetiminde, "λ ilkesi iç duruma uygulanmamış" bulgusu çıktı. İlk kayıtta "iç duruma gürültü eklemek modele yeni bir yapı eklemektir" diye yazıldı; karar ertelendi.
7. **Ağırlık sınırı (bekliyor):** Aynı denetimde ilk kayıtta "ölçüm aracına ilişkin bir düzeltme" diye yazıldı; karar ertelendi.

### Sorular

Her soruya gerekçeyle yanıt ver. Literatüre dayandığın yerde kaynak göster. Künyesinden emin olmadığın kaynağı "doğrulanacak" diye işaretle.

1. **Genel ölçüt:** "Modele yeni yapı" ile "simülasyon düzeltmesi" arasındaki çizgiyi nasıl tanımlarsın? Ölçütü, bu projeden bağımsız olarak her değişikliğe uygulanabilecek açık koşullar biçiminde yaz. İkiden fazla sınıf gerekiyorsa öner; örneğin uygulama hatası, idealleştirmenin düzeltilmesi, ölçüm aracının düzeltilmesi, yeni model yapısı.
2. **Literatür:** Bu ayrım bilim felsefesinde ve simülasyon metodolojisinde nasıl işleniyor? Bilmeni istediğimiz başlıklar: Popper'ın ad hoc yardımcı varsayım ölçütü, Lakatos'un ilerleyen ve gerileyen program ayrımı, Duhem–Quine sorunu, simülasyon modellerinde doğrulama (verification) ile geçerleme (validation) ayrımı, ajan tabanlı modellerde model amacı ve kalıp yönelimli modelleme (Grimm, Railsback), simülasyon felsefesi (ör. Winsberg). Bunlardan hangisi bizim soruya doğrudan bir ölçüt veriyor, hangisi yalnızca çerçeve sağlıyor?
3. **Serbest parametreler:** Bir düzeltme yeni bir parametre getiriyorsa (ör. κ_u), bu parametre hangi koşulda "serbest" sayılır? Veriden önce yazılmış bir kalibrasyon kuralı onu serbest olmaktan çıkarır mı?
4. **Kuralın kapsamı:** Tutumluluk kuralı modelin kuramsal yapısı için konmuştu. Simülasyonun gerçekçiliğine ilişkin kararlara (ör. sıcaklığa bağlı hızlar) uygulanması doğru mu, yoksa bu bir kapsam kayması mı?
5. **Belirsiz durumlar:** Ölçüt bir değişikliği açıkça sınıflayamıyorsa ne yapılmalı? Seçenekler: (a) varsayılan olarak "yeni yapı" saymak; (b) varsayılan olarak "düzeltme" saymak; (c) iki biçimi birden ölçüp ikisini de önceden kaydetmek (duyarlılık analizi); (d) başka bir şey. Her seçeneğin bilimsel bedelini yaz.
6. **Usul güvencesi:** Ölçütü uygulayacak araştırmacılar, deneyin bazı ara sonuçlarını görmüş olabilir. Ölçütün sonuca göre eğilmesini önlemek için hangi usul güvenceleri gerekir? Örnekler: ölçütün kendisinin önceden kaydı, sınıflamanın bağımsız biri tarafından yapılması, iki biçimin birden raporlanması.

Bu mesajda iç durum gürültüsünü ya da ağırlık sınırını **sınıflama**. Onları bir sonraki mesajda soracağız. Önce genel ölçütü istiyoruz, sonra onu bu iki duruma uygulamanı isteyeceğiz.

### Yanıt biçimi

1. En fazla 5 maddelik özet.
2. Önerdiğin ölçüt: numaralı koşullar ve sınıflar.
3. Sorulara sırayla yanıt.

Türkçe yanıt ver.

---

## Mesaj 2 (Mesaj 1 yanıtlandıktan sonra)

Teşekkürler. Şimdi önerdiğin ölçütü, **kendi yazdığın biçimiyle ve değiştirmeden**, aşağıdaki durumlara uygula. Uygularken ölçütü değiştirme gereği duyarsan bunu ayrıca ve açıkça yaz; ölçütü sessizce uyarlama.

### Durumlar

**A. İç duruma gürültü** (iki biçim):
- A1: İç durum h'ye λ'ya bağlı bir gürültü eklenir. Düzey, var olan kalibrasyon kuralına benzer bir kuralla, veriden önce belirlenir; örneğin "λ = 1'de iç durumun göreli gürültüsü algınınkine eşit". Biyolojik gerekçe: tek hücrede hızlı bellek biyokimyasaldır; molekül sayılarıyla tutulur ve onlar da sayım gürültülüdür.
- A2: İç durum gürültüsü λ'dan bağımsız, kendi parametresiyle eklenir.

**B. Ağırlık sınırı:** ES'in arama uzayında bütün genlere |θ| ≤ c sınırı. Gerekçe: evrimin başlangıç ölçeğiyle (sd 0,5) ve mutasyon adımıyla (0,05) erişebileceği büyüklük. Sınır yalnızca ΔF'nin ölçümünde uygulanır; evrim motoru değişmez.

**C. Ağırlık ya da bellek bedeli:** Ağırlık büyüklüğüne ya da iç durumu korumaya bir enerji bedeli eklenmesi. Hem ölçümde hem evrimde uygulanır.

**D. Yavrunun belleği:** Modelin D kuralında şu cümle var: "Öğrenen ve üreyen birim aynıysa öğrenilen durum da aktarılır." Evrim motorunda yavru boş iç durumla (h = 0) başlıyor. Standart sınamanın bölünme benzetiminde ise iç durum tamamen korunuyor. Üç farklı varsayım var. Motoru modele uydurmak (yavruya iç durumun aktarılması ya da bölünmede paylaştırılması) hangi sınıfa girer?

**E. Geriye dönük tutarlılık:** Mesaj 1'deki 1–5 numaralı geçmiş sınıflamalar senin ölçütüne göre doğru yapılmış mı? Yanlış sınıflanmış olan varsa hangisi ve sonucu ne olur?

### Ek soru (ΔF'nin tanımı)

ΔF'nin ölçmesi gereken şey hangisi: (i) ağın kodlayabileceği en iyi bellekli stratejinin değeri mi, (ii) evrimin bu ortamda erişebileceği bellekli stratejinin değeri mi? Ö17 evrimleşen bellek kullanımını ΔF'ye bağladığına göre, B durumu bu soruya verilecek yanıta bağlı mı? Bu tanım seçimi kendi başına "yeni model yapısı" mıdır?

### Yanıt biçimi

Her durum (A1, A2, B, C, D) için sırayla: sınıf, ölçütün hangi koşulunun belirleyici olduğu, sınıflama belirsizse Mesaj 1'deki 5. sorudaki önerine göre ne yapılacağı, kayda geçmesi gerekenler. Ardından E ve ek soru.

Türkçe yanıt ver.

---

## Mesaj 3 (Mesaj 2 yanıtlandıktan sonra)

Son adım. Proje içinde, seninkinden bağımsız olarak, aşağıdaki ölçüt önerilmişti. Bunu senin yanıtlarını görmeden önce yazdık.

> Bir değişiklik aşağıdaki dördünü birden sağlıyorsa **düzeltme**, sağlamıyorsa **yeni yapı**dır:
> 1. Model ya da simülasyon belgelerinde zaten yazılı bir ilkeyi, uygulanmamış kaldığı bir yere uygular.
> 2. Yeni bir serbest parametre getirmez; parametre varsa var olan bir kalibrasyon kuralıyla belirlenir.
> 3. Yeni bir mekanizma eklemez, bir asimetriyi kaldırır.
> 4. Etkilediği verinin sonucunu görmeden kayda geçer.

Sorular:

1. Bu ölçüt ile seninki nerede ayrışıyor? Ayrıştıkları her durumda (A1, A2, B, C, D ve geçmiş sınıflamalar) hangisi daha savunulabilir, neden?
2. Bu ölçütün zayıf noktaları neler? Özellikle şunlara bak: 1. koşul (yazılı bir ilkeyi geniş yorumlayarak her şeyi "düzeltme" yapmak mümkün mü?), 3. koşul ("asimetri kaldırma" ile "mekanizma ekleme" her zaman ayrılabilir mi?) ve 4. koşul (sonucu kısmen görmüş araştırmacılar için yeterli mi?).
3. Kayda geçirilecek son ölçüt için önerin nedir: seninki, bizimki, ya da ikisinin birleşimi? Son hâlini numaralı koşullar olarak yaz.

Türkçe yanıt ver.
