Sen bağımsız bir hakemsin. Bu kez kod ya da sonuç değil, bir yöntem ilkesi inceleyeceksin. İnceleme bilerek veriye kör tutuluyor. Deneyin hiçbir sonucunu görmeyeceksin. Ölçütü, hangi sonuca yol açacağını bilmeden önermeni istiyoruz.

Bağlam

Proje iki katmanlı:

Model (zeka_modeli.md; ekteki özet): Zekânın doğada ortaya çıkışını açıklayan, literatüre dayalı bir kuram. Kurallar A, B, C, D ve Ortam. Öngörüler Ö1…Ö19.
Simülasyon: Modelin öngörülerini sınayan bir yapay yaşam ortamı (JAX). Karanlık bir mağarada tek bir kimyasal kaynak var. Canlılar 4 birimlik sızdıran yinelemeli bir ağla yönetiliyor ve evrimleşiyor.
Sınanan öngörü (Ö17, üçüncü yazım; deneyden önce kayıtlı): Algı hassasiyeti ekseni λ boyunca, evrimleşen bellek kullanımı (M_zaman: iç durum sıfırlanınca standart sınama değerinin göreli kaybı), evrimden önce aynı koşulda ölçülen "belleğin uyum değeri" (ΔF) sırasıyla artar. ΔF'nin tanımı: bellekli strateji ailesinin eniyileyiciyle (evrim stratejisi, ES) bulunan en iyisinin, belleksiz ailenin en iyisine göre göreli üstünlüğü. En düşük λ koşulunda ve eğimsiz bir denetim koşulunda M_zaman sıfıra eşdeğerdir. (Ekteki özette Ö17'nin daha eski bir yazımı var; geçerli olan buradaki yazımdır.)

Tutumluluk kuralı

Projenin kuralı (proje talimatları, sözcüğü sözcüğüne):

Modele yeni bir yapı ancak ön kayıtlı bir öngörü tutmadığında, ekleme yeni ve sınanabilir bir öngörü getirdiğinde ve sınamadan önce kayda geçtiğinde eklenir.

Kuralın kökeni: Kural ilk olarak modelin kendisi için, "iç içe tekrar eden yapıların sayısı" bağlamında konmuştu (zeka_modeli.md §10, 19 Kasım 2026). Gerekçesi Lakatos'un ilerleyen ve gerileyen program ayrımıydı: yapı sayısı serbest kalırsa hipotez her şeyi açıklar ve yanlışlanamaz olur. Kural sonra genelleştirilerek proje talimatlarına girdi.

Simülasyon değişiklikleri ise red team incelemesinden geçerek, kayda geçerek ve veriden önce yapılıyor. Bunlar tutumluluk kuralının üç koşulunu beklemiyor.

Sorun: Bir değişikliğin "modele yeni yapı" mı yoksa "simülasyonun düzeltilmesi" mi olduğunu belirleyen yazılı bir ölçüt yok. Şimdiye kadar her durumda ayrı karar verildi.

Simülasyonda gürültü nasıl uygulanıyor

Tek bir boyutsuz parametre λ, "canlının ölçüm aygıtının hassasiyeti" olarak tanımlanıyor ve bütün duyulara aynı çarpanla uygulanıyor:

Dış kimyasal algısı: ortalaması C olan bir Poisson sayımı, κ_c = λ/sd² ile ölçekli (sd = 0,1).
Enerji değişimi algısı (iç duyu): bir önceki adımın kazancı ve bedeli ayrı ayrı Poisson sayımıyla, κ_E = λ/(sd²·take_ref) ile. Kalibrasyon kuralı: λ = 1'de, kaynakta, enerji algısının göreli gürültüsü dış duyununkine eşit.
Sıcaklık, enerji düzeyi (iç duyu), organik madde, atık ve ışık: Gauss gürültü, sd/√λ ile ölçekli (sıcaklıkta 2·sd/√λ).
Gerçek besin alımı: Poisson sayımı, sabit κ_u ≈ 259. λ'ya bağlı değil; böylece eksen besine ve enerji varyansına dokunmuyor.
İç durum h (4 sızdıran birim; h ← (1−τ)·h + τ·tanh(W_in·x + W_h·h + b)): gürültüsüz, float32 hassasiyetinde. λ'dan etkilenmiyor.
Ağırlıklar: Girdi ağırlıkları, plastisite kodunun yan etkisi olarak ±5'te kırpılıyor. Yinelemeli ve çıkış ağırlıklarına sınır yok. Ağırlık büyüklüğünün ya da iç durumu korumanın bir enerji bedeli yok. Evrimde başlangıç ağırlıkları N(0; 0,5), mutasyon sd'si 0,05. ES'in başlangıçları arasında elle yazılmış filtreler var ve bunların çıkış ağırlığı tasarım gereği en çok 8000'e çıkabiliyor (giriş kazancı küçük, çıkış kazancı büyük bir yapı).
Geçmiş sınıflamalar (kronolojik; o günkü gerekçeleriyle)

Sıcaklığa bağlı hızlar (26 Kasım): Yayılmanın ve metabolizmanın sıcaklıkla hızlanması (Stokes–Einstein, Q10) eklenmedi. Gerekçe: tutumluluk kuralı; ikinci bir görev (ısıl uzmanlaşma) yaratıp bellek sorusunu karıştırır; °C eşlemesi dayanaksız yeni bir parametre olur. Raporda sınırlılık olarak yazılacak.
Gerçek alıma Poisson gürültüsü (R6-9, 28 Kasım): "Modele yeni yapı değil, simülasyondaki var olan bir kanalın idealleştirmesinin düzeltilmesi" sayıldı. Yine de gerekçesiyle veriden önce kayda geçti. Yeni parametre κ_u, veriden önce yazılmış bir kalibrasyon kuralıyla belirlendi.
Dış duyunun gürültü biçimi (R6-6, aynı gün): Dış duyu Gauss olarak bırakıldı; gerekçe tutumluluk ("değişiklik yalnızca gürültüsüz olan kanala"). Sonraki bir turda (R12-2) dış duyu da gerçek Poisson sayımına çevrildi; gerekçe, Gauss gürültünün varyans üzerinden bilgi sızdırmasıydı.
Sıcaklık algısının da λ ile ölçeklenmesi (28 Kasım): "Isıl algının fiziği sayım değil, ama ölçüm aygıtının hassasiyeti bütün çevre duyularına aynı çarpanla uygulanır." Açıkça "bir tasarım seçimi" olarak kayda geçti.
Bölünme benzetimi (R11-1): Üremesiz standart sınamada enerjinin sınırsız birikmesini önlemek için eklendi; ölçüm aracının düzeltmesi sayıldı.
İç duruma gürültü (bekliyor): Bir varsayım denetiminde, "λ ilkesi iç duruma uygulanmamış" bulgusu çıktı. İlk kayıtta "iç duruma gürültü eklemek modele yeni bir yapı eklemektir" diye yazıldı; karar ertelendi.
Ağırlık sınırı (bekliyor): Aynı denetimde ilk kayıtta "ölçüm aracına ilişkin bir düzeltme" diye yazıldı; karar ertelendi.
Sorular

Her soruya gerekçeyle yanıt ver. Literatüre dayandığın yerde kaynak göster. Künyesinden emin olmadığın kaynağı "doğrulanacak" diye işaretle.

Genel ölçüt: "Modele yeni yapı" ile "simülasyon düzeltmesi" arasındaki çizgiyi nasıl tanımlarsın? Ölçütü, bu projeden bağımsız olarak her değişikliğe uygulanabilecek açık koşullar biçiminde yaz. İkiden fazla sınıf gerekiyorsa öner; örneğin uygulama hatası, idealleştirmenin düzeltilmesi, ölçüm aracının düzeltilmesi, yeni model yapısı.
Literatür: Bu ayrım bilim felsefesinde ve simülasyon metodolojisinde nasıl işleniyor? Bilmeni istediğimiz başlıklar: Popper'ın ad hoc yardımcı varsayım ölçütü, Lakatos'un ilerleyen ve gerileyen program ayrımı, Duhem–Quine sorunu, simülasyon modellerinde doğrulama (verification) ile geçerleme (validation) ayrımı, ajan tabanlı modellerde model amacı ve kalıp yönelimli modelleme (Grimm, Railsback), simülasyon felsefesi (ör. Winsberg). Bunlardan hangisi bizim soruya doğrudan bir ölçüt veriyor, hangisi yalnızca çerçeve sağlıyor?
Serbest parametreler: Bir düzeltme yeni bir parametre getiriyorsa (ör. κ_u), bu parametre hangi koşulda "serbest" sayılır? Veriden önce yazılmış bir kalibrasyon kuralı onu serbest olmaktan çıkarır mı?
Kuralın kapsamı: Tutumluluk kuralı modelin kuramsal yapısı için konmuştu. Simülasyonun gerçekçiliğine ilişkin kararlara (ör. sıcaklığa bağlı hızlar) uygulanması doğru mu, yoksa bu bir kapsam kayması mı?
Belirsiz durumlar: Ölçüt bir değişikliği açıkça sınıflayamıyorsa ne yapılmalı? Seçenekler: (a) varsayılan olarak "yeni yapı" saymak; (b) varsayılan olarak "düzeltme" saymak; (c) iki biçimi birden ölçüp ikisini de önceden kaydetmek (duyarlılık analizi); (d) başka bir şey. Her seçeneğin bilimsel bedelini yaz.
Usul güvencesi: Ölçütü uygulayacak araştırmacılar, deneyin bazı ara sonuçlarını görmüş olabilir. Ölçütün sonuca göre eğilmesini önlemek için hangi usul güvenceleri gerekir? Örnekler: ölçütün kendisinin önceden kaydı, sınıflamanın bağımsız biri tarafından yapılması, iki biçimin birden raporlanması.
Bu mesajda iç durum gürültüsünü ya da ağırlık sınırını sınıflama. Onları bir sonraki mesajda soracağız. Önce genel ölçütü istiyoruz, sonra onu bu iki duruma uygulamanı isteyeceğiz.

Yanıt biçimi

En fazla 5 maddelik özet.
Önerdiğin ölçüt: numaralı koşullar ve sınıflar.
Sorulara sırayla yanıt.
Türkçe yanıt ver.

1. Özet
Dört sınıflı ayrım gerekir: "Modele yeni yapı" ile "simülasyon düzeltmesi" ikiliği yetersizdir; değişiklikler uygulama hatası, ölçüm aracı düzeltmesi, idealleştirme düzeltmesi ve yeni model yapısı olarak dört sınıfa ayrılmalıdır.

Sınır çizgisi ontoloji ve seçilim eksenidir: Bir değişiklik ajana yeni bir işlevsel kapasite, ortama yeni bir seçilim görevi veya veriden bağımsız sabitlenemeyen bir serbest parametre ekliyorsa "yeni model yapısı"dır; var olan bir mekanizmadaki kod/ölçüm/idealleştirme kusurunu gideriyorsa düzeltmedir.

Tutumluluk kuralı kapsam kaymasına uğramıştır: Kuramın yanlışlanabilirliğini koruyan Lakatosçu tutumluluk kuralı ile simülasyonda karıştırıcı değişkenleri önleyen deneysel yalıtım ilkesi birbirinden ayrılmalıdır.

Ön kalibrasyon veriye uydurmayı önler ama tasarım bağımlılığını kaldırmaz: Veriden önce yazılmış bir kalibrasyon kuralı parametreyi "veriye göre serbest" olmaktan çıkarır, ancak kuralın kendisi bir tasarım seçimi olduğu için duyarlılık kontrolü gerektirir.

Belirsiz durumlarda ve ara sonuç görüldüğünde tek güvence körleştirme ve çift raporlamadır: Sınırda kalan değişiklikler bağımsız/kör hakemlikle sınıflanmalı, belirsizlik sürüyorsa her iki biçim de önceden kaydedilerek duyarlılık analizi olarak raporlanmalıdır.

2. Önerilen Ölçüt: Koşullar ve Sınıflar
Bir değişikliğin hangi sınıfa girdiğini belirlemek için aşağıdaki numaralı koşullar sırasıyla uygulanır. İlk sağlanan koşul değişikliğin sınıfını ve tabi olacağı usulü belirler.

Belirtim ve Korunum Koşulu (Uygulama Hatası / Doğrulama)

Koşul: Değişiklik, önceden yazılı olarak tanımlanmış matematiksel/kavramsal belirtimden sapan bir kodu, fiziksel korunum ihlalini (ör. enerji/madde kaybı) veya sayısal yaklaşımın amaçlanmayan bir bilgi sızıntısını (ör. yaklaşım hatasıyla varyans üzerinden sinyal sızması) mı gideriyor?

Sınıf: Sınıf 1 — Uygulama Hatası (Verification Bug).

Usul: Tutumluluk kuralına tabi değildir. Doğrudan düzeltilir, değişiklik günlüğüne işlenir.

Sınama Düzeneği Koşulu (Ölçüm Aracı Düzeltmesi)

Koşul: Değişiklik, sınanan sistemin (evrimleşen ajanın veya evrim ortamının) dinamiklerine hiç dokunmadan yalnızca gözlem, değerlendirme veya standart sınama protokolündeki bir yapay etkiyi (artifact) mi gideriyor?

Sınıf: Sınıf 2 — Ölçüm Aracı Düzeltmesi.

Usul: Tutumluluk kuralına tabi değildir. Veriden önce (veya körleştirilmiş incelemeyle) gerekçesiyle kayda geçirilir.

Ontoloji, Görev ve Serbestlik Koşulu (Yeni Model Yapısı)

Koşul: Değişiklik aşağıdakilerden en az birini yapıyor mu?

(a) Kuramın temel düzenlemelerine veya ajanın işlevsel kapasitelerine daha önce tanımlanmamış yeni bir bileşen (yeni bir bellek türü, yeni bir duyu/eylem kanalı, yeni bir bedel/ödül mekanizması) ekliyor.

(b) Ortama, sınanan öngörünün sorusundan bağımsız yeni bir seçilim baskısı veya ikinci bir görev ekliyor.

(c) Kuramdan, fiziksel sabitlerden veya veriden bağımsız bir kalibrasyon kuralından türetilemeyen yeni bir serbest parametre getiriyor.

Sınıf: Sınıf 4 — Modele Yeni Yapı.

Usul: Tutumluluk kuralının üç koşuluna (ön kayıtlı öngörünün tutmaması + yeni sınanabilir öngörü getirmesi + sınamadan önce kayıt) sıkı biçimde tabidir.

Kanal İdealleştirmesi Koşulu (İdealleştirme Düzeltmesi)

Koşul: 1. ve 2. koşulları sağlamayan, ancak 3. koşuldaki (a), (b) ve (c) şıklarının hiçbirini ihlal etmeyen değişiklik; sistemde zaten var olan bir kanalın veya mekanizmanın gerçekdışı bir idealleştirmesini (ör. gürültüsüz aktarım, sonsuz hassasiyet) gidermeye mi yöneliktir?

Sınıf: Sınıf 3 — İdealleştirme Düzeltmesi.

Usul: Tutumluluk kuralının "öngörünün tutmaması" şartını beklemez. Ancak veriden önce red team incelemesinden geçmesi, gerekçesinin kayda geçmesi ve eğer sınanan bağımsız değişkenle (ör. 
λ
λ) doğrudan etkileşiyorsa duyarlılık analiziyle desteklenmesi gerekir.

3. Sorulara Yanıtlar
1. Genel ölçüt
Yukarıdaki dört sınıflı yapı, iki temel eksen üzerine kuruludur: değişikliğin yeri (kod/ölçüm mü, yoksa sistem dinamikleri mi?) ve epistemik etkisi (mevcut bir mekanizmanın idealleştirmesini mi gideriyor, yoksa yeni bir kapasite/görev/serbestlik mi ekliyor?).

İkili ayrım ("yeni yapı" vs. "düzeltme") yetersiz kalır çünkü bir kod hatası (ör. korunum ihlali) ile bir idealleştirme düzeltmesi (ör. gürültüsüz bir kanala fiziksel gürültü eklemek) aynı epistemik riski taşımaz. Kod hatası her koşulda düzeltilmek zorundadır; idealleştirme düzeltmesi ise sınanan hipotezin kapsamını sessizce daraltma veya genişletme riski taşır ve bu nedenle ek usul güvencesi (red team, ön kayıt, gerekirse duyarlılık analizi) gerektirir.

2. Literatür
Belirtilen başlıkların soruya katkısı "doğrudan ölçüt verenler" ve "kavramsal çerçeve sağlayanlar" olarak ikiye ayrılır:

Doğrudan ölçüt verenler:

Doğrulama (Verification) ve Geçerleme (Validation) ayrımı (Sargent 2013; Oberkampf ve Roy 2010 — doğrulanacak): Doğrulama, "kod matematiksel belirtimi doğru uyguluyor mu?" sorusunu; geçerleme ise "model, amaçlanan olguyu yeterince temsil ediyor mu?" sorusunu sorar. Bu ayrım, Sınıf 1 (Uygulama Hatası) ile diğer sınıflar arasına doğrudan ve kesin bir çizgi çeker.

Ajan Tabanlı Modellerde Model Amacı ve Kalıp Yönelimli Modelleme (Grimm ve Railsback 2005, Individual-based Modeling and Ecology; Grimm vd. 2005, Science): Bir simülasyona hangi mekanizmanın ekleneceğine "gerçekçilik" değil, modelin amacı (araştırma sorusu) karar verir. Araştırma sorusunu yanıtlamak için gerekli olmayan, aksine ikinci bir görev yaratan detaylar dışarıda bırakılır. Bu yaklaşım, Sınıf 3 ile Sınıf 4 (özellikle 3b koşulu) arasındaki sınır için doğrudan işlevsel ölçüt verir.

Popper'ın ad hoc yardımcı varsayım ölçütü (Popper 1959, The Logic of Scientific Discovery): Bir yardımcı varsayım yalnızca bir çürütmeyi savuşturmak için ekleniyor ve sistemin yanlışlanabilirliğini (yeni sınanabilir öngörülerini) artırmıyorsa ad hoctur. Bu, Sınıf 4 için geçerli olan tutumluluk kuralının doğrudan mantıksal temelidir.

Çerçeve sağlayanlar:

Lakatos'un araştırma programları (Lakatos 1970, Falsification and the Methodology of Scientific Research Programmes): Sert çekirdek (kuramın temel ilkeleri) ve koruyucu kuşak (yardımcı varsayımlar ve simülasyon kabulleri) ayrımı, projenin tutumluluk kuralının doğrudan kaynağıdır. Ancak bir simülasyon değişikliğinin koruyucu kuşakta meşru bir düzeltme mi yoksa sert çekirdeğe müdahale mi olduğunu tek başına belirlemez; değerlendirme için makro çerçeve sunar.

Duhem–Quine sorunu (Duhem 1906/1954; Quine 1951): Bir öngörü tek başına değil, simülasyon kodu, ölçüm aracı ve yardımcı varsayımlarla birlikte sınanır. Bu tez doğrudan bir sınıflama ölçütü vermez; ancak verinin tek başına "hata kuramda mı, simülasyonda mı?" sorusunu yanıtlayamayacağını göstererek, neden veriden önce yazılı bir ölçüt ve usul güvencesi gerektiğini temellendirir.

Simülasyon felsefesi (Winsberg 2010, Science in the Age of Computer Simulation): Winsberg, simülasyonların kuramdan saf tümdengelimle çıkmadığını; "kurgusal unsurlar" (fictions), sayısal yaklaşımlar ve idealleştirmeler içerdiğini gösterir. Bu literatür, Sınıf 3 (İdealleştirme Düzeltmesi) kategorisinin neden kuramdan ayrı bir epistemik statüye sahip olduğunu anlamak için felsefi çerçeve sağlar.

3. Serbest parametreler
Bir parametre, değeri kuramdan, fiziksel sabitlerden veya sistemin başka bir parçasından zorunlu olarak türetilemiyorsa ve araştırmacıya sınanan bağımlı değişkenin (
M
zaman
M 
zaman
​
 , 
Δ
F
ΔF) sonucunu etkileyebilecek yeni bir ayar derecesi (degree of freedom) veriyorsa serbest sayılır.

Veriden önce yazılmış bir kalibrasyon kuralı (ör. 
κ
u
κ 
u
​
 'nun, kaynakta göreli gürültüyü dış duyuya eşitleyecek şekilde sabitlenmesi) parametreyi veriye göre serbest olmaktan çıkarır; yani p-hacking ve veriye uydurma (overfitting) riskini engeller. Ancak onu tamamen "serbest olmayan" (zorunlu) bir sabit hâline getirmez. Çünkü kalibrasyon kuralının kendisi bir tasarım seçimidir (örneğin oranın 
1
:
1
1:1 değil 
1
:
2
1:2 seçilmemesi için fiziksel bir zorunluluk yoktur). Bu nedenle ön kalibrasyonlu parametreler "tasarıma koşullu" (design-contingent) sayılmalı; eğer sınanan öngörünün yönünü etkileme potansiyeli varsa, kalibrasyon noktasının etrafında duyarlılık kontrolü yapılmalıdır.

4. Kuralın kapsamı
Tutumluluk kuralının simülasyon gerçekçiliğine ilişkin kararlara (ör. sıcaklığa bağlı hızların eklenmemesi) uygulanması teknik olarak bir kapsam kaymasıdır, ancak ulaşılan kararın (eklememe kararının) bilimsel gerekçesi doğrudur.

Burada iki farklı ilke birbirine karışmaktadır:

Kuramsal Tutumluluk (Lakatos): Kuramın her şeyi açıklayacak şekilde şişmesini ve yanlışlanamaz olmasını önler.

Deneysel Yalıtım / Model Amacına Uygunluk (Grimm ve Railsback): Simülasyonda sınanan mekanizmayı (
λ
λ ekseninde bellek kullanımı), ilgisiz ikinci görevlerle (ısıl uzmanlaşma) ve karıştırıcı değişkenlerle kirletmemeyi amaçlar.

Sıcaklığa bağlı hızların dışarıda bırakılması, kuramın yanlışlanabilirliğini korumaktan çok deneyin iç geçerliliğini korumak içindir. Bu nedenle proje belgelerinde bu iki ilke ayrılmalı; kuram katmanı için Tutumluluk Kuralı, simülasyon katmanı için Deneysel Yalıtım İlkesi tanımlanmalıdır.

5. Belirsiz durumlar
Ölçütün açıkça sınıflayamadığı sınır vakalarında seçeneklerin bilimsel bedelleri şunlardır:

(a) Varsayılan olarak "yeni yapı" saymak:

Bedeli: Yapay sonuç (artifact) ve Tip II hata riski. Gerçekten simülasyonun bir idealleştirme kusuru olan bir sorun düzeltilmezse, deney kuramı değil simülasyonun kusurlu bir özelliğini sınar. Kuram haksız yere çürütülebilir veya yanlış gerekçeyle desteklenebilir.

(b) Varsayılan olarak "düzeltme" saymak:

Bedeli: Koruyucu kuşağın şişmesi ve Tip I hata riski. Kurama gizlice yeni mekanizmalar ve serbestlik dereceleri sızar; tutumluluk kuralı aşınır ve araştırma programı Lakatosçu anlamda gerileyen bir programa dönüşür.

(c) İki biçimi birden ölçüp ikisini de önceden kaydetmek (duyarlılık / çoklu evren analizi):

Bedeli: Hesaplama maliyeti ve yorumlama belirsizliği. İki biçim farklı sonuç verirse ve hangisinin birincil test sayılacağı önceden belirtilmemişse, araştırmacı sonuçları gördükten sonra işine geleni seçme (cherry-picking) eğilimine girebilir.

(d) Önerilen hibrit yaklaşım (Bağlayıcı kör sınıflama + zorunlu duyarlılık analizi):

Belirsiz durum önce bağımsız/kör bir hakeme gider. Hakem de kesin sınıf belirleyemiyorsa (c) seçeneği uygulanır, ancak veriden önce bir biçim birincil analiz, diğeri sağlamlık (robustness) kontrolü olarak etiketlenir. İki biçim çelişirse sonuç "bu tasarım seçimine duyarlı / kesinleşmemiş" olarak raporlanır. Bu yaklaşım, hem yapay sonuç hem de ad hoc sızma riskini en aza indirir.

6. Usul güvencesi
Araştırmacıların ara sonuçları görmüş olması, bilinçsiz güdülenmiş akıl yürütme (motivated reasoning) ve sonuca göre ölçüt esnetme riskini doğurur. Bunu önlemek için şu usul güvenceleri gerekir:

Ölçütün bağımsız ön kaydı: Sınıflama ölçütü ve karar ağacı, belirli bir değişiklik tartışılmadan önce (bu incelemede olduğu gibi) yazılı olarak dondurulmalıdır.

Körleştirilmiş bağımsız hakemlik: Sınırda kalan değişikliklerin sınıflaması, deneyin ara sonuçlarını (değişikliğin 
Δ
F
ΔF veya 
M
zaman
M 
zaman
​
  üzerindeki etkisini) bilmeyen bağımsız bir hakem tarafından yapılmalıdır.

Sonuçtan arındırılmış gerekçe (blinded rationale): Hakeme sunulan değişiklik önerisinde ara sonuçlara veya beklenen etki yönüne hiçbir atıf yapılmamalı; yalnızca kuramsal tutarlılık, fiziksel/matematiksel belirtim ve kod yapısı üzerinden argüman kurulmalıdır.

Zaman damgalı değişiklik günlüğü ve çift raporlama: Ara sonuçlar görüldükten sonra yapılan her Sınıf 3 (idealleştirme) değişikliği "veri sonrası (post-hoc) karar" olarak açıkça damgalanmalı ve hem değişiklik öncesi hem değişiklik sonrası sonuçlar birlikte raporlanmalıdır.

Teşekkürler. Şimdi önerdiğin ölçütü, kendi yazdığın biçimiyle ve değiştirmeden, aşağıdaki durumlara uygula. Uygularken ölçütü değiştirme gereği duyarsan bunu ayrıca ve açıkça yaz; ölçütü sessizce uyarlama.

Durumlar

A. İç duruma gürültü (iki biçim):

A1: İç durum h'ye λ'ya bağlı bir gürültü eklenir. Düzey, var olan kalibrasyon kuralına benzer bir kuralla, veriden önce belirlenir; örneğin "λ = 1'de iç durumun göreli gürültüsü algınınkine eşit". Biyolojik gerekçe: tek hücrede hızlı bellek biyokimyasaldır; molekül sayılarıyla tutulur ve onlar da sayım gürültülüdür.
A2: İç durum gürültüsü λ'dan bağımsız, kendi parametresiyle eklenir.
B. Ağırlık sınırı: ES'in arama uzayında bütün genlere |θ| ≤ c sınırı. Gerekçe: evrimin başlangıç ölçeğiyle (sd 0,5) ve mutasyon adımıyla (0,05) erişebileceği büyüklük. Sınır yalnızca ΔF'nin ölçümünde uygulanır; evrim motoru değişmez.

C. Ağırlık ya da bellek bedeli: Ağırlık büyüklüğüne ya da iç durumu korumaya bir enerji bedeli eklenmesi. Hem ölçümde hem evrimde uygulanır.

D. Yavrunun belleği: Modelin D kuralında şu cümle var: "Öğrenen ve üreyen birim aynıysa öğrenilen durum da aktarılır." Evrim motorunda yavru boş iç durumla (h = 0) başlıyor. Standart sınamanın bölünme benzetiminde ise iç durum tamamen korunuyor. Üç farklı varsayım var. Motoru modele uydurmak (yavruya iç durumun aktarılması ya da bölünmede paylaştırılması) hangi sınıfa girer?

E. Geriye dönük tutarlılık: Mesaj 1'deki 1–5 numaralı geçmiş sınıflamalar senin ölçütüne göre doğru yapılmış mı? Yanlış sınıflanmış olan varsa hangisi ve sonucu ne olur?

Ek soru (ΔF'nin tanımı)

ΔF'nin ölçmesi gereken şey hangisi: (i) ağın kodlayabileceği en iyi bellekli stratejinin değeri mi, (ii) evrimin bu ortamda erişebileceği bellekli stratejinin değeri mi? Ö17 evrimleşen bellek kullanımını ΔF'ye bağladığına göre, B durumu bu soruya verilecek yanıta bağlı mı? Bu tanım seçimi kendi başına "yeni model yapısı" mıdır?

A ve B ile ilgili kararlar, deneyin bazı ara sonuçları görüldükten sonra verilecek (değerleri sana verilmiyor). Kendi 6. maddene göre her durum için ne gerektiğini yaz: veri sonrası damgası, iki biçimin ölçülmesi gerekip gerekmediği ve gerekiyorsa hangisinin birincil analiz olacağı.

Yanıt biçimi

Her durum (A1, A2, B, C, D) için sırayla: sınıf, ölçütün hangi koşulunun belirleyici olduğu, sınıflama belirsizse Mesaj 1'deki 5. sorudaki önerine göre ne yapılacağı, kayda geçmesi gerekenler. Ardından E ve ek soru.

Türkçe yanıt ver.

Önerdiğim ölçütü değiştirmeden, Mesaj 1'deki 4 koşullu sırasıyla (1 → 2 → 3 → 4) her duruma uyguluyorum. Uygulama sırasında ölçütte gördüğüm tek eksiklik notunu en sonda ayrıca belirttim.

A1. İç duruma 
λ
λ'ya bağlı gürültü (veriden önce kalibrasyon kuralıyla)
Sınıf: Sınıf 3 — İdealleştirme Düzeltmesi.

Belirleyici koşul: Koşul 4.

Koşul 1 sağlanmaz: 
λ
λ önceden "duyu hassasiyeti" olarak tanımlanmıştır; iç durumun (
h
h) gürültüsüz olması bir kod hatası (belirtimden sapma) değildir.

Koşul 2 sağlanmaz: Evrim motorunun ve ajanın kendi dinamiklerini değiştirir.

Koşul 3 sağlanmaz: Yeni bir işlevsel kapasite eklemez (
h
h ve gürültü zaten mevcuttur), ikinci bir seçilim görevi yaratmaz ve veriden önce yazılmış bir kalibrasyon kuralı kullandığı için 3(c) anlamında serbest parametre getirmez.   
zeka_modeli_deney_ozeti.md

Koşul 4 sağlanır: Mevcut bir iç kanalın gerçekdışı idealleştirmesini (float32 hassasiyetinde gürültüsüz bellek) giderir.

Belirsizlik ve usul güvencesi (Madde 5 ve 6):

λ
λ'nın anlamını "duyu hassasiyeti"nden "hücre içi biyokimyasal hassasiyet"e genişlettiği için sınırda bir Sınıf 3 vakasıdır.

Karar ara sonuçlar görüldükten sonra verileceği için veri sonrası (post-hoc) karar olarak damgalanmalıdır.

Hem sınanan bağımsız değişken (
λ
λ) ile doğrudan etkileştiği hem de veri sonrası karar olduğu için iki biçim birden (gürültüsüz 
h
h ve gürültülü 
h
h) ölçülmeli ve raporlanmalıdır.

Birincil analiz: Ön kayıtlı olan gürültüsüz 
h
h biçimi birincil analiz olarak kalmalı; A1 ise duyarlılık / sağlamlık analizi olarak sunulmalıdır.

Kayda geçmesi gerekenler: Kalibrasyon kuralının tam matematiksel tanımı, biyolojik gerekçesi, veri sonrası karar damgası ve iki biçimin çelişmesi hâlinde sonucun "bu tasarım seçimine duyarlı" sayılacağı taahhüdü.

A2. İç duruma 
λ
λ'dan bağımsız, kendi parametresiyle gürültü
Sınıf: Sınıf 4 — Modele Yeni Yapı.

Belirleyici koşul: Koşul 3(c).

Kuramdan, fiziksel sabitlerden veya veriden bağımsız bir kalibrasyon kuralından türetilemeyen, bağımlı değişkeni (
M
zaman
M 
zaman
​
 , 
Δ
F
ΔF) doğrudan etkileyebilecek yeni bir serbest parametre ekler.

Belirsizlik ve usul güvencesi: Belirsizlik yoktur. Tutumluluk kuralının üç koşuluna tabidir (ön kayıtlı öngörü tutmadığında, yeni sınanabilir öngörü getirerek ve sınamadan önce kayda geçerek eklenebilir). Mevcut Ö17 sınamasına veri sonrası eklenemez.

Kayda geçmesi gerekenler: Mevcut deney için reddedildiği; yalnızca Ö17'nin ön kayıtlı biçimi başarısız olursa ve bu yeni parametreye bağlı ayrı bir öngörü üretilirse sonraki aşamada değerlendirileceği.

B. Ağırlık sınırı (yalnızca ES'te 
Δ
F
ΔF ölçümünde 
∣
θ
∣
≤
c
∣θ∣≤c)
Sınıf: Sınıf 2 — Ölçüm Aracı Düzeltmesi.

Belirleyici koşul: Koşul 2.

Evrim motorunun, ajanın ve ortamın dinamiklerine hiç dokunmaz; yalnızca 
Δ
F
ΔF'yi hesaplayan eniyileme/ölçüm düzeneğindeki (ES) bir arama uzayı sorununu giderir.

Belirsizlik ve usul güvencesi (Madde 5 ve 6):

Sınıfı ölçüt gereği açıktır, ancak 
c
c sınırının seçimi ölçüm aracına yeni bir ayar derecesi sokar ve ara sonuçlar görüldükten sonra yapılmaktadır.

Veri sonrası (post-hoc) ölçüm aracı düzeltmesi olarak damgalanmalıdır.

İki biçim birden (sınırsız ES ve 
∣
θ
∣
≤
c
∣θ∣≤c sınırlı ES) ölçülmeli ve raporlanmalıdır.

Birincil analiz: Ön kayıtlı sınırsız ES birincil analiz olarak korunmalı; sınırlı ES ise duyarlılık analizi olarak raporlanmalıdır.

Kayda geçmesi gerekenler: 
c
c değerinin evrimin başlangıç ölçeği ve mutasyon adımından nasıl türetildiği (veriden bağımsız kuralı), veri sonrası damgası ve iki biçimin 
Δ
F
ΔF sıralamasını değiştirip değiştirmediği.

C. Ağırlık ya da bellek bedeli (hem ölçümde hem evrimde)
Sınıf: Sınıf 4 — Modele Yeni Yapı.

Belirleyici koşul: Koşul 3(a) ve 3(c).

Ajanın işlevsel mekanizmasına daha önce tanımlanmamış yeni bir enerji bedeli mekanizması ekler (3a) ve büyük olasılıkla bu bedelin katsayısı için yeni bir serbest parametre getirir (3c).

Belirsizlik ve usul güvencesi: Belirsizlik yoktur. Tutumluluk kuralına sıkı biçimde tabidir; mevcut sınamaya eklenemez.

Kayda geçmesi gerekenler: Tutumluluk kuralı gereği bu deneyin dışında bırakıldığı; gerekirse raporda sınırlılık olarak belirtileceği.

D. Yavrunun belleği (
h
h'nin aktarılması / paylaştırılması)
Sınıf: Belirsiz — Sınıf 1 (Uygulama Hatası) ile Sınıf 3 (İdealleştirme Düzeltmesi) arasında.

Not: Standart sınamanın bölünme benzetiminde 
h
h'nin korunurken evrim motorunda sıfırlanması (h = 0.0), ölçüm aracı ile evrim motoru arasında açık bir uyumsuzluktur. Yalnızca bölünme benzetimini evrim motoruna uydurmak (
h
h'yi orada da sıfırlamak) doğrudan Sınıf 2 (Ölçüm Aracı Düzeltmesi) olur.


o6_jax_e.py
Belirleyici koşul: Kuramın D kuralındaki "öğrenilen durum da aktarılır" ifadesinin kapsamına bağlıdır:   
zeka_modeli_deney_ozeti.md

Eğer "öğrenilen durum" yalnızca plastisite ağırlıklarını (
W
l
W 
l
​
 ) değil, anlık yinelemeli iç durumu (
h
h) da kapsıyorsa, evrim motorunun 
h
h'yi sıfırlaması yazılı belirtimden sapmadır (Koşul 1 → Sınıf 1).

Eğer "öğrenilen durum" yalnızca uzun süreli plastisiteyi (
W
l
W 
l
​
 ) kapsıyorsa, 
h
h'nin bölünmede nasıl davrandığı belirtilmemiştir; bu durumda 
h
h'yi aktarmak mevcut bir mekanizmanın idealleştirmesini değiştirmektir (Koşul 4 → Sınıf 3).

Belirsizlik durumunda yapılacaklar (Madde 5): Önce kör bir hakem (veya modelin yazarı, sonuçlara bakmadan) D kuralının 
h
h'yi kapsayıp kapsamadığını kavramsal olarak netleştirmelidir. Belirsizlik sürerse, evrim motorunda mevcut hâl (
h
=
0
h=0) birincil analiz, bölünmede 
h
h'nin korunduğu/paylaştırıldığı biçim ise duyarlılık analizi olarak önceden kaydedilip birlikte raporlanmalıdır. Her hâlükârda standart sınamadaki bölünme benzetimi, seçilen evrim kuralıyla tutarlı hâle getirilmelidir.

Kayda geçmesi gerekenler: D kuralındaki "öğrenilen durum" tanımının netleştirilmesi ve evrim motoru ile bölünme benzetimi arasındaki uyumsuzluğun giderildiği.

E. Geriye dönük tutarlılık (Mesaj 1'deki 1–5 numaralı sınıflamalar)
Sıcaklığa bağlı hızlar (26 Kasım) — Doğru karar, kısmen hatalı gerekçe.

Ölçütümde Koşul 3(b) (ikinci bir görev: ısıl uzmanlaşma) ve 3(c) (°C eşlemesi için serbest parametre) nedeniyle Sınıf 4'tür. Eklenmemesi doğrudur; ancak gerekçe yalnızca kuramsal tutumluluk değil, simülasyon düzeyinde deneysel yalıtım ilkesidir.

Gerçek alıma Poisson gürültüsü (R6-9) — Doğru sınıflanmış.

κ
u
κ 
u
​
  veriden önce kalibrasyon kuralıyla belirlendiği için Koşul 4 → Sınıf 3 (İdealleştirme Düzeltmesi) kapsamındadır.

Dış duyunun gürültü biçimi (R6-6 ve R12-2) — R6-6'daki gerekçe yanlış, R12-2 doğru.

R6-6'da Gauss bırakılması için "tutumluluk kuralı" gerekçe gösterilmiş; oysa bu bir Sınıf 4 durumu değildi. R12-2'de Gauss yaklaşımının varyans üzerinden amaçlanmayan bilgi sızdırması nedeniyle Poisson'a geçilmesi Koşul 1 → Sınıf 1 (Uygulama Hatası) kapsamında tamamen doğrudur.

Sıcaklık algısının 
λ
λ ile ölçeklenmesi (28 Kasım) — Doğru sınıflanmış.

Yeni parametre eklemeden mevcut 
λ
λ eksenini bütün duyulara uyguladığı için Koşul 4 → Sınıf 3 (İdealleştirme Düzeltmesi / tasarım seçimi) kapsamındadır.

Bölünme benzetimi (R11-1) — Doğru sınıflanmış.

Evrim motoruna dokunmadan yalnızca üremesiz standart sınamadaki enerji birikimi yapay etkisini giderdiği için Koşul 2 → Sınıf 2 (Ölçüm Aracı Düzeltmesi) kapsamındadır.

Ek Soru: 
Δ
F
ΔF'nin Tanımı
(i) mi, (ii) mi?

Ö17, evrimleşen bellek kullanımının (
M
zaman
M 
zaman
​
 ) 
Δ
F
ΔF ile sıralı artacağını öngörür. Eğer 
Δ
F
ΔF (i)'yi (ağın kuramsal olarak kodlayabileceği, örneğin çıkış ağırlığı 8000 olan elle yazılmış filtrelerin eriştiği en iyi değeri) ölçerse, 
Δ
F
ΔF ortamın/mimarinin kuramsal potansiyelini ölçer; evrimin mutasyon adımıyla (0,05) pratikte ulaşamayacağı stratejiler 
Δ
F
ΔF'yi yapay olarak şişirebilir.

(ii) ise (evrimin bu ortamda erişebileceği bellekli stratejinin değeri), evrimsel öngörüyle çok daha uyumludur—ancak evrimin kendisini kullanmadan (döngüselliğe düşmeden) yalnızca makul bir arama uzayıyla yaklaşıklanması şartıyla.

B durumu bu yanıta bağlı mı?

Evet, doğrudan bağlıdır. 
Δ
F
ΔF'nin tanımı (i) ise B durumu (ağırlık sınırı) yanlıştır, çünkü ölçmek istediğiniz kuramsal üst sınırı yapay olarak kesersiniz. Tanım (ii) ise B durumu meşru ve gerekli bir Sınıf 2 (Ölçüm Aracı Düzeltmesi) olur.

Bu tanım seçimi "yeni model yapısı" mıdır?

Hayır. 
Δ
F
ΔF, kuramın (zeka_modeli.md) ontolojik bir bileşeni değil, Ö17 öngörüsünü sınamak için kurulan deneysel işlemselleştirmenin (operationalization) bir parçasıdır. Dolayısıyla bu seçim Sınıf 2 (Ölçüm Aracı / İşlemselleştirme) düzeyindedir. Ancak veriden sonra (i)'den (ii)'ye geçmek sonuç odaklı uyarlama riski taşıdığı için, yukarıda B maddesinde belirtildiği gibi çift raporlama zorunludur.

Ölçüte Dair Açık Not (Uygulama Sırasında Görülen Eksiklik)
Ölçütü yukarıdaki durumlara değiştirmeden uygularken Koşul 2 (Ölçüm Aracı Düzeltmesi) ile Koşul 3(c) (Serbest Parametre) arasında küçük bir boşluk fark ettim: Mevcut ölçütte Koşul 2, Koşul 3'ten önce geldiği için, B durumunda olduğu gibi ölçüm aracına yeni bir serbest parametre (
c
c) ekleyen değişiklikler doğrudan Sınıf 2'ye düşüyor ve 3(c) denetiminden geçmiyor. İleride ölçüt güncellenirse, Koşul 2'ye şu şerhin eklenmesini öneririm: "Ölçüm aracı düzeltmesi yeni bir ayar parametresi (ör. 
c
c) getiriyorsa, bu parametre veriden bağımsız bir kuralla sabitlenmeli; veri sonrası ekleniyorsa duyarlılık analizi zorunlu olmalıdır."

Son adım. Önce bir düzeltme ve bir ek bilgi, sonra karşılaştırma.



Düzeltme: Mesaj 2'deki yanıtında gürültüsüz h'yi ve sınırsız ES'i "ön kayıtlı" oldukları için birincil saydın. Bu deney için henüz ön kayıt yok; ön kayıt, koşul seçiminden sonra yapılacak. Görülen ara sonuçlar yalnızca evrimden önceki ΔF ölçümüne aittir; bu ölçüm koşulları seçmek için kullanılıyor. Ö17'nin sınandığı evrim verisine kimse bakmadı.



Ek bilgi (D durumu için): Modeldeki hücre hafıza katmanları tablosu ve literatür (Huh ve Paulsson 2011; Lambert ve Kussell 2014; Kaufmann ve ark. 2007; Pleška ve ark. 2021), hücre içi durumun bölünmede sıfırlanmadığını, iki yavruya gürültülü olarak paylaştırıldığını gösteriyor. Hızlı bileşenlerin kalıcılığını bölünme değil kendi yıkım süreleri sınırlıyor. Yavaş ve deneyimle yazılan katman birkaç kuşak taşınıyor. Simülasyonda: h hızlı katmana, plastik girdi ağırlıkları Wl ise yavaş katmana karşılık geliyor. Evrim motorunda yavru, Wl'yi ebeveynden değil genomdan alıyor ve h = 0 ile başlıyor.



Proje içinde, seninkinden bağımsız olarak, aşağıdaki ölçüt önerilmişti. Bunu senin yanıtlarını görmeden önce yazdık.



Bir değişiklik aşağıdaki dördünü birden sağlıyorsa düzeltme, sağlamıyorsa yeni yapıdır:

Model ya da simülasyon belgelerinde zaten yazılı bir ilkeyi, uygulanmamış kaldığı bir yere uygular.
Yeni bir serbest parametre getirmez; parametre varsa var olan bir kalibrasyon kuralıyla belirlenir.
Yeni bir mekanizma eklemez, bir asimetriyi kaldırır.
Etkilediği verinin sonucunu görmeden kayda geçer.


Sorular:



Düzeltmeyle birlikte: A1 ve B'de birincil analiz önerin değişiyor mu? ΔF için (ii) tanımını Ö17'yle daha uyumlu bulduğun hâlde sınırsız ES'i birincil bırakman tutarlı mı? "İki biçimi de ölç" önerin yalnızca ΔF ölçümü için mi, yoksa evrim koşularının tamamı için mi geçerli (evrim düzeyinde hesap maliyeti iki katına çıkıyor)?
Ek bilgiyle D'yi kendi ölçütünle sınıfla: Wl'nin yavruya aktarılmaması, h'nin sıfırlanması ve bölünme benzetiminde durumun gürültüsüz %100 korunması ayrı ayrı hangi sınıfa giriyor?
Yukarıdaki ölçüt ile seninki nerede ayrışıyor? Ayrıştıkları her durumda (A1, A2, B, C, D ve geçmiş sınıflamalar) hangisi daha savunulabilir, neden?
Bu ölçütün zayıf noktaları neler? Özellikle 1. koşula (yazılı bir ilkeyi geniş yorumlayarak her şeyi "düzeltme" yapmak mümkün mü?), 3. koşula ("asimetri kaldırma" ile "mekanizma ekleme" her zaman ayrılabilir mi?) ve 4. koşula (sonucu kısmen görmüş araştırmacılar için yeterli mi?) bak. Senin ölçütünde Sınıf 3'ün artık sınıf olarak tanımlanması (3. koşulun şıklarına uymayan her şey) aynı türden bir genişleme riski taşıyor mu?
Kayda geçirilecek son ölçüt için önerin nedir: seninki, bizimki, ya da ikisinin birleşimi? Son hâlini numaralı koşullar olarak yaz. Mesaj 2'nin sonunda önerdiğin şerhi (ölçüm aracına yeni parametre) de dahil et.


Türkçe yanıt ver.

1. Düzeltmeyle birlikte A1, B ve hesap maliyeti
A1 ve B'de birincil analiz önerisi değişir. Mesaj 2'de statükoyu (gürültüsüz 
h
h ve sınırsız ES) birincil bırakmamın tek nedeni, deneyin zaten ön kayıtlı olduğunu varsaymamdı. Ön kayıt henüz yapılmadığına ve Ö17'yi sınayan evrim verisine kimse bakmadığına göre, birincil analiz olarak kuramsal ve deneysel mantığa en uygun biçim seçilip ön kayda alınabilir.

Tutarlılık (B durumu): Evet, önceki yanıtta (ii) tanımını daha uyumlu bulup sınırsız ES'i birincil bırakmam yalnızca o yanlış ön kayıt varsayımından kaynaklanıyordu. Düzeltmeyle birlikte, sınırlı ES (
∣
θ
∣
≤
c
∣θ∣≤c) birincil analiz olarak ön kayda alınabilir; sınırsız ES ise duyarlılık kontrolü olarak raporlanır. Ancak 
c
c sınırının 
Δ
F
ΔF sonuçları görüldükten sonra belirlendiği şeffafça kayda geçmelidir.

A1 durumu: Evrim verisi görülmediği için gürültülü 
h
h birincil analiz olarak seçilebilir; ancak karar 
Δ
F
ΔF sonuçları görüldükten sonra verildiği için "koşul seçimi (pilot) sonrası karar" olarak damgalanmalıdır.

İki biçimi ölçme ve hesap maliyeti:

B için: Evrim motoruna dokunmadığından çift ölçüm yalnızca 
Δ
F
ΔF düzeyindedir; evrim koşularının maliyetini artırmaz.

A1 için: Evrim motorunu değiştirdiği için tüm evrim koşularını ikiye katlamak gerekmez. Önce her iki biçim (gürültülü ve gürültüsüz 
h
h) yalnızca 
Δ
F
ΔF düzeyinde ölçülür. Eğer koşulların 
Δ
F
ΔF sıralaması değişmiyorsa evrimde yalnızca birincil biçim koşulur. Eğer 
Δ
F
ΔF sıralaması değişiyorsa, evrim düzeyinde ikinci biçim yalnızca sıralamanın değiştiği kritik koşullarda (hedefli duyarlılık kontrolü olarak) koşulur.

2. Ek bilgiyle D durumunun sınıflanması
Üç parça birbirinden ayrı sınıflara girer:

W
l
W 
l
​
 'nin yavruya aktarılmaması (genomdan alınması) — Sınıf 1 (Uygulama Hatası): Modelin D kuralında "Öğrenen ve üreyen birim aynıysa öğrenilen durum da aktarılır" açıkça yazılıdır. 
W
l
W 
l
​
  doğrudan deneyimle yazılan yavaş öğrenme katmanıdır. Evrim motorunun bunu aktarmaması, yazılı kuramsal belirtimden doğrudan sapmadır (Koşul 1).   
zeka_modeli_deney_ozeti.md

h
h'nin sıfırlanması (h = 0.0) — Sınıf 3 (İdealleştirme Düzeltmesi): 
h
h hızlı biyokimyasal durumdur; kalıcılığını bölünme değil kendi yıkım süresi (
τ
τ) sınırlar. Sıfırlamak yerine ebeveynden aktarmak veya gürültülü paylaştırmak, var olan bir kanalın gerçekdışı idealleştirmesini gidermektir (Koşul 4).

Bölünme benzetiminde durumun gürültüsüz %100 korunması — Sınıf 2 (Ölçüm Aracı Düzeltmesi): Evrim motoru ile standart sınama (bölünme benzetimi) arasında açık bir tutarsızlık yaratır. Evrim motorunda 
W
l
W 
l
​
  ve 
h
h için hangi kural seçilirse seçilsin, bölünme benzetiminin ona birebir uydurulması ölçüm aracının düzeltilmesidir (Koşul 2).

3. İki ölçütün karşılaştırılması
Temel yapısal fark şudur: Proje ölçütü ikili (Düzeltme / Yeni Yapı) ve dört koşulun tamamını (VE bağlacıyla) arıyor; ayrıca epistemik niteliği (neyin ne olduğu) ile usul zamanlamasını (veriden önce/sonra) tek pakette birleştiriyor. Benim ölçütüm dört sınıflı ve epistemik sınıflama ile usul güvencesini ayırıyor.

Ayrışma noktaları:

A1: Proje ölçütü 4. koşuldan (
Δ
F
ΔF görüldüğü için) ve muhtemelen 1. koşuldan (
λ
λ duyu için yazılıydı) dolayı Yeni Yapı der. Benim ölçütüm Sınıf 3 (İdealleştirme Düzeltmesi) der ve usul güvencesini ayrı işletir. Benimki daha savunulabilir: Bir değişikliğin veriden sonra önerilmesi onu ontolojik olarak "yeni model yapısı" yapmaz; "veri sonrası düzeltme" yapar.

B (Ağırlık sınırı): Proje ölçütü 1, 2, 3 ve 4. koşulların neredeyse tamamından eler ve Yeni Yapı der. Benim ölçütüm Sınıf 2 (Ölçüm Aracı Düzeltmesi) der. Benimki daha savunulabilir: Evrim motoruna dokunmayan, yalnızca 
Δ
F
ΔF eniyileyicisinin arama uzayını sınırlayan bir kararı "modele yeni yapı" saymak kategori hatasıdır.

A2 ve C: İki ölçüt de Yeni Yapı der; ayrışma yok.

D: 
W
l
W 
l
​
 'nin aktarılması için ikisi de düzeltme/hata yönünde uyuşur. Ancak 
h
h'nin gürültülü paylaştırılması söz konusu olduğunda proje ölçütü 2. veya 3. koşuldan Yeni Yapı diyebilir; benimki Sınıf 3 der.

Geçmiş sınıflamalar (1–5): 1 (sıcaklık hızları) ve 3'te (R12-2) iki ölçüt uyuşur. Ancak 5 numaralı bölünme benzetimi (R11-1) proje ölçütünün 3. koşuluna ("yeni mekanizma eklemez") takılıp Yeni Yapı sayılma riski taşır; benim ölçütümde net biçimde Sınıf 2 (Ölçüm Aracı Düzeltmesi)'dir. Aynı şekilde 2 numaralı Poisson alım (R6-9) proje ölçütünün 1. ve 3. koşullarında zorlanırken, benim ölçütümde net Sınıf 3'tür.

4. Zayıf noktalar ve genişleme riski
Proje ölçütünün zayıf noktaları:

1. Koşul (Yazılı ilke): Aşırı geniş yoruma açıktır. Belgede "biyolojik gerçekçilik" veya "fiziksel tutarlılık" gibi genel bir cümle varsa neredeyse her eklenti "yazılı ilkeyi uygulama" olarak meşrulaştırılabilir. Tersine, belgede önceden ilke olarak yazmayan meşru bir ölçüm aracı düzeltmesi (ör. B veya R11-1) haksız yere Yeni Yapı sayılır.

3. Koşul ("Asimetri kaldırma" vs. "Mekanizma ekleme"): Bu ikisi keskin biçimde ayrılamaz. Çoğu asimetriyi kaldırmak için kodda yeni bir mekanizma yazmak gerekir (ör. iç duruma gürültü eklemek veya bölünme benzetimi kurmak). Ayrıca neyin "asimetri" olduğu özneldir.

4. Koşul (Sonucu görmeden kayıt): Usul kuralını sınıflama ölçütünün içine gömmüştür. Ara sonuçları (ör. 
Δ
F
ΔF pilotunu) görmüş araştırmacılar için bu koşul sistemi kilitler: Pilot görüldükten sonra bulunan gerçek bir kod hatası veya ölçüm kusuru bile 4. koşulu sağlamadığı için "yeni yapı" damgası yer.

Benim ölçütümdeki Sınıf 3'ün genişleme riski:

Evet, bu risk gerçektir. Sınıf 3'ü "Koşul 3'ün şıklarına uymayan her şey" biçiminde artık (residual) sınıf olarak tanımlamak, yeni kapasite veya serbest parametre getirmeyen ama modelin davranışını sessizce değiştiren tasarım eklemelerine kapı aralayabilir.

Çözüm: Sınıf 3 artık sınıf olmaktan çıkarılmalı; pozitif bir koşulla (yalnızca mevcut bir kanalın/mekanizmanın fiziksel veya sayısal idealleştirmesini giderme) sınırlandırılmalı ve bu pozitif koşulu sağlamayan her şey varsayılan olarak Sınıf 4 (Yeni Yapı) sayılmalıdır.

5. Kayda geçirilecek son ölçüt önerisi (Birleşim)
En sağlam yapı, benim dört sınıflı epistemik çerçevemin (neyin ne olduğu), proje ölçütünün pozitif gerekçelendirme disipliniyle ve ayrı bir usul/zamanlama katmanıyla birleştirilmesidir.

Bölüm A: Epistemik Sınıflama (Sırasıyla uygulanır; ilk sağlanan koşul sınıfı belirler)
Sınıf 1 — Uygulama Hatası (Doğrulama):
Değişiklik, model veya simülasyon belgelerinde önceden yazılı bir matematiksel/kavramsal belirtimden sapan kodu, fiziksel korunum ihlalini veya sayısal yaklaşımın amaçlanmayan bilgi sızıntısını giderir.

Sınıf 2 — Ölçüm Aracı Düzeltmesi:
Değişiklik, evrim motorunun, ajanın ve ortamın dinamiklerine hiç dokunmadan yalnızca gözlem, değerlendirme veya standart sınama düzeneğindeki bir yapay etkiyi ya da tutarsızlığı giderir.

Parametre şerhi: Ölçüm aracı düzeltmesi yeni bir ayar parametresi (ör. 
c
c) getiriyorsa, bu parametre veriden bağımsız bir kuralla sabitlenmeli; ilgili ara sonuçlar görüldükten sonra ekleniyorsa duyarlılık analizi zorunlu olmalıdır.

Sınıf 4 — Modele Yeni Yapı (Önce elenir):
Değişiklik aşağıdakilerden en az birini yapar:

(a) Kuramın kurallarına veya ajanın işlevsel kapasitelerine yeni bir bileşen (yeni bellek türü, duyu/eylem kanalı, bedel veya ödül mekanizması) ekler.

(b) Ortama, sınanan öngörünün sorusundan bağımsız ikinci bir seçilim görevi ekler (Deneysel Yalıtım ihlali).

(c) Kuramdan, fiziksel sabitlerden veya veriden bağımsız bir kalibrasyon kuralından türetilemeyen yeni bir serbest parametre getirir.

Sınıf 3 — İdealleştirme Düzeltmesi (Pozitif koşul; artık sınıf değil):
Yukarıdaki 1, 2 ve 3. koşulları sağlamayan değişiklik, sistemde zaten var olan bir kanalın veya mekanizmanın gerçekdışı bir fiziksel/sayısal idealleştirmesini (ör. gürültüsüz aktarım, sonsuz hassasiyet) giderir ve bunu belgede tanımlı bir kalibrasyon/ölçekleme kuralıyla yapar.

Varsayılan Kural:
Yukarıdaki dört sınıfa da açıkça girmeyen her değişiklik varsayılan olarak Sınıf 4 (Modele Yeni Yapı) sayılır (ya da belirsizlik sürüyorsa kör hakemliğe gider).

Bölüm B: Usul ve Zamanlama Kuralları (Sınıftan bağımsız olarak uygulanır)
Sınıf 1: Her zaman düzeltilir, değişiklik günlüğüne işlenir.

Sınıf 4: Tutumluluk kuralının üç şartına (ön kayıtlı öngörü tutmadığında + yeni sınanabilir öngörü + sınamadan önce kayıt) sıkı biçimde tabidir.

Sınıf 2 ve Sınıf 3:

İlgili veri görülmeden önce: Red team incelemesi ve gerekçeli kayıtla uygulanır.

Pilot / ara sonuçlar görüldükten sonra (ön kayıt öncesi): "Pilot sonrası karar" olarak damgalanır; sınanan bağımsız değişkenle doğrudan etkileşiyorsa veya yeni bir kalibrasyon/sınır parametresi içeriyorsa, eski ve yeni biçim en azından 
Δ
F
ΔF düzeyinde (sıralama değişiyorsa kritik koşullarda evrim düzeyinde) birlikte raporlanır.

Sınanan nihai veri (evrim verisi) görüldükten sonra: "Veri sonrası (post-hoc) karar" olarak damgalanır; ön kayıtlı biçim birincil analiz olarak korunur, yeni biçim yalnızca duyarlılık analizi olarak sunulur.





