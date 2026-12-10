# Ö6 Deney Tasarımı: Yapay Yaşamda Zekânın Kendiliğinden Ortaya Çıkışı

**Durum:** Taslak ve önceden kayıt. 17 Kasım 2026'da (ortam, işbirliği ve boyut bölümleri 18 Kasım 2026'da), simülasyon kodu yazılmadan ve çalıştırılmadan önce yazıldı. Öngörüler, ölçütler ve çürütücü sonuçlar bu tarihten sonra yalnızca gerekçesi yazılarak ve eski hâli korunarak değiştirilebilir.

**Son birleştirme (28 Kasım 2026):** o6_deney_tasarimi_ek_24_18.md'deki bölümler (§21.1 notları ve sonucu, §24.18–§24.22) bu belgeye işlendi; ek dosya artık kullanılmaz.

**Bağlı olduğu belge:** zeka_modeli.md, 9. bölüm (Ö6) ve 1.3 (zekânın olmazsa olmazları, düzey 1 ve düzey 2).

---

## 1. Soru

Zekânın kendiliğinden ortaya çıkış koşulları (Ortam, A, D, B; ölçek için C) bir simülasyonda karşılandığında, işlevsel koşullar (İ1 bellek, İ2 hata ölçütü, İ3 hataya göre güncelleme, İ4 genelleme) dışarıdan tasarlanmadan ortaya çıkar mı? B'nin (bilgi kazanımının içsel ödülü) bu süreçteki katkısı nedir?

Merdiven doğrusal değil kısmi bir sıra olduğu için (zeka_modeli.md, 1.3) dört ayrı kademe tasarlandı. Her kademe kendi başına bir deneydir; bir üst kademe, alttakinin altyapısını kullanır ama sonucunu varsaymaz.

---

## 2. Önceki çalışmalar ve bu tasarımın yeri

| Çalışma | Ne gösterdi | Bu tasarım için anlamı |
|---|---|---|
| Pontes ve arkadaşları (2020), Avida | Öğrenmeyen bir atadan ilişkisel öğrenme evrimleşti. İki tür çevre örüntüsü gerekti: kuşaklar boyunca sabit örüntüler (önce refleks yapı taşları evrimleşiyor) ve yalnızca bir yaşam içinde sabit kalan örüntüler (öğrenmeyi seçiyor). Öğrenme soyların yaklaşık %2–7'sinde evrimleşti. Davranışla birlikte örtük bir "içsel değer sistemi" de evrimleşti ve öğrenmeye pekiştirme sağladı | En yakın öncül. En önemli çıkarımı: içsel değer dışarıdan eklenmeden de evrimleşebiliyor. Bu tasarımda B'nin evrimleşebildiği ayrı bir koşul (Koşul E) bu yüzden var. Sonuç, B'nin modeldeki statüsünü (kural mı, türetilmiş ilke mi) belirleyebilir |
| Todd ve Miller (1991) | Gürültülü işaretlerle besin seçme görevinde, genetik olarak seçilebilir Hebb plastisitesiyle ilişkisel öğrenmenin evrimi | İşaret güvenilirliğinin öğrenmenin evrimine etkisi; ayrıntılı sonuç bu oturumda doğrulanmadı |
| Soltoggio, Stanley ve Risi (2018), evrimleşmiş plastik ağlar derlemesi | Plastisite kurallarının ve nöromodülasyonun evrimle bulunabildiği | Kontrolcü mimarisi: evrimleşebilir, nöromodülasyonlu plastisite |
| Moreno ve Ofria (2021), DISHTINY; Willensdorfer (2007); Cope (2023) | Dijital çok hücrelilikte üreme iş bölümü, akraba içinde kaynak paylaşımı; organizma büyüklüğünün özelleşmiş hücreleri kolaylaştırması | Kademe 3 ve 4'ün çok hücreli altyapısı |
| Burda ve arkadaşları (2019); Oudeyer (2007); öğrenme ilerlemesini izleme (2025) | Tahmin hatasıyla ödüllendirilen ajanlar öğrenilemez gürültüye takılıyor ("gürültülü televizyon" sorunu); öğrenme ilerlemesiyle ödüllendirilenler takılmıyor | B'nin biçimi: öğrenme ilerlemesi. Kontrol koşulu: ham tahmin hatası |
| JaxLife (2024) | Açık uçluluğun önündeki engellerden biri ortamın yeterince zengin olmaması | Ortam rejimleri ızgarası; olumsuz sonucun yorumunda dikkat |

---

## 3. Ortak altyapı (bir kez kurulur)

Bütün kademeler aynı çekirdeği kullanır; yeni kademe yalnızca modül ekler. Böylece hiçbir iş yeniden yapılmaz.

**Dünya (Ortam):** İki boyutlu ızgara (başlangıç 128 × 128). Her adımda dünyaya sabit ve sonlu miktarda enerji girer (besin kaynakları). Enerji birimler arasında paylaşılır; toplam sınırlıdır.

**Birim (A):** Her birimin bir enerji deposu vardır. Her adımda bakım maliyeti öder; enerjisi sıfıra inerse ölür. Var olmak sürekli faaliyete bağlıdır. Birimin sınırı birimin kendisidir.

**Genom (D):** Birimin içinde taşınan bir parametre vektörü: kontrolcü ağırlıkları, plastisite kuralı katsayıları, iç durumların zaman sabitleri ve (Koşul E'de) B'nin parametreleri. Bölünmede küçük rastgele değişikliklerle (mutasyon) kopyalanır. Üreme eşeysizdir. Bir birim yalnızca kendi genomunu taşır (D'nin "bilgi, ürettiği sonuçlarla aynı sınırda" şartı).

**Kontrolcü:** Küçük tekrarlayan bir ağ. Ağırlıklar doğumda genomdan gelir; yaşam boyunca evrimleşebilir bir plastisite kuralıyla değişebilir (Hebb türü, bir nöromodülasyon sinyaliyle ölçeklenen). Plastisite oranı sıfırdan başlar; yaşam içi öğrenme ancak evrimle açılırsa var olur.

**B modülü:** Birimin küçük bir iç tahmin modeli vardır: bir sonraki duyu girdisini tahmin eder. Öğrenme ilerlemesi, son zaman penceresindeki tahmin hatasının azalmasıdır. Bu sinyal iki yere gider: plastisitenin nöromodülasyon girdisi ve eylem seçimine eklenen içsel ödül. B'nin enerji maliyeti vardır; bedava olsaydı B koşulu yalnızca ek kapasite sağlamış olurdu.

**Gürültü bölgesi:** Dünyanın bir kesiminde öngörülemez ama yararsız uyaranlar üreten bir alan ("gürültülü televizyon"). Ham tahmin hatasıyla ödüllendirilen birimleri tuzağa düşürmesi beklenir.

**Ortam rejimleri (T12 ızgarası):** Her koşul şu ızgarada çalıştırılır:

| Değişken | Değerler |
|---|---|
| Çevre değişim süresi / kuşak süresi | 0,1 · 1 · 10 · 100 |
| İşaret güvenilirliği (işaretin sonucu doğru göstermesi) | %50 · %70 · %90 · %100 |

Pontes'teki iki örüntü türü ayrı ayrı bulunur: kuşaklar boyunca sabit kalan bir yapı (refleks yapı taşları için) ve yalnızca bir yaşam içinde sabit kalan işaret–sonuç eşlemeleri (öğrenme için).

**Kayıt:** Belirli aralıklarla genomlar, soy ağacı ve davranış örnekleri kaydedilir. Her çalıştırmanın rastgele sayı tohumu kayıtlıdır; sonuçlar yeniden üretilebilir.

---

## 3a. Ortam modülü (18 Kasım 2026'da eklendi, veriden önce)

Ortamı gerçeğe benzetmek amaç değildir; her etken bir öngörüyü sınadığı için eklendi. Her etken ayarlanabilir bir parametredir. **Ana deneyde açık ve sabit:** güneş evresi, hava dalgalanması, kaynak tükenmesi ve atık, avlanma, işbirliği modülü. **Yalnızca kendi alt deneyinde değiştirilen:** mevsim, derinlik etkileri, akıntı, nadir felaketler. Varsayılan değerler ve alt deney aralıkları kod yazılırken bu belgeye sayısal olarak işlenecek ve ilk çalıştırmadan önce kilitlenecek; bir sonuç çıkmadığında sonradan "akıntı fazlaydı" gibi açıklamaların önünü kesmek için.

| Etken | Tanım | Neye dokunur |
|---|---|---|
| Güneş evresi | Tek bir döngüsel değişken hem ışığı hem temel sıcaklığı belirler. Sıcaklık ışığı bir gecikmeyle izler (öğleden sonra en sıcak) | Biyolojik saat (soy düzeyinde iç model), bireysel önceden tahmin; ışık sıcaklığın doğal işareti olur, yapay işaret gerekmez |
| Hava dalgalanması | Temel sıcaklığa eklenen, ardışıklığı ayarlanabilen rastgele sapma. Güçlendikçe ışığın sıcaklığı haber verme güvenilirliği düşer | Öngörülebilirlik ekseni (Botero, T12); işaret güvenilirliği yapay değil fiziksel olur. Rastgele zehir darbelerinin yerini alır |
| Mevsim | Birkaç kuşağı kapsayan uzun döngü; güneş evresinin genliğini ve ortalamasını değiştirir | Gelişim kalibrasyonu (T10) |
| Derinlik | Izgaranın dikey ekseni; ışık ve sıcaklık derinlikle azalır | Günlük dikey göç; yüzeye tutunan ve hareketli yaşam biçimleri |
| Kaynak ve atık | Besin tüketilince azalır, yavaş yenilenir; metabolizma atık üretir, atık yayılır, yavaş bozunur ve zararlıdır | Niş inşası (T3'ün ekolojik öncülü), yer belleği (İ1), ortak malın trajedisi (C), yoğunluk etkileri |
| Akıntı | İki ayrı parametre: yer değiştirme (birimleri taşır) ve uygunluktan bağımsız ölüm (ortam dışına atılma) | Yaşam süresi ve öğrenmenin getirisi (T12); akrabaların bir arada kalması (C) |
| Avlanma | Birimler başka birimleri yiyebilir; yeme yeteneği evrimleşebilir | Kendi kendine yenilenen değişim (Kızıl Kraliçe); açık uçluluk |
| Enerji yolları (18 Kasım 2026'da eklendi) | Besin artık ortamın kendiliğinden ürettiği bir kaynak değil. Üç evrimleşebilir yol var: ışıkla üretim (gece ve derinde yok, hava bulutluluğu etkiler), kimyasal üretim (dipteki ya da yerel kaynaklardan, kesintisiz ama yerel) ve organik madde tüketme (ölülerden kalan madde ve az miktarda cansız üretim). Yollar arasında denge vardır: üretim donanımı bakım maliyeti ekler, ışık donanımı hareketi pahalılaştırır. Başlangıç atası kimyasal üreticidir (LUCA'ya dair yaygın görüş) | Besin zincirinin (üretici, tüketici, avcı) dayatılmadan ayrışması; enerji kaynağının öngörülebilirliği (T12) |
| Nadir felaketler | Seyrek ve şiddetli olaylar (ani soğuk dalgası) | Risk dağıtma; boşalan nişlerin dolması. Öncelik düşük |

## 3b. İşbirliği ve kolonileşme modülü

Avlanma kadar işbirliği de mümkün olmalı; aksi hâlde C dışarıdan dayatılmış olur.

| Mekanizma | Tanım | Biyolojik karşılık |
|---|---|---|
| Ortak mal | Birim, çevresindeki herkese yarayan bir madde salgılayabilir (besini dışarıda sindiren enzim); salgılamanın enerji bedeli vardır | Mayada sükroz yıkımı (Gore 2009), bakteride demir toplayan moleküller |
| Hücreler arası sinyal | Birimler yayılan bir sinyal molekülü salgılayıp algılayabilir | Çoğunluk algılama |
| Yapışma | Bölünmeden sonra ayrılmama ya da komşuya tutunma; evrimleşebilir | Biyofilm, kar tanesi maya |
| Birleşme | Bir birimin ötekini içine alması (Kademe 2'deki modül) | Endosimbiyoz |

**Kademe 3 ve 4 için iki varyant:** (a) Beden dayatılmış: çok hücreli gövde başlangıçta verilir; hızlı ve kontrollü. (b) Beden kendiliğinden: Kademe 2'nin yapışan kolonilerinden çok hücrelilik evrimleşmeye bırakılır; gerçek "kendiliğinden ortaya çıkış" sınaması budur, ama pahalı ve düşük olasılıklıdır. Önce (a), sonra (b) çalıştırılır; (b)'de ortaya çıkan bedenler (a)'dakilerle karşılaştırılır.

## 3c. Boyut

Motor boyuttan bağımsız yazılır (aynı kod 2 ya da 3 boyutta çalışır). Kaba hesap: 128 × 128 iki boyutlu ızgara yaklaşık 16 bin hücre; 128 × 128 × 32 üç boyutlu dilim yaklaşık 520 bin (32 kat); tam 128³ yaklaşık 2,1 milyon (128 kat). Yayılan alanlar (besin, atık, sinyal) GPU'da bu ölçeklerde ucuzdur; asıl maliyet birimlerin komşularını bulmasıdır ve birim sayısıyla artar, boyutla daha az.

| Aşama | Boyut | Gerekçe |
|---|---|---|
| Hata ayıklama ve Kademe 1–2 ön denemesi | 2 boyut | Hızlı yineleme |
| Kademe 1–2 ana deney | İnce üç boyutlu dilim (128 × 128 × 32; 18 Kasım 2026'da 16'dan 32'ye çıkarıldı) | Derinlik, batma ve dikey göç; maliyet kabul edilebilir |
| Kademe 3–4 | İnce dilim; beden biçimi gerektirirse tam 3 boyut | Yapışma geometrisi ve çok hücreli biçim üç boyutta farklıdır (kar tanesi maya) |

Hesap: Kademe 1–2 Colab işlemcisinde ya da kişisel bilgisayarda; üç boyutlu dilim ve Kademe 3–4 Colab GPU'sunda (JAX). Uzun çalıştırmalar ara kayıtla bölünür; Colab kesilirse kaldığı yerden devam eder.

## 3d. Ortam ve işbirliği öngörüleri

| No | Öngörü | Çürütücü sonuç |
|---|---|---|
| O1 | Gün döngüsü kuşak süresine göre kısaysa ve sabitse biyolojik saat genomda sabitlenir; döngünün süresi kuşaklar arasında değişiyorsa saat bireysel olarak ayarlanır (T12) | Saatin türünün döngünün kararlılığıyla ilişkisiz çıkması |
| O2 | Işık–sıcaklık gecikmesi olan ortamda ışığa bakarak sıcaklığa önceden hazırlanma evrimleşir; hava dalgalanması güçlendikçe bu hazırlanma zayıflar | Hazırlanmanın dalgalanma gücünden bağımsız kalması |
| O3 | Hava dalgalanmasının ardışıklığı arttıkça risk dağıtmadan bireysel esnekliğe (T11a) geçilir | Strateji türünün ardışıklıkla ilişkisiz çıkması |
| O4 | Uygunluktan bağımsız ölüm arttıkça yaşam içi öğrenme daha seyrek evrimleşir (öğrenme kendini amorti edemez) | Öğrenme sıklığının ölüm oranından bağımsız çıkması |
| O5 | Güçlü yer değiştirme (akıntı) ortak mal salgılamayı ve çok hücreliliği geciktirir; yüzeye tutunma bu etkiyi azaltır | Akıntının işbirliğine etkisiz çıkması |
| O6 | Avcı olan ortamlarda yaşam içi öğrenme avcısız ortamlara göre daha sık evrimleşir | Fark olmaması |
| O7 | Atık yavaş bozunuyorsa yer değiştirme ve yer belleği daha güçlü seçilir | Bozunma hızının davranışa etkisiz çıkması |
| O8 | Mevsim uzunluğu kuşak süresine yaklaştığında doğumdaki koşullara göre kalıcı ayar (T10) evrimleşir; çok uzun mevsimde genetik sabitleme, çok kısada bireysel esneklik | Gelişimsel ayarın mevsim uzunluğundan bağımsız çıkması |
| O9 | Derinlik, avcı ve gün döngüsü birlikte varsa günlük dikey göç evrimleşir; avcı kaldırılınca göç zayıflar | Göçün avcıdan bağımsız sürmesi |
| C1 | Ortak mal salgılama yalnızca yer değiştirmenin düşük olduğu (akrabaların bir arada kaldığı) ortamlarda kararlı kalır; karışma arttıkça salgılamayan hileciler yayılır | Salgılamanın karışmadan bağımsız kararlı kalması |
| C2 | Avcı baskısı, bölünmeden sonra ayrılmayan kolonilerin evrimini hızlandırır (büyük koloni yenmesi zor) | Avcının koloni oluşumuna etkisiz çıkması |
| C3 | Kendiliğinden çok hücreliliğe geçen soylarda üreme ve beden hücresi ayrımı koloni büyüdükçe artar | Ayrımın koloni büyüklüğünden bağımsız çıkması |
| C4 | Hücreler arası sinyal ortak mal salgılamayla birlikte evrimleşir; ardından sinyali kullanıp salgılamayan hileciler ortaya çıkar | Sinyal ile ortak mal arasında ilişki olmaması |
| O10 | Işıkla üreten soylarda biyolojik saat ve önceden hazırlanma (ışık gelmeden uyanma), kimyasal enerjiyle üreten soylara göre daha güçlü evrimleşir | Saatin ve önceden hazırlanmanın enerji yolundan bağımsız çıkması |
| O11 | Üretici, tüketici ve avcı biçimleri tek bir genelci atadan kendiliğinden ayrışır (besin zinciri dayatılmadan) | Popülasyonun tek bir beslenme biçiminde kalması |

---

## 4. Koşullar (her kademede aynı)

| Koşul | Tanım | Neyi sınar |
|---|---|---|
| **0 – B yok** | B modülü vardır ve enerji harcar, ama çıkışı hiçbir yere bağlı değildir | Temel çizgi; kapasite eşit tutulur |
| **İ – Öğrenme ilerlemesi** | B modelde tanımlandığı gibi | Modelin öngörüsü |
| **H – Ham tahmin hatası** | B'nin yerine tahmin hatasının kendisi ödül olur | Gürültülü televizyon kontrolü; B'nin biçiminin önemi |
| **E – Evrimleşebilir B** | B'nin ağırlığı ve biçimi genomda; sıfırdan başlar | Pontes'e yanıt: içsel değer kendiliğinden evrimleşir mi, evrimleşirse hangi biçimi alır |
| **S – D sınırdan ayrı** | Genomlar birimlerin içinde değil, ortak bir havuzda: birim bölünürken havuzdan rastgele genom alır ve yaşayan birimlerin genomları her 10 adımda bir aralarında rastgele karıştırılır (18 Kasım 2026'da eklendi; ilk ön denemede yalnızca doğumda havuzdan alma, hayatta kalma seçilimini koparmıyordu) | A–D bağlanma şartı; parazit sorunu |

Her koşul × ortam rejimi için en az 10 bağımsız çalıştırma yapılır. Her kademede iki ölçek (küçük ve büyük popülasyon) denenir; olumsuz bir sonucun ölçek yetersizliğinden kaynaklanıp kaynaklanmadığını ayırmak için.

---

## 5. Ölçüm

Ölçümler, evrimin belirli anlarında popülasyondan alınan bireylerin dondurulmuş kopyaları üzerinde, ayrı bir test ortamında yapılır. Puanlama otomatiktir ve bireyin hangi koşuldan geldiği bilinmeden yapılır.

**Seçilim ile sürüklenmenin ayrımı (18 Kasım 2026'da eklendi):** Genomda davranışa hiçbir etkisi olmayan bir nötr gen vardır. Herhangi bir genin değişimi, ancak nötr genin aynı dönemdeki değişiminden anlamlı biçimde farklıysa seçilim olarak yorumlanır. İlk ön denemede plastisitedeki artış sürüklenmeden ayırt edilemedi.

**İşlevsel koşullar:**

| Koşul | Test | Gösterilmiş sayılması için |
|---|---|---|
| İ1 bellek | İç durum her adımda sıfırlanır | Başarı anlamlı biçimde düşmeli |
| İ2 hata ölçütü | Nöromodülasyon sinyali ile sonuç arasındaki ilişki | Sinyal, beklenen ile gerçekleşen arasındaki farkı izlemeli (Koşul E'de asıl ölçüm) |
| İ3 hataya göre güncelleme | Yeni bir işaret–sonuç eşlemesinde ilk ve son denemeler karşılaştırılır; aynı test plastisite dondurularak tekrarlanır | Yaşam içinde iyileşme olmalı ve plastisite dondurulunca kaybolmalı |
| İ4 genelleme | Eğitimde görülmemiş bir ortam türevine aktarım | Yeni türevde, rastgele başlayan bir bireyden daha hızlı öğrenme |

**Aşama bataryası:**

| Aşama | Test | Kontrol |
|---|---|---|
| 2 – alışma | Tekrarlanan zararsız uyarana tepkinin azalması; uyarana özgüllük, kendiliğinden geri dönüş, yeniden alışmada hızlanma (Thompson ve Spencer ölçütleri) | Farklı uyaranla tepkinin geri gelmesi (yorgunluğu ayırmak için) |
| 3 – ilişkisel öğrenme | Nötr işaret ile sonucun eşleştirilmesi | **Eşleştirilmemiş kontrol** (aynı sayıda işaret ve sonuç, farklı zamanlarda); yalnız işaret kontrolü. Engelleme testi (Kamin): önceden öğrenilmiş işaret, yeni işaretin öğrenilmesini engellemeli |
| 4 – iç model | Gizli öğrenme (ödülsüz keşiften sonra hızlı öğrenme); değer düşürme; dolambaç | Keşif yapılmamış bireyler; ödül değişimine duyarsız bireyler |

Eşleştirilmemiş kontrol, bezelye çalışmalarında eksik olduğu için bu tasarımda bütün ilişkisel öğrenme testlerinde zorunludur.

---

## 6. Kademeler

### Kademe 1: Basit tek hücreli (bakteri benzeri)

**Neyi sınar:** 1. aşamadan 2. aşamaya geçiş.

**Beden ve davranış:** Tek noktalı birim. Duyular: bulunduğu yerdeki besin ve zehir derişimi (değişimi değil; değişimi hesaplamayı kendisi evrimleştirmeli). Eylemler: düz git ya da rastgele yön değiştir (kemotaksisteki koşma ve yuvarlanma). İç durum: 2–4 değişken; zaman sabitleri genomda.

**Ortam:** Besin gradyanları; ortam modülündeki güneş evresi ve hava dalgalanması (3a). Hava dalgalanmasının ardışıklığı bir rejimde düşük (öngörülemez), başka bir rejimde yüksek (öngörülebilir). Önceki tasarımdaki rastgele zehir darbeleri bununla değiştirildi. Birim isterse "uyku" durumuna geçebilir (enerji harcaması azalır, zehre dayanıklı olur, beslenemez).

**Öngörüler:**

| No | Öngörü | Çürütücü sonuç |
|---|---|---|
| K1-a | Geçmişle karşılaştırma yapan kemotaksis benzeri davranış B'den bağımsız evrimleşir (B'nin öncülü olduğu için) | Yalnızca B açık koşullarda ortaya çıkması |
| K1-b | Öngörülemez zehir rejiminde, özdeş bireylerin bir kısmının rastgele uyuduğu risk dağıtma evrimleşir; işaretli rejimde uyku işarete bağlanır (T12) | Strateji türünün rejimle ilişkisiz çıkması |
| K1-c | Koşul S'de (genom ortak havuzda) katkı yapmadan yararlanan genomlar yayılır ve popülasyon çöker ya da 1. aşamada kalır | Koşul S'nin diğer koşullardan farksız çıkması |

**Hesap:** Python (NumPy), Colab işlemcisi yeterli. Yaklaşık 1000 birim, 10⁵–10⁶ adım; dakikalar ile birkaç saat.

---

### Kademe 2: Tek hücreli ökaryot (Stentor, Physarum, amip benzeri)

**Neyi sınar:** 2. aşama (alışma) ve 3. aşamanın (ilişkisel öğrenme) tek birimde ortaya çıkıp çıkmadığı.

**Ek modüller:** Daha büyük iç ağ (10–30 düğüm); evrimleşebilir plastisite; maliyeti artan eylem hiyerarşisi (Stentor'daki eğilme, sil yönünü ters çevirme, büzülme, kopma). İsteğe bağlı C modülü: iki birim birleşebilir (biri ötekini içine alır; enerji ortak, genomlar ayrı kalır ama birlikte bölünür; endosimbiyozun basit karşılığı).

**Ortam:** Tekrarlanan zararsız uyaranlar (alışma için); zararlı bir olaydan önce gelen işaretler. İşaret–sonuç eşlemesi bir rejimde kuşaklar boyunca sabit, başka bir rejimde yalnızca bir yaşam içinde sabittir.

**Öngörüler:**

| No | Öngörü | Çürütücü sonuç |
|---|---|---|
| K2-a | Uyarana özgü ve kendiliğinden geri dönen alışma, B olsun olmasın evrimleşir (2. aşama A ve kalıcı durumla açıklanır) | Alışmanın yalnızca B açıkken ortaya çıkması |
| K2-b | Eşleştirilmemiş kontrolü geçen ilişkisel öğrenme yalnızca işaret–sonuç eşlemesinin yaşam içinde sabit ama kuşaklar arasında değiştiği ve işaret güvenilirliğinin orta ile yüksek olduğu rejimlerde evrimleşir. Eşleme kuşaklar boyunca sabitse doğuştan (genetik) tepki seçilir | Öğrenmenin bütün rejimlerde aynı sıklıkta ortaya çıkması |
| K2-c | Koşul İ'de ilişkisel öğrenme Koşul 0'dan daha erken ve daha sık evrimleşir. Koşul H'de birimler gürültü bölgesine takılır ve enerji kaybeder | Koşul İ ile Koşul 0'ın farksız çıkması; Koşul H'nin Koşul İ'den farksız çıkması |
| K2-d | Koşul E'de, öğrenme ilerlemesine benzeyen (gürültüye değil öğrenilebilir yapıya yönelen) bir içsel değer sinyali kendiliğinden evrimleşir | Hiçbir içsel değer sinyalinin evrimleşmemesi ya da evrimleşen sinyalin ham tahmin hatası biçiminde olması |

**K2-d'nin modele etkisi:** Sinyal kendiliğinden evrimleşirse B, modelde ayrı bir kural olmaktan çıkıp A, D ve ortamdan türetilen bir ilkeye dönüşebilir; bu, modelin kural sayısını azaltır. Evrimleşmezse B'nin ayrı bir kural olarak kalması desteklenir. Sonuç her iki yönde de bilgilendiricidir.

**Hesap:** Colab işlemcisi ya da GPU (JAX ile); saatler.

---

### Kademe 3: Çok hücreli, bitki benzeri

**Neyi sınar:** C'nin (birimlerin birleşip hedeflerini bütünle hizalaması) hareketsiz bir bedende ne ürettiği; vücut çapında sinyal ve bellek; bitkide ilişkisel öğrenme tartışmasına modelin yanıtı.

**Beden:** Yer değiştirmeyen, modüler. Hücreler genomdaki bir gelişim programıyla büyür (her hücre komşularına bakarak bölünür ya da farklılaşır; nöral hücresel otomat benzeri). Hücreler komşularıyla enerji ve sinyal paylaşır. Hızlı ama enerji maliyetli bir hücreler arası sinyal kanalı vardır ve kullanımı evrimleşebilir. Üreme yalnızca belirli hücrelerden olabilir; bu ayrımın (üreme hücresi ve beden hücresi) zorunlu değil, evrimleşebilir olması gerekir.

**C'nin riski:** Kendi çoğalmasını bütünün aleyhine artıran hücre mutasyonları (kanserin karşılığı) mümkündür.

**Ortam:** Yukarıdan gelen ışık (gölgeleme rekabeti); bedenin bir bölgesine yönelen, tekrarlayan otçul saldırıları; kuraklık dönemleri.

**Öngörüler:**

| No | Öngörü | Çürütücü sonuç |
|---|---|---|
| K3-a | Saldırıların bedenin hangi bölgesine geleceği öngörülemiyorsa vücut çapında sinyal ve bütün bedende hazırlanma (ikinci saldırıya hızlı yanıt) evrimleşir. Sinyal kanalı deneysel olarak kesilince hazırlanma yalnızca hasar gören bölgede kalır (Ö1'in yapay karşılığı) | Kanal kesikken de bütün bedende hazırlanma |
| K3-b | Üreme hücresi ve beden hücresi ayrımını evrimleştiren soylarda hile yapan hücre mutasyonları daha seyrek yayılır | Ayrımın hile sıklığıyla ilişkisiz çıkması |
| K3-c | Hareketsiz bedende ilişkisel öğrenme, hareketli bedene (Kademe 4) göre daha seyrek ve daha geç evrimleşir; çünkü dünyaya müdahale ederek sınama (T1'in ikinci yolu) kısıtlıdır | Kademe 3'te ilişkisel öğrenmenin Kademe 4 kadar sık evrimleşmesi |

**Hesap:** GPU önerilir (JAX); Colab işlem birimleri burada kullanılır.

---

### Kademe 4: Çok hücreli, basit hayvan (hidra, denizanası, yassı solucan benzeri)

**Neyi sınar:** 3. ve 4. aşamalar; B'nin en güçlü sınaması; merkezileşmenin koşulları.

**Beden:** Hareketli; küçük bir hücre gövdesi. Hücre türleri evrimleşebilir: duyu, kas, ileti (sinir benzeri) ve nöromodülatör (dopamin benzeri) hücreleri. Sinir ağı başlangıçta dağınıktır; merkezileşme (baş oluşumu) evrimleşebilir, bağlantının maliyeti uzunluğuyla artar. Koşul İ'de öğrenme ilerlemesi sinyalini nöromodülatör hücreler taşır.

**Ortam:** Besin yamaları; yırtıcı benzeri tehlikeler; yaşam içinde değişen işaret–sonuç eşlemeleri; dolambaçlı yol gerektiren engeller.

**Öngörüler:**

| No | Öngörü | Çürütücü sonuç |
|---|---|---|
| K4-a | İlişkisel öğrenme Kademe 3'e göre daha erken ve daha sık evrimleşir (K3-c'nin öteki yüzü) | Kademe 3 ile farksız |
| K4-b | Gizli öğrenme (ödülsüz keşifle bilgi biriktirme) yalnızca Koşul İ'de (ve Koşul E'de öğrenme ilerlemesi benzeri bir sinyal evrimleşmişse) belirgin biçimde ortaya çıkar | Koşul 0'da da aynı sıklıkta ortaya çıkması |
| K4-c | Merkezileşme, beden büyüdükçe ve uzak duyu–eylem bağlantıları gerektikçe evrimleşir (T2: bilgiyi paylaşan etkin birim) | Merkezileşmenin beden büyüklüğünden ve görev türünden bağımsız çıkması |

**Hesap:** GPU (JAX); en pahalı kademe.

---

## 7. Kademeler arası öngörüler

| No | Öngörü | Çürütücü sonuç |
|---|---|---|
| G1 | B'nin etkisi kademe yükseldikçe büyür: Kademe 1'de ihmal edilebilir, Kademe 4'te belirgindir | Etkinin kademelerde sabit kalması ya da azalması |
| G2 | Yaşam içi öğrenme yalnızca bir bantta evrimleşir: çevre bir yaşam süresinden hızlı ama tek bir karar anından yavaş değişiyorsa. Çok hızlı değişimde risk dağıtma, çok yavaş değişimde genetik sabitleme seçilir (T12, Botero) | Öğrenmenin bütün değişim hızlarında aynı sıklıkta evrimleşmesi |
| G3 | Koşul S'de (D sınırdan ayrı) hiçbir kademe 2. aşamanın ötesine geçemez | Koşul S'de 3. aşamaya ulaşılması |

**Ö6 ile ilişki:** Ö6, "B eklenince 2. aşama ve ötesi kendiliğinden ortaya çıkar" diyordu. Bu tasarım, veriden önce, öngörüyü inceltir: 2. aşamanın B olmadan da ortaya çıkması beklenir (K1-a, K2-a); B'nin farkı 3. ve özellikle 4. aşamada görülmelidir (K2-c, K4-b, G1). Ö6'nın çürütücü sonucu (B eklendiği hâlde ilerleme olmaması) aynen geçerlidir.

---

## 8. Tasarımın riskleri ve önlemleri

- **Tasarımcı yanlılığı:** Ortamı öğrenmeyi gerektirecek biçimde kurmak sonucu önceden belirleyebilir. Önlem: ortam ızgarasında öğrenmenin işe yaramaması gereken rejimler de var (G2). Öğrenme yalnızca beklenen rejimlerde çıkarsa sonuç anlamlıdır; her yerde çıkarsa ortam ya da ölçüm hatalıdır.
- **B'nin ek kapasite sağlaması:** B modülü bütün koşullarda var ve enerji harcıyor; yalnızca bağlantısı değişiyor.
- **Ölçüm yanlılığı:** Aşama testleri ve geçme ölçütleri bu belgede önceden yazıldı; puanlama otomatik ve koşul bilgisi olmadan yapılacak.
- **Olumsuz sonucun yorumu:** Bir şeyin ortaya çıkmaması "imkânsız" anlamına gelmez; ölçek ya da ortam zenginliği yetersiz olabilir (JaxLife). Bu yüzden her kademede iki ölçek denenir ve olumsuz sonuçlar "bu ölçekte ortaya çıkmadı" olarak raporlanır.
- **Pontes'teki düşük oran:** Öğrenme soyların yalnızca %2–7'sinde evrimleşti. Koşullar arası farkı görmek için çok sayıda çalıştırma gerekebilir; 10 çalıştırma bir alt sınırdır, ön denemeden sonra güç hesabıyla artırılacak.
- **Güvenlik:** Bu ölçekte bir risk yok; kod ağ bağlantısı olmadan çalışır. Ama Kademe 4'te birimlerin simülasyonun hatalarını ya da ödül sinyalini sömürmesi (B'nin hacklenmesi) gözlenebilir. Bu bir hata olarak düzeltilmeden önce veri olarak kaydedilecek; zeka_modeli.md'deki risk notlarıyla doğrudan ilgili.

---

## 9. Uygulama sırası

| Adım | İş | Tahmini süre |
|---|---|---|
| 1 | Ortak altyapı (boyuttan bağımsız motor, ortam modülü, işbirliği modülü) ve Kademe 1; Koşul 0, İ ve S; iki boyutta hata ayıklama | 2–3 hafta |
| 2 | Kademe 1'in ön denemesi ve sonuçların bu belgeye işlenmesi; güç hesabı | 1 hafta |
| 3 | Kademe 2; bütün koşullar | 2–3 hafta |
| 4 | Çok hücreli modül; Kademe 3 (önce dayatılmış beden, sonra kendiliğinden) | 3–5 hafta |
| 5 | Kademe 4 | 4+ hafta |

Her kademeye başlamadan önce o kademenin öngörüleri yeniden okunur; değişiklik gerekirse eski hâli korunarak ve gerekçesi yazılarak yapılır.

---

## 10. Kademe 1 ön denemesi (18 Kasım 2026)

**Statüsü:** Ön deneme yalnızca kodun çalıştığını göstermek, parametreleri ayarlamak ve ana deney için gereken çalıştırma sayısını kestirmek içindir. **Sonuçları öngörü testi sayılmaz.** Ana deneyin parametreleri ön denemeden sonra kilitlenecek.

**Kapsam:** İki boyut (64 × 64), Koşul 0, İ ve S, her biri 3 tohum, 150 000 adım. Ortam modülünden yalnızca güneş evresi (ışık ve gecikmeli sıcaklık), hava dalgalanması, besin ve atık açık; avlanma ve işbirliği modülü henüz kodlanmadı.

**Ayar sırasında yapılan değişiklikler (çalıştırmadan önce):** İlk parametrelerle nüfus 250 adımda tükendi (soğuk dönemde sıcaklık maliyeti ve atık zararı çok yüksekti). Sıcaklık maliyeti 0,12 → 0,03, atık zararı 0,3 → 0,1, atık üretimi 0,3 → 0,1; nüfus 100 civarında kalıp sık çöktüğü için besin yenilenmesi 0,01 → 0,03 ve besin yaması sayısı 6 → 12 yapıldı.

**Ön denemede bakılacaklar:**

- Nüfus sürüyor mu, kuşak süresi kaç adım (gün döngüsü 300 adım)?
- Plastisite (yaşam içi öğrenme oranı) sıfırdan evrimleşiyor mu?
- Kemotaksis testi: doğrusal besin gradyanında evrimleşmiş bireylerin yukarı doğru yer değiştirmesi; iç durum her adım sıfırlandığında (bellek ablasyonu, İ1) bu yer değiştirme azalıyor mu? Karşılaştırma: rastgele genomlu başlangıç bireyleri.
- Uyku ile sıcaklık uç değerleri arasındaki ilişki.
- Koşul S'nin diğerlerinden ayrılıp ayrılmadığı (K1-c'nin ilk işareti, test sayılmaz).

**Sonuçlar (18 Kasım 2026, ön deneme; öngörü testi değildir):**

| Koşul | Tohum | Son nüfus | Ortalama nüfus | Kuşak süresi (adım) | Kemotaksis (normal) | Kemotaksis (bellek sıfır) | Uyku–sıcaklık² ilişkisi | Plastisite (|η|) |
|---|---|---|---|---|---|---|---|---|
| 0 | 1 | 212 | 517 | 724 | 0,05 | 0,89 | 0,18 | 0,39 |
| 0 | 2 | 548 | 490 | 1030 | 1,36 | 6,14 | 0,10 | 0,67 |
| 0 | 3 | 541 | 584 | 653 | 2,99 | 1,13 | 0,37 | 0,59 |
| İ | 1 | 456 | 500 | 877 | 1,21 | 1,97 | 0,34 | 1,40 |
| İ | 2 | 0 (123 000. adımda tükendi) | 494 | 1205 | — | — | — | — |
| İ | 3 | 379 | 581 | 1359 | −0,69 | −2,09 | 0,27 | 0,52 |
| S | 1 | 320 | 506 | 546 | 0,40 | −1,19 | 0,40 | 0,54 |
| S | 2 | 591 | 569 | 1138 | 0,43 | 0,64 | 0,64 | 0,48 |
| S | 3 | 606 | 584 | 889 | 0,39 | 0,12 | 0,32 | 0,55 |

Rastgele genomlu başlangıç bireyleri: kemotaksis −0,62 (bellek sıfır: 0,19). Kemotaksis, 150 adımda gradyan yönünde ortalama yer değiştirmedir (hücre).

**Ön denemenin gösterdikleri:**

1. **Kod çalışıyor ve ucuz:** 150 000 adım iki boyutta yaklaşık 1,6 dakika sürdü. Ana deney çok daha uzun çalıştırılabilir.
2. **Süre yetersiz:** Kuşak süresi 550–1360 adım; 150 000 adım yalnızca 110–270 kuşak ediyor. Ana deney için en az 10 kat uzun çalıştırma gerekiyor.
3. **Plastisitedeki artış sürüklenmeyle açıklanabiliyor:** Mutasyon büyüklüğü (0,05) ve kuşak sayısından beklenen rastgele yürüyüş, |η| için yaklaşık 0,5 veriyor; gözlenen değerler (S dahil) bu düzeyde. Tek istisna İ-1 (1,40). Ana deneyde seçilimi sürüklenmeden ayırmak için **nötr bir işaret geni** (davranışa hiçbir etkisi olmayan) eklenmeli ve her gen onunla karşılaştırılmalı.
4. **Kemotaksis evrimleşmedi:** Değerler küçük ve gürültülü; bellek sıfırlamak yer değiştirmeyi azaltmıyor, bazen artırıyor. Olası nedenler: süre kısa; test gradyanı zayıf (64 hücrede 0'dan 1'e, adım başına 0,016); ve besin yamalarında yavaşlamak gibi belleksiz bir çözüm yeterli olabilir. Ana deneyde yamalar daha küçük ve dik, test gradyanı daha dik olmalı; aksi hâlde K1-a'nın sınanması anlamsız kalır.
5. **Koşul S'de tasarım hatası bulundu:** Genomlar ortak havuzdan alınsa da hayatta kalma seçilimi sürüyor (kim ölürse onun genomu havuzdan çıkıyor). S, A–D bağını tam koparmıyor; uyku–sıcaklık ilişkisinin S'de de çıkması bununla uyumlu. Düzeltme önerisi: S'de birimin davranışını yöneten genom, belirli aralıklarla havuzdan rastgele yeniden atansın (bilgi, ürettiği sonuçlarla aynı sınırda kalmasın).
6. **Tükenme riski:** İ-2 tükendi. Ana deneyde tükenme oranı ayrıca raporlanmalı; tükenmeler koşullar arasında farklıysa bu da bir sonuçtur.
7. **Güç hesabı:** Tohumlar arası fark çok büyük. Kemotaksis gibi ölçümlerde koşul farkını görmek için koşul başına muhtemelen 20–30 tohum gerekecek; kesin sayı, düzeltilmiş ölçümlerle ikinci ön denemeden sonra hesaplanacak.

**Kod (ilk ön deneme):** o6_kademe1_v1.py, o6_pilot_v1.py, pilot1_sonuclar.json.

**İkinci ön deneme (18 Kasım 2026; öngörü testi değildir):** İlk ön denemenin bulgularına göre yapılan değişiklikler çalıştırmadan önce yazıldı:

- Nötr gen eklendi.
- Koşul S düzeltildi (her 10 adımda genom karıştırma).
- Enerji üç evrimleşebilir yola ayrıldı (ışık, kimyasal, organik madde tüketme); ölen birimlerin enerjisi ve gövdesi organik madde olarak ortama döner. Avlanma eklendi.
- Kimyasal kaynaklar küçük ve dik (σ = 3 hücre); kemotaksis testi tek bir dik kaynağa yaklaşma olarak yeniden tanımlandı (başlangıç uzaklığı 10 hücre, 100 adım; ölçüt: uzaklıktaki azalma).
- B modülünün tahmin ettiği büyüklük besin miktarı yerine toplam enerji kazancı oldu (üç enerji yolu için ortak ölçü).
- Süre 1 000 000 adım (ilk ön denemenin yaklaşık 7 katı; hesap süresi nedeniyle 10 kat yerine).
- Hâlâ iki boyut; işbirliği modülü henüz kodlanmadı.

**Çalıştırmadan önceki ayar:** İlk denemede nüfus 20–70 birimde kaldı ve ölümlerin yarısı avlanmadan geliyordu. Kimyasal kaynak sayısı 8 → 16, kimyasal yenilenme 0,02 → 0,05, başlangıçtaki avlanma eğilimi −3 → −5 (adım başına saldırı olasılığı %4,7 → %0,7) yapıldı. 40 000 adımlık denemede nüfus 25–480 arasında dalgalandı.

Kod: o6_kademe1.py (sürüm 2), o6_pilot.py. İlk ön denemenin kodu ve sonuçları o6_kademe1_v1.py, o6_pilot_v1.py, pilot1_sonuclar.json olarak saklandı.

**İkinci ön denemenin sonucu (18 Kasım 2026):** Dokuz çalıştırmanın dokuzunda nüfus tükendi (37 000 ile 489 000. adım arasında). Kod sürümü o6_kademe1_v2.py, sonuçlar pilot2_sonuclar.json.

- **Koşul 0 ve İ (6 çalıştırma):** Bütün enerji yolları ve avlanma birlikte en üst düzeye çıktı (ışık 0,9, kimyasal 0,99, avlanma 0,99–1,0). Yollar arasındaki denge çok zayıftı (her biri için 0,01 bakım maliyeti), avlanma bedavaydı ve her saldırı başarılıydı. Sonuç, herkesin her adım herkese saldırdığı bir yamyamlık dinamiği: nüfus her 1000 adımda 12 ile 670 arasında salındı ve sonunda tükendi. Bu bir kod hatası değil, ekolojik bir kararsızlık; ama doğadaki dengeleri (kapasiteler arasında gerçek bir paylaşım, avlanmanın maliyeti ve avın savunması) içermediği için modelin değil simülasyonun eksiği.
- **Koşul S (3 çalıştırma):** Uyum birikmedi (uyku oranı 0,6–0,9, kuşak süresi 700–1100 adım, beslenme kapasiteleri başlangıç düzeyinde) ve nüfuslar dalgalanmalarla tükendi. Bu K1-c ile uyumlu ama ön deneme olduğu için test sayılmaz.
- **Nötr gen:** Bazı çalıştırmalarda nötr gen 3 birime kadar sürüklendi; plastisite (0,5–2,5) ile nötr gen arasındaki fark tek çalıştırmada ayırt edilemiyor. Seçilim ancak çok sayıda tekrarın dağılımları karşılaştırılarak ayrılabilir.

**Yapılan düzeltmeler (kısa kararlılık denemeleriyle, 60 000–100 000 adım, 4 çalıştırma):**

1. **Sabit kapasite bütçesi:** Dört yol (ışık, kimyasal, organik, avlanma) artık tek bir bütçeyi paylaşıyor (bütçenin bir kısmı ayrılmamış kalabilir). Verim, payın 1,2. kuvvetiyle artıyor; uzmanlaşma hafifçe ödüllendiriliyor.
2. **Avlanmanın bedeli ve savunma:** Her saldırı 0,02 enerji harcıyor; başarı olasılığı avcının avlanma verimi çarpı avın (1 − avlanma verimi); avcı, avın enerjisinin ve gövdesinin %30'unu alıyor (ekolojideki aktarım verimine yakın).
3. **Sıcaklık sığınakları:** Sıcaklık dünyanın her yerinde aynıydı; soğuk ve sıcak dönemler bütün nüfusu aynı anda vuruyordu (çöküşlerin zamanlaması sıcaklık uç değerleriyle örtüşüyordu). İkinci eksen boyunca sabit bir sıcaklık farkı eklendi (soğuk ve sıcak bölgeler). Üç boyutta derinlik aynı işi doğal olarak görecek (derin su ısıl olarak tamponlanır).
4. **Enerji arzı ve başlangıç:** Kimyasal kaynak 24, yenilenme 0,1, ışık verimi 0,75, nüfus tavanı 3000; başlangıç atası güçlü kimyasal üretici.

Bu ayarlarla 4 kısa çalıştırmanın 4'ü de 100 000 adım sürdü; nüfus 400 civarında, kuşak süresi 320–450 adım, nüfus kaynakla sınırlı.

**Açık sorun: ışıkla üretime geçiş.** Dört çalıştırmanın birinde soy ışıkla üretime geçti (ışık payı 0,77). Bu geçiş olunca enerji o kadar bollaştı ki nüfus tavana (3000) dayandı; tavanda yer açılmadığı için üreme yalnızca yaşlılıktan ölümle mümkün oldu ve kuşak süresi yapay olarak en uzun ömre (4000 adım) eşitlendi. Doğada fotosentezi sınırlayan, ışığın kendisinden çok azot ve fosfor gibi besin tuzlarıdır. Önerilen düzeltme: ışıkla ve kimyasal üretimin bir inorganik besin tuzu da tüketmesi; tuz, ölülerin ve atığın ayrışmasıyla geri döner. Bu, enerji akışını sonlu tutarken madde döngüsünü de modele ekler. Bu düzeltme yapılmadan 1 000 000 adımlık ön deneme çalıştırılmadı.

**Besin tuzu ve kaya (18 Kasım 2026, üçüncü ön denemeden önce):**

- **Tuz:** Tükenebilir ve kapalı bir döngü. Işıkla ya da kimyasal enerjiyle üretilen her enerji birimi 0,1 birim tuz bağlar; hücredeki tuz yetmezse üretim tuzla sınırlanır (Liebig'in en az olan etken yasası). Solunum (her adımdaki enerji harcaması) ve organik maddenin ayrışması (adım başına %1) tuzu geri bırakır. Tuz difüzyonla yayılır; derişimi çözünürlük sınırını (1,0) aşarsa fazlası çöker ve derişim düştükçe yeniden çözünür. Başlangıçta her hücrede 0,15. Toplam tuz miktarı izlenir (ölüm anında enerjisi eksiye düşen birimlerden kaynaklanan küçük bir kaçak var: 4000 adımda yaklaşık %0,6).
- **Kaya:** Kimyasal enerji kaynağı yalnızca göletin bir köşesindeki kayadan (yarıçapı 6 hücre olan çeyrek daire) ve aynı kenar boyunca uzanan 2 hücre genişliğinde bir şeritten gelir; kimyasal madde oradan difüzyonla yayılır, yavaşça bozunur, derişimi 1,0'ı geçemez. Yalnız köşe (35 hücre) nüfusu 12–65 birimde tuttu ve sık çöküşe yol açtı; kenar boyunca uzatılınca (toplam yaklaşık 160 hücre) 4 kısa çalıştırmanın 4'ü de 100 000 adım sürdü, nüfus 220–260.
- **Gölet sınırlı:** Dünya artık halka (torus) değil; bütün eksenlerde duvarlar var, alanlar duvarlardan dışarı akmaz.
- **Organik madde:** Cansız organik üretim kaldırıldı; organik madde yalnızca ölülerden ve avlanma artıklarından gelir.
- **Kısa denemelerdeki durum:** Bütün soylar kimyasal üretici olarak kaldı (pay 0,98–0,99); ışıkla üretime geçiş 100 000 adımda görülmedi. Bu, ön denemenin bakacağı şeylerden biri.






**Üçüncü ön deneme (18 Kasım 2026; öngörü testi değildir).** Kod o6_kademe1_v3.py, sonuçlar pilot3_sonuclar.json. 3 koşul × 3 tohum, 1 000 000 adım, iki boyut.

| Koşul | Tohum | Son nüfus | Ort. nüfus | Kuşak süresi | |η| plastisite | |nötr| | Uyku | Işık payı | Toplam tuz (başlangıç 814) |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 1 | 273 | 252 | 1101 | 1,65 | 0,59 | 0,00 | 0,00 | 11 370 |
| 0 | 2 | 253 | 257 | 889 | 1,49 | 1,15 | 0,00 | 0,00 | 10 053 |
| 0 | 3 | 240 | 251 | 683 | 0,42 | 1,41 | 0,00 | 0,00 | 9 339 |
| İ | 1 | 198 | 253 | 1408 | 2,22 | 2,12 | 0,00 | 0,00 | 10 986 |
| İ | 2 | 266 | 250 | 1414 | 0,71 | 0,41 | 0,06 | 0,00 | 11 377 |
| İ | 3 | 238 | 253 | 937 | 0,86 | 0,73 | 0,01 | 0,00 | 9 139 |
| S | 1 | 195 | 229 | 318 | 1,26 | 0,92 | 0,79 | 0,01 | 1 573 |
| S | 2 | 1062 | 420 | 793 | 0,86 | 4,05 | 0,97 | 0,67 | 2 257 |
| S | 3 | 432 | 246 | 340 | 1,62 | 0,48 | 0,77 | 0,00 | 1 761 |

**Gösterdikleri:**

1. **Kararlılık sağlandı:** Dokuz çalıştırmanın dokuzu da 1 000 000 adımı tamamladı; nüfus 200–270 civarında, kaynakla sınırlı.
2. **Tuz korunumunda hata:** Toplam tuz 0 ve İ koşullarında 814'ten 9 000–11 000'e çıktı. Neden: enerjisi eksiye düşen birimler öldüğünde açık kapatılmıyordu; doğum ve ölüm sayısı çok yüksek olduğu için (1,5–1,8 milyon doğum) küçük kaçaklar birikti. Fazla tuz çökeltiye gitti (5 000–7 000). Ekolojiyi kısıtlayan kimyasal enerji olduğu için sonuçlar büyük ölçüde etkilenmemiş olabilir, ama bu çalıştırmalar ana deney için kullanılmamalı. **Düzeltildi:** enerji artık eksiye düşemiyor; 35 000 adımlık denemede toplam tuz 814,40'tan 814,46'ya değişti.
3. **Işıkla üretime geçiş:** 0 ve İ koşullarında hiç olmadı; bütün soylar kimyasal uzman kaldı. Tek geçiş S-2'de, 902 000. adımda oldu: genomun ortak havuzda olduğu, yani seçilimin en zayıf olduğu koşulda. Bir yorum: kimyasal uzmanlık yerel bir zirve; ışık yoluna geçmek için verimin geçici olarak düştüğü bir vadiden geçmek gerekiyor; güçlü seçilim bu vadiyi aşmayı engelliyor, zayıf seçilim ise sürüklenmeyle aşılmasına izin veriyor. Bu, B'deki "kısa vadeli kötüleşmeye tolerans" maddesinin popülasyon düzeyindeki bir karşılığı olabilir. **Tek çalıştırma olduğu için yalnızca bir hipotezdir.**
4. **Plastisite ve nötr gen:** Tohumlar arasında η ile nötr gen arasında tutarlı bir fark yok (0: 1,65/0,59, 1,49/1,15, 0,42/1,41; İ: 2,22/2,12, 0,71/0,41, 0,86/0,73). Seçilim olup olmadığı bu tohum sayısıyla söylenemez.
5. **Kaynağa yaklaşma testi işe yaramadı:** Evrimleşmiş bireyler test ortamında kaynaktan rastgele bireylerden daha çok uzaklaştı (−0,4 ile −22 hücre; rastgele: −5,2). Test ortamı (dik ve dar tek kaynak) göletin yapısına (kenar boyunca uzanan kaya, yaklaşık 9 hücrelik yayılma uzunluğu) uymuyor; bireyler düşük kimyasal derişimde düz gitmeyi evrimleştirmiş görünüyor. Bellek testleri artık yerinde yapılacak: evrimleşmiş popülasyon kendi göletinde, iç durumu her adım sıfırlanarak bir süre çalıştırılır ve enerji kazancı ile hayatta kalma kontrol grubuyla karşılaştırılır.
6. **Uyku:** 0 ve İ'de uyku evrimleşmedi (sıcaklık sığınakları yeterli). S'de uyku oranı 0,77–0,97; seçilim olmayınca genom rastgele bir davranışa sürükleniyor.
7. **Hesap süresi ve tohum sayısı:** Bir çalıştırma yaklaşık 15 dakika. Seçilimi sürüklenmeden ayırmak için koşul başına 20–30 tohum gerekecek; 3 koşul × 30 tohum yaklaşık 22 saat işlemci zamanı. Bu iş birden çok çekirdeği olan bir bilgisayarda gece boyunca ya da kodun JAX ile GPU'ya taşınmasıyla yapılabilir.

## 11. Kademe 1 – birinci test: red team düzeltmeleri ve önceden kilitlenmiş ölçütler (18 Kasım 2026)

### 11.1 Red team düzeltmeleri (sürüm 4)

Uzun çalıştırmadan önce yapılan red team incelemesi şu eksikleri buldu; hepsi koda işlendi. Üçüncü ön denemenin sonuçları bu sürüm için geçerli değildir.

1. **Hatadan habersiz öğrenme:** Plastisitenin modülasyon sinyali (sabit genetik değer + her zaman sıfır ya da artı olan öğrenme ilerlemesi) işaretsizdi; kural iyileştiren değişikliği kötüleştirenden ayıramıyordu ve İ3 (hataya göre güncelleme) yapısal olarak ortaya çıkamıyordu. **Düzeltme:** Ağa üçüncü bir çıkış eklendi (değer sinyali, −1 ile +1 arası); plastisiteyi bu sinyal modüle ediyor. Ağ, kendi son enerji değişimini girdi olarak görüyor. Değerin ne olduğunu ağın kendisi evrimleştiriyor (Pontes'teki içsel değer sisteminin karşılığı; Soltoggio'nun nöromodülasyonlu ağları).
2. **B'nin yarısı eksikti:** Tasarımda B hem plastisiteye hem eylem seçimine gidiyordu; kodda yalnızca plastisiteye gidiyordu. **Düzeltme:** Koşul İ'de öğrenme ilerlemesi yüksekken yön değiştirme olasılığı düşüyor (birim öğrenilen yerde kalıyor).
3. **Gürültüsüz algı:** Belleğin asıl değeri gürültülü algıyı zaman içinde ortalamaktan gelir. **Düzeltme:** Dış algılara gürültü eklendi (standart sapma 0,1; sıcaklıkta 0,2).
4. **Uyku sürekliliği yoktu:** Uyku her adım yeniden ve rastgele belirleniyordu. **Düzeltme:** Uyku bir durum; ağ "uyku isteği" üretiyor, geçiş olasılığı adım başına en fazla 0,1 (ortalama süreklilik en az 10 adım).
5. **Veri kaydı:** Son popülasyonun genomları, konumları, enerjileri, öğrenilmiş ağırlıkları ve zaman dizileri kaydediliyor; çalıştırma her 100 000 adımda bir kayıt noktası bırakıyor ve kesilirse oradan devam ediyor (o6_calistir.py).
6. **Testler:** Ölçümler artık evrimleşmiş popülasyonun kendi göletinde değil, **standart bir gölette** yapılıyor: her tohumun son popülasyonundan 200 genom örneklenir, sabit tohumlu (777, 778, 779) ve bütün koşullar için aynı bir gölete yerleştirilir, üreme kapalı olarak 3000 adım çalıştırılır. Üç ölçüm aynı rastgele sayı dizisiyle yapılır: denetim, bellek sıfırlama (iç durum her adım sıfırlanır), plastisite dondurma (yaşam içi ağırlık değişimi kapalı). S koşulunun genomları testte karıştırılmaz.

**Ayar yanlılığı notu:** Parametreler, karşılaştırılan koşullarda (0 ve İ) nüfusun ayakta kalması için ayarlandı. Ayarlama sırasında öngörülen etkilere (bellek, plastisite) bakılmadı; standart gölet testi yalnızca 4 kısa kararlılık çalıştırmasında, kodun çalıştığını görmek için kullanıldı.

### 11.2 Kilitlenen düzen

- Kod: o6_kademe1.py sürüm 4 (sha256 1cbec5d3da7f0aa3…), çalıştırıcı o6_calistir.py (9920ba95df4eff56…), analiz o6_analiz.py (504b34cfc19e8b28…). Parametreler o6_kademe1.py içindeki DEFAULT sözlüğüdür; çalıştırıcı kodun özetini her çalıştırmada kaydeder.
- ~~İki boyut (64 × 64)~~ **Düzeltildi (12. bölüm): ince üç boyutlu dilim (128 × 128 × 32)**; koşullar 0, İ ve S, her koşulda tohum 1–30, 1 000 000 adım.

### 11.3 Ölçümler (her hayatta kalan tohum için)

- G: standart gölette, denetim koşulunda birim-adım başına ortalama enerji kazancı (üç test tohumunun ortalaması).
- M_bellek = (G_denetim − G_bellek sıfır) / G_denetim
- M_plastisite = (G_denetim − G_plastisite donuk) / G_denetim
- d_η = son popülasyonda ortalama |η| − ortalama |nötr gen|

### 11.4 Hipotezler ve karar kuralları

**Birincil aile** (Holm düzeltmesi, α = 0,05):

| No | Öngörü | Test | Destek |
|---|---|---|---|
| H1 | K1-a, birinci kısım: B yokken (koşul 0) belleği kullanan davranış evrimleşir | Koşul 0'da M_bellek > 0; tek yönlü Wilcoxon işaretli sıra | Holm p < 0,05 |
| H3a | K1-c: A–D bağı koparılınca uyum birikmez | S'de tükenme oranı 0'dakinden büyük; tek yönlü Fisher kesin testi | Holm p < 0,05 |
| H3b | K1-c | Hayatta kalan S tohumlarında G, 0'dakinden düşük; tek yönlü Mann–Whitney | Holm p < 0,05 |

K1-c, H3a ya da H3b desteklenirse desteklenmiş sayılır; ikisi de desteklenmez ve S'deki G 0'dakinden düşük değilse çürütülmüş sayılır.

**Eşdeğerlik** (K1-a, ikinci kısım: bellek kullanımı B'den bağımsız):

- M_bellek(İ) − M_bellek(0) farkının %90 bootstrap güven aralığı (10 000 yeniden örnekleme) tamamen [−0,05, +0,05] içindeyse eşdeğer, yani K1-a desteklenir.
- Aralık tamamen +0,05'in üstündeyse ve H1 desteklenmemişse K1-a çürütülür: bellek kullanımı yalnızca B ile ortaya çıkıyor demektir.
- Diğer bütün durumlar belirsizdir.

**İkincil** (keşif amaçlı, düzeltmesiz; sonuçları öngörü testi sayılmaz):

- Koşul 0 ve İ'de M_plastisite > 0 (İ3: yaşam içi öğrenme kazanca katkı yapıyor mu).
- d_η ≠ 0 (plastisitede seçilim var mı).
- Işıkla üretime geçen tohum sayısı ve uyku oranı.

**Dışlama kuralı:** Tükenen tohumlar M ölçümlerinden çıkarılır, tükenme ayrıca raporlanır. Bir koşulda tohumların %30'undan fazlası tükenirse o koşulun M sonuçları "güvenilmez" olarak etiketlenir.

### 11.5 Bu testte sınanmayanlar (ertelendi)

- **K1-b:** Hava dalgalanmasının ardışıklığı için rejim ızgarası henüz kodda yok; tek değer (0,995) kullanılıyor.
- **O10 ve O11:** Ön denemelerde 0 ve İ koşullarında ekosistem tek türden (kimyasal üretici) oluştu. Düşünülen gerçekçi eklemeler (arada bir büyük etkili mutasyon, yatay gen aktarımı) sonraki sürüme bırakıldı.
- **O1–O9 ve C1–C4:** İlgili modüller (mevsim, akıntı, işbirliği) henüz kodlanmadı.

## 12. Düzeltme: birinci test üç boyutlu dilimde (18 Kasım 2026, veriden önce)

### 12.1 Hata ve düzeltme

11. bölümde test iki boyutlu (64 × 64) gölete kilitlenmişti. Bu, 3c'deki karara (Kademe 1–2 ana deneyi ince üç boyutlu dilimde, 128 × 128 × 32) aykırıydı ve hesap süresi gerekçesiyle, açıkça belirtilmeden yapılmıştı. İki boyutta modelin ortamı kurulamıyor: ışık (yüzey) ile kimyasal enerji (dip) aynı düzlemde olduğu için nişler ayrışmıyor; sıcaklık sığınağı yapay olarak eklenmek zorunda kalıyor; gradyanın geometrisi (derişimin uzaklıkla düşüşü) üç boyuttan farklı ve K1-a'nın sınadığı yetenek buna bağlı. **Birinci test üç boyutlu dilimde yapılacak.** 11.3 ve 11.4'teki ölçümler, hipotezler ve karar kuralları aynen geçerlidir; yalnızca düzen ve kod değişti. İki boyutlu NumPy motoru (o6_kademe1.py) başvuru sürümü olarak kalır; iki boyutlu bir çalıştırma yapılırsa sonuçları "iki boyutlu ön test" olarak raporlanır, K1 testi sayılmaz.

### 12.2 Değişiklikler

1. **JAX motoru (o6_jax.py, sürüm 5):** NumPy sürüm 4 ile aynı kurallar; GPU'da çalışır, birden çok tohumu toplu çalıştırır. Birimler sabit kapasiteli dizilerde tutulur (en fazla 3000), ölüler maskeyle işaretlenir. İki boyutta NumPy sürümüyle karşılaştırıldı (koşul 0, 29 000 adım): nüfus 190–250, kimyasal uzmanlaşma 0,80 → 0,94, toplam tuz 814,41 → 814,38; NumPy sürümüyle aynı davranış.
2. **Gece dikey karışımı:** Gece (güneş evresi eksideyken) tuz, kimyasal madde ve atık dikey eksende ek olarak karışır (katsayı 0,4); gündüz su katmanlıdır. Gerçek göletlerde yüzeyin gece soğumasıyla oluşan karışımın karşılığı; dipteki tuzu ve kimyasal maddeyi yüzeye taşır.
3. **Yatay sıcaklık farkı kapatıldı:** Üç boyutta sığınağı derinlik sağlıyor (derinde sıcaklık dalgalanması 32. katmanda yüzeydekinin yaklaşık %21'i).
4. **Standart testte niş korunuyor:** Her genom, örneklendiği bireyin evrim sonundaki konumuna yerleştirilir. Önceki sürümde herkes kayanın yanına konuyordu; bu, ışıkla üreten bir soy evrimleşirse onu haksız yere cezalandırırdı.
5. **Başlangıç nüfusu** 600, kayıt noktası her 50 000 adımda.

### 12.3 İkinci red team incelemesi

| Konu | Durum |
|---|---|
| Kurallarla kod uyumu (Ortam, A, B, D; C bu kademede yok) | Uyumlu. B koşul İ'de hem plastisiteye hem keşfe bağlı; koşul 0'da hesaplanıyor, enerji harcıyor, bağlı değil |
| M_bellek neyi ölçüyor | Yalnızca tekrarlayan iç durumu (h). Plastik ağırlıklardaki bellek M_plastisite ile, enerji düzeyi ve uyku durumu gibi diğer bellek biçimleri ölçülmüyor. Bulgular bu kapsamla raporlanacak |
| Testler yeni doğmuş durumdan başlar | Evrim sırasında öğrenilmiş ağırlıklar teste taşınmıyor; test, genomun öğrenme yeteneğini ölçer, birikmiş öğrenmeyi değil |
| Tuz korunumu | Üç boyutta 41 000 adımda %0,013 kayma (32 bit kayan nokta birikimi); 1 000 000 adımda en fazla yaklaşık %0,3 bekleniyor. Her kayıtta izleniyor |
| GPU'da birebir tekrarlanabilirlik | GPU'daki toplama işlemlerinin sırası belirsiz olduğu için aynı tohum birebir aynı sonucu vermeyebilir; tekrarlanabilirlik dağılım düzeyindedir |
| Nüfus tavanı | 3000. Tavana %98 yaklaşan tohumlar işaretlenir; bir koşulda %30'dan fazlaysa o koşulun M sonuçları "tavan etkili" diye raporlanır (o6_analiz.py) |
| Tohum sayısı | Hedef koşul başına 30. Hesap süresi yetmezse en az 20; 20'nin altında sonuçlar "güç yetersiz" diye raporlanır |
| Kararlılık (üç boyut) | Koşul 0 ve İ, birer tohum, 41 000 adım (yaklaşık 65 kuşak): nüfus 760–1100, hiç çöküş yok, kimyasal uzmanlaşma 0,92–0,93. İki boyuttan çok daha kararlı (derinlik sığınağı). 1 000 000 adımlık kararlılık doğrulanmadı; ilk toplu çalıştırma gösterecek |
| Hız | İşlemcide (2 çekirdek) adım başına 14 ms; GPU hızı ölçülmedi. Colab defterindeki hız ölçümü toplu boyutu belirleyecek |

### 12.4 Kilitlenen kod

o6_jax.py (830ea78cc68a34e2…), o6_kademe1.py (1cbec5d3da7f0aa3…), o6_colab.py (34fdaefcf7ac3258…), o6_analiz.py (4b0eb9593c8e3ed5…). Çalıştırıcı, kodun özetini her çalıştırmada kaydeder. Colab defteri: o6_colab.ipynb.

## 13. Alt deney adayları (18 Kasım 2026, veriden önce; ana testten sonra yapılacak)

Her ikisi de "yeni bir işlev, eski bir parçadan ya da enerji kaynağının niteliğinden nasıl doğar" sorusunu sınar. Ana testte motorla ilgili bir sorun çıkarsa baştan yapılmamaları için ana testin sonuçlarından sonra çalıştırılacaklar. Kilitli test değişmez.

### 13.1 Kaya ışığı (fotosentezin kökeni)

**Dayanak:** Fotosentezin, sıcak su bacalarının çevresinde jeotermal kaynaklı zayıf ve uzun dalga boylu ışıkla, kimyasal enerjiyle beslenen bir atadan ortaya çıktığı hipotezi (Martin, Bryant ve Beatty 2017); bacadan gelen ışıkla yaşayan yeşil kükürt bakterisi GSB1 (Beatty ve arkadaşları 2005).

**Kurulum:** Kaya, çevresine zayıf bir ışık yayar (derişimi kayadan uzaklaştıkça azalır). Diğer her şey ana testle aynı.

| No | Öngörü | Çürütücü sonuç |
|---|---|---|
| A1 | Kaya ışık yayınca ışıkla üretime geçiş, ışık yaymayan duruma göre daha sık olur | Geçiş sıklığının değişmemesi |
| A2 | İlk ışıkla üreticiler kayanın yanında ortaya çıkar, ardından yüzeye yayılır | İlk geçişlerin kayadan bağımsız yerlerde olması |

### 13.2 Radyoliz ve radyasyon (tek kaynak, iki etki)

**Dayanak (kanıtlanmış etkiler):** Radyoaktif kayaçlardaki radyasyon suyu ayrıştırarak hidrojen üretir ve derin biyosferi besler (Desulforudis audaxviator, Mponeng); radyasyon ve morötesi ışınım mutasyonu ve hücre hasarını artırır; melanin gibi pigmentler radyasyona karşı korur. Radyosentez (radyasyonun doğrudan enerjiye çevrilmesi) kanıtlanmadığı için modele eklenmedi.

**Kurulum:**
- Dipte, kayadan bağımsız, zayıf ama yaygın radyoaktif tortul. Hidrojen (kimyasal madde) üretimi radyasyon şiddetiyle orantılı.
- Radyasyon alanı tortuldan uzaklaştıkça azalır; mutasyon oranı ve hasar maliyeti bu alana bağlı.
- Yüzeyde morötesi ışınım: ayrı bir mutasyon ve hasar kaynağı. Orta su en güvenli bölge olur.
- Koruyucu pigment: hasarı azaltan, bedeli olan, evrimleşebilir bir özellik.

| No | Öngörü | Çürütücü sonuç |
|---|---|---|
| R1 | Tortul yakınındaki soylar kaynağın tam üstünde değil, mutasyonun zararlı olmaya başladığı uzaklıkta yoğunlaşır | En yüksek yoğunluğun kaynağın tam üstünde olması |
| R2 | Radyasyonu yüksek bölgelerdeki soylar daha hızlı çeşitlenir ama daha sık tükenir | Çeşitlenme ve tükenmenin radyasyonla ilişkisiz olması |
| R3 | Koruyucu pigment radyasyonun yüksek olduğu yerlerde evrimleşir, oradan uzaklaşan soylarda kaybolur | Pigmentin radyasyondan bağımsız dağılması |
| R4 | Tortul nişindeki nüfuslar kaya nişindekilerden daha seyrek ama daha kararlıdır (kaynak zayıf ama sürekli) | Tortul nüfuslarının daha dalgalı olması |

### 13.3 Rekabet testi (19 Kasım 2026, ana testin sonuçları açılmadan önerildi)

**Soru:** Bilgi–sonuç bağı koparılınca uyum gerçekten birikmiyor mu? H3a ve H3b bunu dolaylı ölçüyor (tükenme oranı ve ayrı göletlerdeki kazanç). Rekabet testi aynı soruyu doğrudan sınar: farklı koşullarda evrimleşmiş genomlar aynı kaynak havuzunda yarışır (Lenski'nin uzun süreli evrim deneylerindeki rekabet testlerinin karşılığı).

**Kurulum:**
- Ana testin son popülasyonlarından genom örnekleri alınır. Her eşleşme, aynı tohum numarasından iki koşulu birleştirir; örneğin 0 tohum 5 ile S tohum 5. Eşleşmeler: 0–S, İ–S, 0–İ.
- İki gruptan eşit sayıda (ör. 100+100) genom, kendi son konumlarına yakın ve rastgele karıştırılmış biçimde ortak bir standart gölete yerleştirilir. Üreme açık, mutasyon kapalı (yalnızca var olan genotipler yarışır). Genom karıştırma (S kuralı) testte uygulanmaz.
- Her genom kökeninin etiketini taşır (genomun nötr kısmına değil, ayrı bir işarete; seçilime etkisi yok).
- Süre: birkaç kuşak (ör. 20 000 adım); grupların oranı her 100 adımda kaydedilir.
- Kontrol: aynı koşulun iki farklı tohumu yarıştırılır (0–0); beklenen sonuç yaklaşık eşit pay. Bu, konum ve rastlantı etkisinin büyüklüğünü verir.

**Ölçüm:** Göreli uyum, Lenski'nin tanımıyla: iki grubun kendi gerçekleşen büyüme oranlarının oranı (Malthusçu parametrelerin oranı). Değer 1'den büyükse ilk grup üstün.

| No | Öngörü | Çürütücü sonuç |
|---|---|---|
| Y1 | 0 genomları S genomlarına karşı üstündür (göreli uyum > 1) | Göreli uyumun 1'den büyük olmaması |
| Y2 | İ genomları S genomlarına karşı üstündür | Göreli uyumun 1'den büyük olmaması |
| Y3 | 0 ile İ arasında fark yoktur (eşdeğerlik; H2'nin rekabet karşılığı) | Göreli uyumun eşdeğerlik aralığının dışına çıkması |
| Y4 | S'deki yüksek nüfus rekabet üstünlüğüne çevrilmez: S genomlarının ortak göletteki payı zamanla düşer | S genomlarının payının artması ya da sabit kalması |

**Notlar:**
- Bu test kayıtlı ana planın parçası değil; ayrı ve yeni bir ön kayıtla, eşdeğerlik aralığı ve istatistik testleri önceden belirlenerek yapılır.
- Ana testin sonuçları bu test tasarlanırken açılmamıştı. Ön kayıt, ana analiz yapılmadan önce yazılırsa daha güçlü olur.
- Gereken kod: iki kökenli başlatma, köken etiketi, mutasyonun kapatılması, oran kaydı. Ana motor (o6_jax.py) değiştirilmez; test ayrı bir dosyada yazılır.

**Durum (19 Kasım 2026, 17:30; ana testin sonuçları açılmadan):**
- Kod yazıldı: o6_rekabet.py (çalıştırıcı) ve o6_rekabet_analiz.py (analiz). Ana motor değiştirilmedi. Köken etiketi nötr gen (+1/−1); nötr gen dinamikte kullanılmıyor, mutasyon kapalıyken aynen kalıtılıyor.
- Kod yalnızca küçük kod sınaması çıktılarıyla (32×32×8, 4000 adım) ve yapay verilerle sınandı; bu sayılar veri değil, tasarım kararlarında kullanılmadı.
- Taslak kararlar: her gruptan 100 genom, 20 000 adım, üç test göleti (777–779). Eşleşmeler: 0–S (kural 0, Y1), İ–S (kural İ, Y2), 0–İ (iki kuralda da, Y3), kontroller 0–0 ve İ–İ (tohum i ile i+15). Ölçüt Lenski'nin seçilim hızı r (1000 adım başına). Y1–Y2 Holm; Y3 eşdeğerlik sınırı Δ = 0,02 (önerilen; 20 000 adımda payın 0,50'den en çok ~0,60'a kayması). Y4 (S payının zamanla düşmesi) ikincil ve keşif amaçlı.
- Önceki Y4 tanımı ikincil analize taşındı; birincil kararlar Y1, Y2, Y3.
- OSF ön kayıt taslağı: osf_rekabet_metinleri.md. Kilitleme ve kayıt, ana analiz açılmadan önce yapılacak.

**Güncelleme (19 Kasım 2026, 18:30; kullanıcıyla kararlaştırıldı, sonuçlar açılmadan):**
- 2×2 tasarım: 0–S ve İ–S her iki kuralda da çalıştırılır. Yeni öngörüler (ikincil doğrulayıcı aile, ayrı Holm): Y1b (0 > S, kural İ), Y2b (İ > S, kural 0), Y5 (ev sahibi üstünlüğü: r(0vİ|0) − r(0vİ|İ) > 0, tohuma göre eşleştirilmiş). Y5, öğrenme ilerlemesi sinyalinin evrimleşen genomları biçimlendirip biçimlendirmediğini rekabet üzerinden sınar (H2'nin dolaylı ölçümünün tamamlayıcısı).
- Δ = 0,02 sabit. Gürültü pilotu: 0 koşulunun 1–5. tohumlarının genomları rastgele ikiye bölünüp yarıştırılır (5 test göleti). Bu iki yarı arasında gerçek uyum farkı olamaz; pilot yalnızca rastlantı gürültüsünü ölçer ve hiçbir hipotez hakkında bilgi vermez. Test göleti sayısı k = ⌈(1,645·s_gölet/Δ)²/30⌉, 3 ≤ k ≤ 10. k = 10 yetmezse Y3 "bu tasarımla sınanamaz" diye raporlanır, Δ gevşetilmez.
- Kilitli kod (sha256 ilk 16 hane): o6_rekabet.py `b2894b9c11610d3a`, o6_rekabet_analiz.py `02e2e273d5ff7cb2`.
- Gürültü pilotu (20 Kasım 2026, 03:42–03:54): eşleşme ortalamaları 0,0206; 0,0126; −0,0151; 0,0030; 0,0072. Gölet içi gürültü s = 0,0307; gereken k ≈ 1, kullanılacak k = 3 (alt sınır). Ana deneyin 90 koşusu tamamlandı, hiçbiri tükenmedi.

**Sonuçlar (20 Kasım 2026, 09:13; analiz bir kez çalıştırıldı, k = 3, dışarıda kalan eşleşme yok):**

| Öngörü | Sonuç | Karar |
|---|---|---|
| Kontrol 0–0 (kural 0) | Medyan r = +0,013; p = 0,80 | Yanlılık yok |
| Kontrol İ–İ (kural İ) | Medyan r = −0,033; p = 0,39 | Yanlılık yok |
| Y1: 0 > S (kural 0) | 30/30 eşleşmede 0 kazandı; medyan r = +0,369; Holm p = 1,9·10⁻⁹ | **Desteklendi** |
| Y2: İ > S (kural İ) | Medyan r = +0,369; Holm p = 1,9·10⁻⁹ | **Desteklendi** |
| Y1b: 0 > S (kural İ) | Medyan r = +0,369; Holm p = 2,8·10⁻⁹ | **Desteklendi** |
| Y2b: İ > S (kural 0) | Medyan r = +0,369; Holm p = 2,8·10⁻⁹ | **Desteklendi** |
| Y5: ev sahibi üstünlüğü | Medyan fark +0,011; Holm p = 0,136 | Desteklenmedi |
| Y3: 0 ile İ eşdeğer | Kural 0: ortalama r = −0,054, %90 GA [−0,088; −0,022] → farklı. Kural İ: −0,056, [−0,094; −0,018] → belirsiz (üst sınır −Δ'nın hemen içinde) | Desteklenmedi |

Keşif: 0–S eşleşmelerinde S'nin payı ortada (10 000. adım) ve sonda medyan 0,00; her eşleşmede S'nin payı düştü.

**Okuma:**
1. *S her yarışta tamamen elendi.* Dört S eşleşmesinde medyan r'nin aynı çıkması (0,369) bir tavan etkisi: S her eşleşmede tükendiği için r, rakibin ulaştığı nüfus ve tükenen gruba uygulanan 0,5 süreklilik düzeltmesiyle belirleniyor. Bu yüzden r'nin büyüklüğü değil yalnızca yönü anlamlı. K1-c (bilgi–sonuç bağı koparılınca uyum birikmez) rekabette de güçlü biçimde doğrulandı ve sonuç kuraldan bağımsız (Y1b, Y2b).
2. *İ genomları 0 genomlarını yeniyor (Y3'ün tersi).* r negatif olduğu için İ üstün; 0 kuralında güven aralığı tamamen −Δ'nın altında, İ kuralında sınırda. 20 000 adımda bu, 0'ın payının yaklaşık 0,50'den 0,25'e inmesi demek. Y5 desteklenmediği için bu üstünlük kurala bağlı değil, genomun kendisinde.
3. *Çelişki: standart testte İ, 0'dan biraz kötüydü* (kazanç 0,1015'e karşı 0,1083; hayatta kalma 0,85'e karşı 0,93), *ama rekabette İ kazanıyor.* Standart test üremesiz, tek başına ve yeni doğmuş bireylerle yapılıyor; rekabet testi ise üreme, kalabalık ve doğrudan çatışmayı içeriyor. İki ölçüm uyumun farklı yüzlerini ölçüyor: "birey başına kazanç" ile "nüfus içinde yayılma". Bu, modelin "performans zekâ değildir" ilkesinin bir benzerini uyum için de gösteriyor: tek başına performans, rekabetçi uyumu öngörmüyor.
4. *Açık soru (sonradan):* İ genomlarının rekabet üstünlüğü nereden geliyor? Bellekten değil (İ'de bellek kullanımı daha düşük), kurala uyumdan değil (Y5). Adaylar: üreme zamanlaması, hareket, kalabalıkta kaynağa erişim. 0 ve İ genomlarının özellik dağılımları karşılaştırılarak keşif amaçlı incelenecek.

## 14. Son kontrol ve red team (18 Kasım 2026, çalıştırmadan önce)

Model kurallarında, ölçütlerde ve hipotezlerde değişiklik yok. Değişenler yalnızca hız ve raporlama.

| # | Bulgu | Ağırlık | Karar |
|---|---|---|---|
| 1 | `init_state` ve `standard_pond_test` her çağrıda motoru yeniden derliyordu (90 tohum × 3 kip × 3 test tohumu ≈ 810 derleme) | Yüksek (saatler) | Düzeltildi: motor, derlenmiş test fonksiyonu ve kimyasal ısınma önbellekte. Aynı ayarlarla ikinci test 2,9 s → 0,24 s |
| 2 | Kontrol kazancı ≤ 0 olan tohumlar M ölçümünden sessizce düşüyordu | Orta (şeffaflık) | Düzeltildi: analiz her koşulda dışarıda kalan tohum sayısını yazıyor. Dışlama kuralı aynı (§11) |
| 3 | GPU'da toplamalı dağıtma (scatter-add) bit düzeyinde belirlenimci değil; kayıttan devam eden ya da yeniden çalışan tohum aynı sonucu vermeyebilir | Düşük | Kabul: yön yanlılığı yok, tohumlar arası dağılım zaten ölçülüyor. Not düşüldü |
| 4 | float32 ile 10⁶ adımda tuz korunumu kayabilir (41 bin adımda %0,013) | Düşük | İzleniyor: günlükte `salt` alanı var; kayma %1'i geçerse sonuç bildirilir, analiz değiştirilmez |
| 5 | Toplu çalıştırmada tükenen tohum, diğerleri bitene kadar GPU harcar | Düşük | Kabul: sonuçları etkilemez |
| 6 | Test edilen birey sayısı tohuma göre 20–200 arası değişir (yoğunluk farkı) | Düşük | Kabul: M_bellek aynı genom kümesinin kontrol ve sıfırlama kipleri arasında oran; yoğunluk iki kipte aynı |
| 7 | Colab oturumu kapanırsa çalışma durur | Orta (işletme) | Kayıt noktası 50 bin adımda; hücre yeniden çalıştırılınca kaldığı yerden devam eder, biten tohumları atlar |
| 8 | Küçük boyutlu (32×32×8, 4000 adım) uçtan uca deneme sonuçları | — | Yalnızca kod sınaması; bu sayılar veri değildir ve yorumlanmaz |

Uçtan uca deneme: 0, İ, S koşullarında 3'er tohum, kayıt, test, analiz hatasız (108 s, işlemci).

Kilitli sürümler (sha256 ilk 16 hane; §12.4'teki değerlerin yerine geçer):

- o6_jax.py `3003edfee6bbb0a0`
- o6_colab.py `4f4348e66e249c8b`
- o6_analiz.py `c0665e01984f2b19`
- o6_kademe1.py `1cbec5d3da7f0aa3` (değişmedi)

Çalıştırma sırası: (1) dört .py dosyası ve defter Drive/o6 klasörüne, (2) Colab'da GPU çalışma zamanı, (3) hız ölçümü hücresi, çıktısına göre TOPLU, (4) ana döngü, (5) analiz hücresi. `calistirma_bilgisi.json` dosyası sürüm hash'lerini kaydeder; hash yukarıdakilerle uyuşmazsa sonuç kilitli test sayılmaz.

## 15. Çalıştırma sırasında gözlem ve önceden alınan karar (18 Kasım 2026, 19:35; S koşulunun sonuçları açılmadan)

Koşul S'nin ilk grubunda (tohum 1–10) nüfus, 0 ve İ koşullarından belirgin şekilde yüksek seyrediyor ve artıyor. Aynı gün evresinde (200.) 50 bininci adımda 1186–1625, 200 bininci adımda 1348–1927 (0 ve İ'de bu evrede ≈ 800). Ön denemelerde ve küçük uçtan uca denemede S'nin nüfusu daha düşüktü; bu gözlem o beklentiye aykırı.

Analiz kodu değiştirilmeden, sonuçlara bakılmadan alınan kararlar:

1. Çalıştırma durdurulmaz ve hiçbir parametre değiştirilmez.
2. Tavan kuralı (§11) aynen uygulanır: bir koşulda tohumların %30'undan fazlası tavanın %98'ine ulaşırsa o koşulun M sonuçları "tavan etkili" diye raporlanır.
3. S tavana ulaşırsa: H3a (tükenme) ve H3b (standart test kazancı) yine raporlanır, çünkü standart test tavandan bağımsız, yeni bir gölette yapılıyor. Ancak tavanın S'deki seçilim ortamını değiştirdiği ayrıca belirtilir. Kapasitesi artırılmış (ör. 6000) bir S tekrarı, **ayrı ve sonradan eklenmiş** bir test olarak yapılabilir; ana testin yerine geçmez.
4. S'deki yüksek nüfusun nedeni (düşük enerjiyle üreme, yüksek uyku oranı, geçici aşma) analizde sonradan, keşif amaçlı olarak incelenir.

## 16. Son adım: yayın, katkı beyanı ve dış denetim (18 Kasım 2026)

Ana test ve analiz bittikten sonra, sonuç ne çıkarsa çıksın uygulanacak plan.

**16.1 Hedef ve sınırlar**

- Hedef: ALIFE konferansı (ISAL) kısa bildirisi; arXiv'de ön baskı. Kapsamlı sürüm için Artificial Life dergisi ancak duyarlılık analizi ve bağımsız tekrar yapıldıktan sonra.
- Yenilik iddiası sınırlı tutulur: "bellek evrimleşir" bulgusu tek başına yeni değil (Todd & Miller 1991; Soltoggio EPANN; Pontes 2020). Katkı: ön kayıtlı tasarım, A–D bağını koparan S kontrolü, ablasyonlu standart gölet testi.
- Boş sonuç da raporlanır. Pilotlardaki parametre ayarlamaları (§10) ve çalıştırma sırasındaki kararlar (§15) şeffaf biçimde yazılır.

**16.2 Katkı ve yapay zekâ beyanı**

- Yapay zekâ yazar olarak listelenmez (ICMJE, COPE). Kullanımı Yöntem bölümünde açıkça beyan edilir. Taslak beyan: "Simülasyon kodu, istatistiksel analiz planı, literatür taraması ve metnin taslağı Claude (Anthropic, Opus 5.5) ile etkileşimli olarak üretilmiştir. Araştırma sorusu, tasarım kararları ve sonuçların denetimi yazarın sorumluluğundadır. Konuşma kayıtları ve kod istek üzerine paylaşılabilir."
- Katkılar CRediT sistemiyle yazılır. Yazar: kavramsallaştırma, yöntem tasarımı, araştırmanın yürütülmesi, denetim. "Yazılım" rolü yazar adına yazılmaz.
- Yazar, çalışmanın her parçasından sorumludur; bu nedenle kod ve analiz yayından önce bağımsız bir uzmana denetlettirilir (16.4).
- Hedef yerin kendi yapay zekâ politikası gönderimden önce kontrol edilir.
- Künye doğrulaması: zeka_modeli.md §12 "Çok ölçekli ve iki yönlü modeller" alt bölümündeki künyeler bilgiden yazıldı; makalede kullanılmadan önce doğrulanacak.

**16.3 Açık bilim**

- OSF'de ön kayıt sayfası: tasarım belgesi, kilitli kod, sha256 parmak izleri (§14), analiz betiği. Mümkünse analiz açılmadan önce yüklenir; sonra yüklenirse yükleme tarihi açıkça belirtilir.
- Ham sonuç dosyaları (JSON, NPZ) ve konuşma kayıtları paylaşılır.

**16.4 Dış danışma**

- Öncelik: doğrudan dayanılan çalışmaların yazarları (Avida grubu / Ofria laboratuvarı, Michigan State; Soltoggio, Loughborough; Moreno, DISHTINY) ve Türkiye'de evrimsel hesaplama, yapay yaşam, bilişsel bilim alanlarında çalışan öğretim üyeleri; ISAL topluluğu.
- Yaklaşım: sonuçlar çıktıktan sonra kısa ve somut bir e-posta. İçinde kim olunduğu (alan dışı), neyin sınandığı, neden o kişiye yazıldığı, tek küçük bir rica ("tasarımda ciddi bir kusur görüyor musunuz?") ve OSF bağlantısı yer alır. Yapay zekâ kullanımı ilk mesajda belirtilir. İlk mesajda ortak yazarlık istenmez.
- İlgi oluşursa: bağımsız kod ve analiz denetimi, duyarlılık analizi, bağımsız tekrar; katkıya göre ortak yazarlık.

**16.5 Güvenlik notu**

Kademe 1'in kodu ve sonuçları yayımlanabilir; düşük riskli. Modelin yapay zekâ yol haritası kısmı (Kademe 3–4 ve sonrası) için yayın kararı, zeka_modeli.md §11'deki bağımsız güvenlik değerlendirmesine bağlıdır.

## 17. Ön kayıt (18 Kasım 2026, 23:24)

- OSF Registries'e "OSF Preregistration" şablonuyla kaydedildi (OSF Projeleri 16 Kasım 2026'dan beri kapalı olduğu için doğrudan kayıt akışıyla). Ambargo bitişi: 30 Kasım 2027; ambargo erken kaldırılabilir. Lisans CC0 1.0.
- Kayıt anındaki durum: 0, İ ve S'nin 1–10. tohumları bitti (30/90). Hiçbiri tükenmedi; tuz kayması ±%0,31 içinde. Hiçbir sonuç ölçüsü (M_bellek, M_plast, G, d_η) hesaplanmadı ya da görülmedi. Önbilgi düzeyi: "yazarların sınırlı gözlemi analiz kararlarını etkileyemezdi"; tükenme durumunun H3a ile ilgili olduğu açıkça beyan edildi.
- Kayda eklenen dosyalar: o6_deney_tasarimi.md (§16'ya kadarki sürüm), README_OSF.md, o6_jax.py, o6_kademe1.py, o6_colab.py, o6_analiz.py, o6_colab.ipynb. README_OSF.md S çalışırken yazıldı; çelişki durumunda kayıt formundaki önbilgi açıklaması geçerli.
- Kayıt formunda düzeltilen bir yanlış: kayıt noktasından devamın "belirlenimci" olduğu ifadesi düzeltildi (GPU scatter-add bit düzeyinde belirlenimci değil; §14).
- Kayıtta "sonradan" diye işaretlenen keşif analizleri: gün içi nüfus dalgalanmasının genliği ve sıcaklık/ışıkla ilişkisi; S'de yüksek nüfusun nedenleri; tohum numarasına göre eşleştirilmiş karşılaştırmalar.

## 18. Kayıttan sonra eklenen keşif soruları (sonradan; öngörü testi sayılmaz)

- **18.1 Öngörü ve enerji verimliliği (Still ve arkadaşları 2012):** Bellek kullanan (M_bellek yüksek) genomlar standart gölette enerjiyi daha verimli kullanıyor mu? Ölçüm: tohum düzeyinde M_bellek ile G_denetim ve hareket/bakım maliyeti oranı arasındaki ilişki (Spearman). Ana analizden sonra, "sonradan" etiketiyle raporlanır.

## 19. Ana test sonuçları (20 Kasım 2026)

**Kayıt ve sıra:** Ana deneyin ön kaydı 18 Kasım 2026'da OSF'de yapıldı (ambargo 30 Kasım 2027; onaylandı). Rekabet testinin ön kaydı (§13.3) 20 Kasım 2026, 04:15'te, ana analizden önce yapıldı. Analiz 20 Kasım 2026, 04:22'de bir kez çalıştırıldı.

**İşletme sapması:** Kilitli o6_analiz.py, klasördeki çalıştırma bilgisi dosyalarını adı tam olarak `calistirma_bilgisi.json` ise atlıyor; çalıştırıcı ise bu dosyaları `calistirma_bilgisi_<koşul>_<tohum>.json` adıyla yazıyor (uçtan uca denemede tek grup çalıştığı için uyumsuzluk görülmedi). Betik değiştirilmeden, yalnızca 90 sonuç dosyası ayrı bir klasöre (analiz_girdi) kopyalanıp analiz orada çalıştırıldı. Analiz mantığında değişiklik yok.

**Kontroller:** 90/90 koşu tamamlandı. Tavan etkisi: 0/30, 0/30, 0/30. Tükenme: 0/30, 0/30, 0/30. M ölçümünden dışarıda kalan: 0, 0, 0. Tuz kayması ±%0,31 içinde.

**Birincil aile (Holm, α = 0,05):**

| Hipotez | Sonuç | Karar |
|---|---|---|
| H1 (K1-a): 0'da M_bellek > 0 | Medyan 0,006; ham p = 0,052; Holm p = 0,105 | Desteklenmedi |
| H3a (K1-c): S'de tükenme 0'dan fazla | 0/30 ile 0/30; p = 1 | Sınanamadı (hiç tükenme yok) |
| H3b (K1-c): S'de standart kazanç 0'dan düşük | Ham p = 3,9·10⁻⁶; Holm p = 1,2·10⁻⁵ | **Desteklendi** |
| K1-c | H3b desteklendi | **Desteklendi** |

**H2 (eşdeğerlik, ±0,05):** M_bellek(İ) − M_bellek(0) için %90 bootstrap GA [−0,148; −0,037]. Önceden belirlenmiş kurala göre **belirsiz**. Aralık tamamen sıfırın altında: İ'de bellek kullanımı 0'dan düşük (İ medyanı −0,015). Bu yön öngörülmemişti; sonuç değil, sonradan gözlem olarak raporlanır.

**İkincil (keşif, düzeltmesiz):**
- M_plast negatif: 0'da medyan −0,136, İ'de −0,124. Yaşam boyu plastisite dondurulunca kazanç yaklaşık %13 artıyor; plastisite bu ortamda zararlı.
- d_η = |η| − |nötr| negatif: 0'da medyan −0,226 (p = 0,023), İ'de −0,315 (p = 0,026). Seçilim plastisitenin büyümesini frenliyor (ayrıntı: aşağıdaki ek keşif analizleri).
- Işıkla üretime geçen tohum: 0/30, 0/30, 0/30.
- Uyku oranı medyanı: 0'da 0,01, İ'de 0,01, S'de 0,57.

**Sonradan yapılan keşif bakışı (son popülasyonlar, hipotez testi değil):**

| Koşul | Kimyasal pay | Işık | Leş | Avcılık | En alttaki iki katmanda bulunma |
|---|---|---|---|---|---|
| 0 | 0,995 | 0,000 | 0,003 | 0,000 | %92 |
| İ | 0,994 | 0,000 | 0,004 | 0,000 | %90 |
| S | 0,981 | 0,002 | 0,008 | 0,001 | %79 |

S'deki ışık payı (0,002) biyolojik olarak önemsiz ve test edilmedi; seçilimin olmadığı koşulda başlangıç değerleri etrafındaki kaymayla uyumlu.

**Yorum (sonradan; yeni öngörülerle sınanmalı):**
1. 0 ve İ'de seçilim güçlü çalıştı: canlılar kayanın dibinde toplanmış, neredeyse tamamen kimyasal üretici, hareketsiz ve uykusuz. Gereksiz olan her şey (plastisite, hareket, uyku) bastırıldı. S'de bağ koparıldığı için bu biçimlendirme olmadı (dağınık konum, %57 uyku, düşük kazanç). H3b'nin ölçtüğü şey, seçilimin bilgi–sonuç bağına bağımlılığıdır.
2. Bellek bu ortamda işe yaramıyordu: kaynak sabit, yeri sabit, niş sıcaklık değişiminden korunaklı. Bu, kısmen tasarım seçimlerimizden kaynaklandı: canlılar kimyasal üretici olarak başladı (kimyasal +2, ışık −1) ve kayanın dibine yerleştirildi. H1'in başarısızlığı geçerli kalır, ama kapsamı bu ortamla sınırlıdır: deney belleğin yararlı olduğu bir durumu sınamadı.
3. Literatürle uyum: öğrenme, ortam orta düzeyde öngörülebilir biçimde değiştiğinde seçilir; sabit ortamda öğrenme maliyettir (Stephens 1991; Dunlap ve Stephens 2009). Plastisitenin bastırılması bununla uyumlu.
4. Gerileyen program uyarısı: 2 ve 3 numaralı açıklamalar, H1'in başarısızlığını yamamak için değil, yeni ve önceden kaydedilecek bir öngörüye çevrilmek için yazıldı (zeka_modeli.md, Ö17).
5. İ'de belleğin daha az kullanılması, öğrenme ilerlemesi sinyalinin bu ortamda zararlı olan plastisiteyi artırmasıyla açıklanabilir (sonradan yorum). Rekabet testindeki Y5 bağımsız veri sağlayacak.

**Ek keşif analizleri (20 Kasım 2026, 04:57; o6_kesif.py; sonradan, hipotez testi değil):**

- *Kayıt hatası (kuşak süresi):* Özet kayıttaki kuşak süresi alanı (gen = rep_age_sum / rep_n) 0 ve İ'de negatif çıktı (−978, −1083). Neden: ebeveyn yaşlarının birikimli toplamı (rep_age_sum) 32 bitlik tamsayıda tutuluyor ve 1 milyon adımda taşıyor. S'deki değer (562) de güvenilir değil (taşma birden fazla kez olmuş olabilir). Bu alan yalnızca kayıtta kullanılıyor; simülasyonun dinamiğini, kilitli analizi ve hipotez sonuçlarını etkilemiyor. Kuşak sayısı başka yoldan (toplam doğum / ortalama nüfus) hesaplanacak. Yeni ortam modülünde bu sayaç 64 bit ya da kayan noktalı tutulacak; kilitli Kademe 1 motoru değiştirilmez.
- *Etki büyüklükleri (medyanlar):* standart kazanç 0'da 0,1083, İ'de 0,1015, S'de 0,0660 (S, 0'dan yaklaşık %39 düşük). Bellek sıfırlanınca: 0'da %2 düşüş, İ'de %6 artış, S'de %4 düşüş. Plastisite dondurulunca: 0'da %13, İ'de %12 artış, S'de değişim yok. Testte hayatta kalma: 0'da 0,93, İ'de 0,85, S'de 0,70. İ'nin kazancı ve hayatta kalması 0'dan biraz düşük (keşif; test edilmedi).
- *S'de kazanç ve uyku:* S tohumları arasında kazanç ile uyku oranı negatif ilişkili (Spearman ρ = −0,46, p = 0,010). S'deki düşük kazancın bir kısmı, seçilim olmadan yüksek kalan uyku eğiliminden geliyor.
- *Plastisitenin zaman içinde seyri:* |η| ve |nötr| ikisi de başlangıçtaki 0'dan uzaklaşıyor (mutasyonla kayma). İlk 50 bin adımda birbirine yakınlar; 200 bin adımdan sonra |η| nötrün belirgin şekilde altında kalıyor (1 milyonda 0'da 0,805'e karşı 1,170; İ'de 0,654'e karşı 1,033). Düzeltme: seçilim plastisiteyi sıfıra itmiyor, büyümesini frenliyor. |η| hâlâ kayda değer büyüklükte, ama plastisite testte zararlı (dondurmak kazancı artırıyor); mutasyon–seçilim dengesiyle uyumlu.
- *S'deki dalgalanma:* Nüfus ile birey başına doğum oranı arasında ilişki yok (ρ = −0,12); doğum sayısıyla görülen güçlü ilişki (0,79) nüfusun kendisinden kaynaklanan mekanik bir ilişkiydi. Uyku değişimi ile nüfus değişimi yalnızca aynı zaman diliminde ilişkili (gecikme 0'da ρ = 0,39; ±3 ve ±6 binlik gecikmelerde ≈ 0). Hangisinin önce geldiği bu çözünürlükte ayrışmıyor; neden belirsiz.

**Ek keşif analizleri 2 (26 Kasım 2026; o6_kesif2.py; sonradan, düzeltmesiz):**

- *Kuşak sayısı* (toplam doğum / ortalama nüfus; taşan kayıt alanı kullanılmadan): 0'da medyan 1880 (1756–2033), İ'de 1860 (1729–1982), S'de 1097 (952–1280). Kuşak süresi 0 ve İ'de yaklaşık 535 adım, S'de 911 adım (S'de uyku ve düşük kazanç üremeyi yavaşlatıyor).
- *0 ile İ, son 100 bin adım (medyan; 12 karşılaştırma, düzeltmesiz):* Nüfus, uyku, beslenme payları, |η|, birey başına doğum ve öldürme farksız. Farklı olanlar: birey başına enerji İ'de yüksek (4,83'e karşı 4,70; p = 0,002; 12 karşılaştırma için Bonferroni sınırı 0,004'ün altında); η'nın işareti 0'da negatif (−0,42), İ'de pozitif (+0,45; p = 0,093, zayıf). Standart testte İ'nin kazancı (p = 0,023) ve hayatta kalması (p = 0,008) düşük.
- *Yorum (açık soru):* İ'nin rekabet üstünlüğünü doğum ya da avlanma oranı açıklamıyor. Adaylar: (a) İ canlılarının aynı nüfusta daha çok enerji biriktirmesi (kalabalıkta kaynağa erişimin daha iyi olması); (b) plastisitenin yönünün farklı olması (0'da ters, İ'de düz Hebb öğrenmesi). Rekabet testinde herkes aynı başlangıç enerjisiyle başladığı için (a) birikmiş bir rezerv değil, davranış farkı olmalı. Hangisinin etkili olduğu, hedefli bir rekabet çeşitlemesiyle (ör. plastisite dondurulmuş rekabet) sınanabilir.

**Sıradaki deney (tasarım aradan sonra):** Ortam, belleğin çözeceği bir sorun içermeli. Adaylar: (a) belirli ritimle açılıp kapanan birden fazla kaynak noktası; (b) tarafsız başlangıç (ışık ve kimyasal pay dengeli, rastgele konum); (c) yüzeyde ışık ve tuz, dipte kimyasal enerji (dikey göç; O9). Öngörü taslağı (Ö17): kaynak orta düzeyde öngörülebilir biçimde değişirse M_bellek > 0 olur ve plastisite bastırılmaz; tamamen sabit ya da tamamen rastgele değişimde olmaz.

**Rekabet testi:** 20 Kasım 2026, 04:17'de başlatıldı (k = 3); sonuçları ayrıca raporlanacak.

## 20. Taslak: Kademe 1b, belleğin evrimine zemin hazırlayan ortam (20 Kasım 2026; Ö17)

> **Not (26 Kasım 2026):** Bu taslağın koşulları, ortamı ve Ö17 biçimi §22 ve §24'te değiştirildi. Güncel 1b tasarımı için §24.11'e bakın.

### 20.1 Ana ilke: bellek ne zaman işe yarar?

Bellek, ancak gereken bilgi şu anki duyularda **yoksa** ama geçmişte **vardıysa** işe yarar (kısmi gözlenebilirlik). Kademe 1'de gereken her şey o anki yerel duyudan okunabiliyordu (kimyasal derişim, ışık, sıcaklık). Bu yüzden bellek gereksizdi.

Öğrenmenin evrimi literatürü (Stephens 1991; Dunlap ve Stephens 2009) iki zaman ölçeğini ayırır:

| | Kuşaklar arası değişim yok | Kuşaklar arası değişim var |
|---|---|---|
| **Yaşam içinde düzenli** | Davranış genoma yazılır (öğrenmeye gerek yok) | **Öğrenme seçilir** |
| **Yaşam içinde düzensiz** | Davranış genoma yazılır | Öğrenme işe yaramaz (bilgi güvenilmez) |

Bizdeki iki ölçüm bu iki ölçeğe karşılık gelir:
- **Yinelemeli bellek (M_bellek):** Son onlarca adımın bilgisini tutar. Kısa süreli gizli durum için gerekir.
- **Plastisite (M_plast):** Yaşam boyu öğrenme. Bir kuşaktan diğerine değişen ama yaşam içinde düzenli olan bilgi için gerekir.

### 20.2 Ortam: kesintili kaynaklar

- **Kaynaklar:** Tek ve sürekli kaya yerine K = 4 kaynak noktası, göletin dibinde birbirinden uzak konumlarda. Her an yalnızca biri etkin; sıra döngüsel (1 → 2 → 3 → 4 → 1).
- **Dönem:** Her kaynak P adım boyunca etkin kalır. P, bir yaşam süresinden (700–1100 adım) kısa ama tepki süresinden uzun seçilir, örneğin 200 adım.
- **Gizli bilgi:** Kimyasal yavaş yayıldığı için yeni açılan kaynağın izi uzak bir canlıya geç ulaşır. "Sırada hangi kaynak var ve ne zaman açılacak?" bilgisi o anki duyuda yok, ama geçmiş deneyimden çıkarılabilir.
- **Kuşaklar arası değişim:** Kaynakların konumu her R adımda (ör. 5000; birkaç kuşak) rastgele yeniden dağıtılır. Böylece konumlar genoma yazılamaz; yaşam içinde öğrenilmesi gerekir.
- **Tahmin edilebilirlik ayarı (bağımsız değişken):** Dönem süresine σ oranında rastgele sapma eklenir. σ = 0 tamamen düzenli, σ yüksek tamamen rastgele.

### 20.3 Koşullar (Ö17 sınaması)

| Koşul | Ortam | Beklenen M_bellek | Beklenen M_plast |
|---|---|---|---|
| E0 (sabit) | Tek, sürekli kaynak (Kademe 1'in karşılığı; kontrol) | ≈ 0 | ≤ 0 |
| E1 (düzenli) | 4 kaynak, σ küçük | > 0 | > 0 (konumlar R'de değiştiği için) |
| E2 (orta) | 4 kaynak, σ orta | > 0, belki E1'den küçük | > 0 |
| E3 (rastgele) | 4 kaynak, sıra ve süre rastgele | ≈ 0 | ≈ 0 |

Öngörü biçimi: **ters U.** Bellek kullanımı sabit ortamda yok, düzenli ve orta değişimde var, tamamen rastgele değişimde yine yok. Ek bir kontrol: R = ∞ (konumlar hiç değişmiyor) ile E1 karşılaştırılırsa, plastisitenin kuşaklar arası değişime bağlı olduğu ayrıca sınanır.

### 20.4 Düzeneğin doğrulanması: pozitif ve negatif kontrol (evrimden önce)

Kademe 1'den çıkan ders: ölçüm aracımızın, bellek gerçekten yararlıyken onu algılayabildiğini **önceden** göstermeliyiz. Aksi halde M_bellek ≈ 0 sonucu, "bellek evrimleşmedi" mi yoksa "ölçüm göremedi" mi, ayırt edilemez.

- **Pozitif kontrol:** Her ortamda, aynı ağ yapısı ekolojiden bağımsız olarak doğrudan görev başarısına göre optimize edilir (evrim stratejisi; nüfus, rekabet ve üreme yok). Optimize edilmiş ağların M_bellek değeri ölçülür. E1 ve E2'de M_bellek > 0 çıkmalı. Çıkmazsa ortam belleği ödüllendirmiyor demektir; ortam yeniden tasarlanır, evrim deneyine geçilmez.
- **Negatif kontrol:** E0'da optimize edilmiş ağlarda M_bellek ≈ 0 çıkmalı. Çıkmazsa ölçüm yanlı demektir.
- **Bilgi ölçümü:** Her ortamda, sıradaki kaynağın kimliğinin (a) yalnızca o anki duyudan, (b) son T adımın duyularından ne kadar tahmin edilebildiği hesaplanır (karşılıklı bilgi). Bellek ancak (b) (a)'dan belirgin şekilde büyükse işe yarar. Bu, ortamın gizli bilgi içerdiğinin doğrudan kanıtıdır.
- **Standart test:** Test göletleri, kaynak geçişlerini mutlaka içerecek uzunlukta olur (ör. en az 3 dönem). Kademe 1'deki 3000 adımlık test bunun için yeterli; ama test geçiş anına denk gelecek biçimde ayarlanır.

### 20.5 Başlangıç ve diğer değişiklikler

- **Tarafsız başlangıç:** Işık ve kimyasal payları dengeli (ör. ikisi de 0), konumlar rastgele. Hangi enerji yolunun seçileceği evrime kalır.
- **Ana motor (o6_jax.py) değiştirilmez:** Ortam modülü yeni bir dosyada (o6_jax_e.py) yazılır; Kademe 1 kodu kilitli kalır.

### 20.6 Sıra (bir adım öbürünü gerektiriyor; geri dönüş olmasın diye)

1. Ortam modülünün kodu ve küçük ölçekli sınaması.
2. Bilgi ölçümü (20.4): ortamın gizli bilgi içerdiğini göster.
3. Pozitif ve negatif kontrol (20.4): ölçüm aracının belleği görebildiğini göster.
4. Yaşanabilirlik pilotu: yalnızca nüfus yaşıyor mu diye ayar; bellek ölçümlerine bakılmaz.
5. Ön kayıt (Ö17 hipotezleri, koşullar, testler, dışlama kuralları).
6. Ana çalıştırma: 4 ortam koşulu × 20 tohum (laptopta yaklaşık 32 saat; R = ∞ kontrolüyle 40 saat).
7. Analiz.

### 20.7 Açık kararlar

- K (kaynak sayısı), P (dönem), R (yeniden dağıtım aralığı) ve σ düzeyleri: 2. ve 3. adımların sonuçlarına göre, ön kayıttan önce sabitlenecek.
- Rekabet testinin (§13.3) sonuçları, özellikle Y5, bu tasarımı etkileyebilir; ön kayıt rekabet sonuçları görüldükten sonra yazılırsa bu açıkça belirtilecek.

## 21. Taslak: uzun süre ve basamaklı ortam (20 Kasım 2026)

### 21.1 Uzun süre devamı (keşif; mevcut ortam, mevcut motor)

> **Gözlem (26 Kasım 2026, 600 bin adım):** Nüfuslar her 300 bin adımda bir bütün tohumlarda birlikte yükselip düşüyor (~1100 / ~880 / ~800). Neden: kayıt aralığı (100 bin) gün uzunluğunun (300 adım) katı değil; kayıt noktaları sırayla şafak (adım mod 300 = 0), gündüz (100) ve geceye (200) denk geliyor. Bu bir eğilim değil, gün içi nüfus salınımının örnekleme kayması (aliasing). Sonraki koşularda kayıt adımı gün uzunluğunun katı seçilir ya da bir gün boyunca ortalama alınır. Uzun koşunun analizi aynı evreye düşen kayıtlarla yapılır.

> **Ara durum ve süre önerisi (26 Kasım 2026, 18:12; ek 1,2 milyon adım):** 0/10 tohumda geçiş; ışık payı bir tohumda 0,001 düzeyinde sabit (artış yok), diğerlerinde 0. Bu, mutasyon–seçilim dengesiyle uyumlu: ışığa ayrılan pay seçilimle sürekli temizleniyor. Toplam yaklaşık 4100 kuşak (ana test + devam; ~535 adım/kuşak). Değerlendirme: Kademe 1 motorundaki tasarım kaynaklı engeller (göz lekesi yok, fotosentetiklere iki kat hareket bedeli, dipte zayıf ışık, dışbükey pay) uyum vadisini derinleştiriyor; küçük nüfusta (~900) vadiden tünelleme olasılığı kuşak başına çok düşük, süreyi uzatmak bunu yalnızca doğrusal artırıyor. 9 milyon adıma kadar sürdürmek (~30 saat daha ekran kartı) büyük olasılıkla "0/10" sonucunu değiştirmeyecek. Aynı soruyu K1-R (engeller kaldırılmış) ve Ö18 (rampa) daha iyi yanıtlıyor. **Öneri (sonradan geri çekildi, aşağıdaki karara bakın):** koşuyu ek 2 milyon adımda (toplam ~5600 kuşak; özgün sürenin iki katı ek) bitirmek. Bu, sonuç görüldükten sonra yapılan bir süre değişikliğidir; keşif koşusu olduğu ve önceden yazılan beklenti (en çok 1/10) aynen değerlendirileceği için kabul edilebilir, ama raporda sapma olarak açıkça yazılır.

> **Karar (27 Kasım 2026, 00:25; kullanıcıyla): koşu planlandığı gibi 9 milyona kadar sürdürülüyor; sapma yok.** 23:53'te verilen "bir sonraki kayıt noktasında durdur" önerisi uygulanmadan geri çekildi. Gerekçe: (1) Veri tek başına kalan sürede geçişi dışlamıyor. Hiç olay görülmeyen ~160 bin tohum-kuşak (uzun koşu ~67 bin + ana testin 0 ve İ koşulları), "üç kuralı"yla tohum-kuşak başına geçiş oranının yalnızca < ~2·10⁻⁵ olduğunu söylüyor (%95). Kalan ~120 bin tohum-kuşakta en az bir geçişin olasılığı, oran bu sınırdaysa ~%90, onda biriyse ~%20. "Olası değil" yargısı yalnızca mekanizma tahminine (seçilimle temizlenen ışık payı, ara basamakları kötü uyum vadisi) dayanıyordu ve nicel değildi. (2) Ekran kartına acil ihtiyaç yok; sonraki ağır işlerin betikleri henüz yazılmadı. (3) Planlanan uzunlukta bitirmek, sonuç görüldükten sonra süre değiştirme sapmasını ortadan kaldırıyor. Tek maliyet dizüstünün ısısı (86 °C civarı; 90 °C'yi sürekli aşarsa durdurulacak). 2,6 milyon ek adımdaki durum: 0/10 geçiş; ışık payı 1, 3 ve 7. tohumlarda 0–0,001 arasında; nüfuslar gün evresine göre ~800 / ~900 / ~1100, eğilim yok. Beklenen bitiş: 28 Kasım gece yarısı civarı. Analiz betiği düzeltmesi: Kademe 1 kayıtlarında derinlik alanı olmadığı için o sütun uyku oranıyla değiştirildi (o6_uzun_analiz.py, sha256 b867beefdfa6d21a).

**Soru:** Kademe 1'deki durağanlık (saf kimyasal üretim, dipte yığılma) süre uzayınca bozulur mu? Özellikle ışıkla üretime geçiş olur mu?

**Kurulum:** 0 koşulunun 1–10. tohumlarının son popülasyonları (genom ve konum) yeni bir göletle başlatılır ve 9 milyon adım daha evrimleşir (toplam 10 milyon). Kayıt noktaları tamamlanan koşularda silindiği için kesintisiz devam mümkün değil; ortam alanları yeniden kurulur (kısa bir geçiş etkisi). Kod: o6_uzun.py (ana motor değişmedi). Süre: laptopta yaklaşık 36 saat; kiralık bir RTX 4090'da 6–8 saat.

**Önceden yazılan beklenti (sonuçtan önce, 20 Kasım 2026, 04:55):** 10 tohumdan en çok 1'inde ışıkla üretime geçiş olur (ışık payı > 0,5). Gerekçe: geçiş bir uyum vadisi gerektiriyor (uzmanlaşmayı ödüllendiren dışbükey verim, dipte zayıf ışık, enerji payı ile yukarı yönelimin birlikte değişme zorunluluğu). Karşı argüman: kalabalık kaya ve boş ışık nişi, nadir mutantları güçlü biçimde ödüllendirebilir (2B Pilot 2'de geçiş olmuştu). Bu bir keşif çalıştırmasıdır; ön kayıtlı bir hipotez testi değildir.

#### Sonuç (28 Kasım 2026, 02:31; keşif, ön kayıtlı test değil)

Koşu planlandığı gibi 9 milyon ek adımda bitti (2088 dk, sapma yok). Toplam yaklaşık 10 milyon adım, ~18.700 kuşak (~535 adım/kuşak); uzun koşuda 10 tohum × ~16.800 kuşak.

| Tohum | Son N | Işık payı (son) | Işık payı (en yüksek) | Uyku | \|η\| − \|nötr\| |
|---|---|---|---|---|---|
| 1 | 1086 | 0,000 | 0,001 | 0,000 | −2,046 |
| 2 | 1065 | 0,000 | 0,001 | 0,000 | −2,286 |
| 3 | 1081 | 0,000 | 0,001 | 0,000 | −3,001 |
| 4 | 1109 | 0,000 | 0,000 | 0,023 | −2,280 |
| 5 | 1079 | 0,000 | 0,000 | 0,000 | −1,318 |
| 6 | 1123 | 0,000 | 0,000 | 0,004 | −0,444 |
| 7 | 1073 | 0,000 | 0,001 | 0,000 | −2,793 |
| 8 | 1078 | 0,000 | 0,000 | 0,002 | −1,983 |
| 9 | 1094 | 0,000 | 0,000 | 0,003 | −3,742 |
| 10 | 1081 | 0,000 | 0,001 | 0,001 | −5,064 |

- **Işıkla üretime geçiş: 0/10.** Önceden yazılan beklenti (en çok 1/10) tuttu.
- **Oran sınırı:** Ana testin 0 ve İ koşulları (~112 bin tohum-kuşak) ile uzun koşu (~168 bin) birlikte ~280 bin tohum-kuşakta olay yok. Üç kuralıyla oran < ~1,1·10⁻⁵ / tohum-kuşak (%95). Bu sınır iyimserdir: aynı tohumun ardışık kuşakları bağımsız deneme değildir.
- **Düzeltme (kayıt için):** 27 Kasım kararındaki "~%90" bir öngörü değil, koşullu bir senaryoydu: oran üç kuralının üst sınırındaysa kalan sürede en az bir geçişin olasılığı. Gözlenen sıfır, oranın bu sınırın çok altında olmasıyla tutarlı.
- **Yorum (sonradan):** Ara basamaklar zararlı: dipte ışık yüzeyin ~%4,5'i, dışbükey enerji paylaşımı, ışık yönü algısı yok, iki kat hareket bedeli (§22.4b). Seçilim ışık payını her kuşak temizliyor. Tek gözlenen geçiş iki boyutlu ön denemede, seçilimin en zayıf olduğu S koşulundaydı. Bu engellerin etkisini K1-R ve Ö18 doğrudan sınayacak.
- **Plastisite (keşif):** |η| − |nötr| her tohumda eksi; ortanca ~−2,3 (1 milyonda −0,23). Nötr gen sürüklenmeyle büyümeyi sürdürürken plastisite geni geride kalıyor; seçilimin plastisiteyi frenlemesi 10 milyon adımda da sürüyor.
- Uyku neredeyse yok (0–0,023).

### 21.2 Basamaklı ortam: yüzeyden dibe uzanan kaya (Ö18)

**Fikir (kullanıcı):** Kaya yalnızca dipte değil, yüzeyden dibe uzanan geniş bir yüzeye sahip olursa, kimyasal üretici sığ bölgelerde de yaşayabilir. Sığ bölgede ışık da bol olduğu için, karışık beslenme (kimyasal + ışık) ara bir basamak olur ve uyum vadisi sığlaşır.

**Kurulum:** Kayanın şekli bir rampa: göletin bir kenarı boyunca, yüzeyden (z = 0) dibe (z = 31) eğimle inen bir yüzey. Toplam kimyasal akış Kademe 1'deki kayayla aynı tutulur (karşılaştırılabilirlik); akış rampa yüzeyine eşit dağıtılır.

**Tasarım (2 × 2):** kaya şekli (dip / rampa) × başlangıç (kimyasal üretici / tarafsız). Tarafsız başlangıç Kademe 1b ile ortak (§20.5).

| No | Öngörü | Çürütücü sonuç |
|---|---|---|
| Ö18-a | Rampada ışıkla üretime geçen tohum oranı dip kayadan yüksektir | Oranların farksız ya da ters çıkması |
| Ö18-b | Rampada karışık beslenen canlılar (ışık payı 0,2–0,8) görülür ve sığ bölgelerde yoğunlaşır | Karışık beslenmenin görülmemesi ya da dipte toplanması |
| Ö18-c | Rampada dikey dağılım dip kayadan belirgin şekilde geniştir | Dikey dağılımın farksız çıkması |
| Ö18-d | Tarafsız başlangıç, iki kaya şeklinde de ışıkla üretime geçişi artırır | Başlangıcın etkisiz çıkması |

**Ortam modülü:** Kademe 1b (§20) ile birlikte tek bir yeni modülde yazılır (o6_jax_e.py): yapılandırılabilir kaya şekli (dip, rampa, birden fazla nokta), kesintili kaynaklar, tarafsız başlangıç. Kademe 1 motoru kilitli kalır.

### 21.3 Sıra

1. Rekabet testi biter (yaklaşık 09:15).
2. Uzun süre devamı başlatılır (laptopta ~36 saat ya da bulutta). Mevcut motorla çalıştığı için yeni modülü beklemez.
3. Yeni ortam modülü yazılır ve sınanır (Kademe 1b ve rampa ortak).
4. Kademe 1b için bilgi ölçümü ve pozitif/negatif kontrol (§20.4); rampa için yaşanabilirlik pilotu.
5. Ö17 ve Ö18 için ön kayıt; ana çalıştırmalar.

## 22. Kod öncesi teknik inceleme ve red team (26 Kasım 2026): §20 tasarımının düzeltilmesi

Kod yazılmadan önce §20'deki tasarım, mevcut canlı mimarisiyle karşılaştırıldı. Üç ciddi sorun bulundu.

### 22.1 Bulunan sorunlar

**Sorun 1: Canlılar uzamsal bellek kullanamaz.** Canlıların duyuları yalnızca bulundukları hücreyi okuyor: besin, kimyasal, sıcaklık, ışık, kendi enerjisi, atık, son adımdaki enerji değişimi. Konumlarını ve yönlerini algılamıyorlar. Hareket "koş ve yuvarlan" biçiminde: bir yönde ilerliyor, ara sıra rastgele yeni bir yöne dönüyorlar. Bu mimaride "sıradaki kaynak şu köşede" bilgisi hiçbir işe yaramaz, çünkü canlı o köşeye nasıl gideceğini bilemez. §20.2'deki "dönüşümlü dört kaynak" tasarımı, canlının sahip olmadığı bir yeteneği (yön bulma) ölçerdi. Sonuç ne çıkarsa çıksın, yorumlanamazdı.

**Sorun 2: Girdilerde zaten yerleşik bir bellek var.** Girdilerden biri, bir önceki adımdaki enerji değişimi (dE_prev). Bu, tek adımlık bir zaman karşılaştırması sağlıyor: "son adımda durumum iyileşti mi?" Bakteri kemotaksisinin en basit biçimi, yinelemeli bellek olmadan, yalnızca bu girdiyle yapılabilir. Kademe 1'deki bellek sıfırlama testi yalnızca yinelemeli durumu (h) sıfırlıyordu, bu girdiyi değil. Kademe 1 için bu bir sorun yaratmadı (canlılar hareket etmiyordu), ama yeni deneyde belleğin değerini olduğundan düşük gösterebilir. Bu sınırlılık Kademe 1 raporunda da belirtilecek.

**Sorun 3: Kesintili tek kaynakta zamanlama belleği gerekmeyebilir.** Uyuyan canlının ağı çalışmaya devam ediyor; kimyasal geri gelince uyanabiliyor. Kaynağın açılış anını önceden bilmek ancak küçük bir avantaj sağlar. Bu tasarım zayıf bir sınama olur.

### 22.2 Önerilen düzeltme: hareket eden kaynak ve kemotaksis

Mevcut mimariyle belleğin gerçekten işe yarayacağı, biyolojide iyi belgelenmiş bir durum var: **gürültülü ortamda kemotaksis**. E. coli bir yönde yüzerken derişimin artıp artmadığını birkaç saniye boyunca toplayarak karar veriyor. Tek ölçüm gürültülü olduğu için zaman içinde toplamak gerekiyor; bu, kısa süreli bir bellek (Berg ve Brown 1972; Segall ve arkadaşları 1986).

- **Ortam:** Kimyasal kaynak tek, ama yer değiştiriyor. Sığ bir eğim ve duyu gürültüsü, tek adımlık karşılaştırmayı güvenilmez kılıyor.
- **Tahmin edilebilirlik ayarı (Ö17'nin bağımsız değişkeni), kaynağın hareketi:**
  - E0, sabit: Kademe 1'in karşılığı, kontrol.
  - E1, yavaş sürüklenme: eğim kalıcı, izlenebilir. Belleğin en çok işe yaradığı durum.
  - E2, orta sürüklenme.
  - E3, rastgele sıçrama: kaynak sık sık uzak ve rastgele bir yere atlıyor. Eğim kalıcı olmadığı için bellek işe yaramıyor.
- **Öngörü (ters U):** M_zaman ≈ 0 (E0), > 0 (E1, E2), ≈ 0 (E3).
- **Bellek ölçümü:** İki düzeyde ölçülür. M_h yalnızca yinelemeli durumu sıfırlar; Kademe 1 ile karşılaştırılabilir. M_zaman ise yinelemeli durumu ve enerji değişimi girdisini birlikte sıfırlar, yani tüm zaman bilgisini kaldırır. Birincil ölçü M_zaman olur; ön kayıtta kesinleşir.
- **Alternatif:** Enerji değişimi girdisini bu deneyde tamamen kaldırmak. Daha temiz, ama mimariyi Kademe 1'den farklılaştırır. Karar ön kayıttan önce verilecek.

### 22.3 Yaşam boyu öğrenme (plastisite) ayrı bir sınama gerektirir

Kemotaksis kısa süreli belleği sınar, yaşam boyu öğrenmeyi değil. Yaşam boyu öğrenmenin değerli olduğu durum farklı: yaşam içinde düzenli, ama kuşaktan kuşağa değişen bir bilgi. Örneğin iki kimyasal var ve hangisinin besin, hangisinin zehir olduğu birkaç kuşakta bir yer değiştiriyor (Dunlap ve Stephens 2009'daki deneysel evrimin karşılığı). Kapsamı yönetilebilir tutmak için sıra şöyle: önce **1b-bellek** (kemotaksis), sonra **1b-öğrenme** (değişen besin değeri). Bu, tutumluluk ilkesiyle de uyumlu.

### 22.4 Modülün içeriği (o6_jax_e.py; Kademe 1 motoru kilitli kalır)

1. **Kaynak geometrisi:** dip (Kademe 1), rampa (Ö18) ve hareket eden kaynak (1b). Toplam kimyasal akış her durumda aynı.
2. **Hareket kuralları:** sabit, sürüklenme (hız parametresi), sıçrama (oran parametresi).
3. **Tarafsız başlangıç:** ışık ve kimyasal payları dengeli, konumlar rastgele.
4. **Bellek sıfırlama seçenekleri:** M_h ve M_zaman.
5. **Kuşak sayacı:** Kayıt aralığı başına toplanıp sıfırlanacak; taşma olmaz.
6. **Ek kayıtlar:** açlıktan ölüm sayısı (S'deki dalgalanma sorusu için), kaynağa uzaklık dağılımı.
7. **Standart test:** Kaynak hareketini içerecek; test süresi en az birkaç hareket dönemi.

### 22.4b Kullanıcıyla alınan kararlar (26 Kasım 2026)

**Fotosentez önündeki tasarım kaynaklı engeller (Kademe 1 sınırlılığı, raporda yazılacak):** (1) Canlılar ışığın yönünü algılamıyor. (2) Dipte ışık yüzeyin ~%4'ü; bir katmanlık yükselişte ışık artışı (~0,005) duyu gürültüsünün (0,1) yirmide biri; zaman karşılaştırmasıyla yön bulmak imkânsız. (3) Fotosentetiklerin hareket bedeli iki kat (photo_move_penalty = 1; ön denemelerde istilayı önlemek için eklenmişti). (4) Uzmanlaşmayı ödüllendiren dışbükey enerji paylaşımı. Kademe 1'deki "ışıkla üretime geçiş 0/30" sonucu bu engellerle birlikte okunmalı.

**Karar 1: Işık yönü girdisi ve kaldırma kuvveti çıkışı eklenir.**
- *Işık yönü girdisi (göz lekesi):* Canlının o anki gidiş yönündeki komşu hücre ile bulunduğu hücre arasındaki ışık farkı, duyu gürültüsüyle. Biyolojik dayanak: siyanobakterilerin hücreyi mercek olarak kullanması (Schuergers ve arkadaşları 2016); tek hücreli alglerde göz lekesi.
- *Kaldırma kuvveti çıkışı (gaz kesecikleri):* Ağın yeni bir çıkışı, yön değiştirirken yukarı ya da aşağı seçilme olasılığını kaydırır. Biyolojik dayanak: siyanobakterilerde gaz keseciklerinin denetimi (Walsby 1994).
- *Kimyasal için uzamsal yön algısı eklenmez:* bakteri boyutunda bir hücre kimyasal derişim farkını uzamsal olarak algılayamaz (Berg ve Purcell 1977); kimyasal yalnızca zaman içinde karşılaştırılarak izlenebilir. Bu, bellek deneyinin geçerliliğini korur.
- *Kademe 1'in yeni mimariyle kısa tekrarı (Kademe 1-R):* 0, İ, S koşulları, küçük ölçekte ve kısa sürede (ör. 10 tohum, 300 bin adım), keşif amaçlı. Sonuçlar ilk Kademe 1 ile karşılaştırılır; gerekirse tam tekrar ayrı bir ön kayıtla yapılır.

**Karar 2: Uyku gerçekçi bedellerle yeniden tanımlanır.**
- Uyurken duyular zayıflar (duyu gürültüsü artar; parametre).
- Her uyanışın sabit bir enerji bedeli ve uzun bir uyanma süresi vardır (parametreler).
- Standart teste dördüncü kip: uyku kapalı. Bellek etkisi uyku etkisinden ayrı görülür.
- Parametre değerleri yaşanabilirlik pilotunda ayarlanır; sonuçların bu değerlere duyarlılığı raporlanır.

**Karar 3 (bekliyor): fotosentetiklerin iki kat hareket bedeli.** Fotosentetiklere özgü iki kat bir hareket bedeli için biyolojide bir dayanak bulunamadı. Yüzmenin bedeli gerçek ama ölçülü: E. coli'de hareket, protein ve enerji bütçesinin birkaç yüzdesini tüketiyor (Max Planck Marburg, 2020); küçük bakterilerde metabolik enerjinin yaklaşık %10'u ya da biraz fazlası hareket için harcanıyor (Mitchell 1991; Mitchell 2002). Birçok planktonik siyanobakteri yüzmek yerine daha ucuz bir yöntem olan kaldırma kuvvetini kullanıyor. **Ek bulgu:** Modelde hareket bedeli (cost_move = 0,02) temel bedelin (cost_base = 0,03) %67'si; fotosentetiklerde %133. Biyolojideki %5–15 aralığının çok üstünde. Bu da Kademe 1'de hareketsizliği ödüllendiren bir tasarım kaynaklı etken. Öneri: pilotta cost_move temel bedelin %10–15'i civarına (0,003–0,005) indirilip denenir. Bu yüzden öneri: yapay bedel kaldırılır, kaldırma kuvveti ucuz, yüzme normal bedelle tutulur. Ön denemelerdeki istila sorunu tekrar ederse yapay bedel yerine biyolojik bir sınırlayıcı eklenir: **kendini gölgeleme** (yoğun fotosentetik katman alttakilerin ışığını keser; fitoplanktonda bilinen bir sınırlayıcı). Kararı yaşanabilirlik pilotu verir. (Künyeler bilgiden yazıldı; makalede doğrulanacak.)

### 22.4c Kararlar (26 Kasım 2026, devam)

**Kademe 1 tam olarak tekrarlanacak (Kademe 1-R).** Bulunan tasarım kaynaklı engeller (yön algısı yok, zayıf ışık sinyali, iki kat ve genel olarak yüksek hareket bedeli, ucuz uyku, sıfırlanmayan zaman girdisi) düzeltildikten sonra 0, İ, S koşulları ayrı bir ön kayıtla, tam ölçekte (3 × 30 tohum, 1 milyon adım) yeniden çalıştırılır. İlk Kademe 1 sonuçları geçerli kalır ve raporlanır; Kademe 1-R onların düzeltilmiş tasarımla tekrarıdır. Not: birden çok değişiklik aynı anda yapıldığı için iki sonuç arasındaki fark tek bir değişikliğe bağlanamaz; bu bir sınırlılık olarak yazılır.

**Kaynakların sınırlılığı ve rekabet:**
- *Işık (değişiklik):* Kendini gölgeleme baştan eklenir (pilota bırakılmaz). Bir hücredeki ışık, yukarısındaki sütunda bulunan fotosentetik canlıların yoğunluğuna göre azalır (Lambert–Beer biçiminde ek sönümleme). Böylece ışık için dikey rekabet oluşur. Mevcut kodda ışık yalnızca aynı hücredeki uyanık canlılar arasında paylaşılıyordu; üst katmanlar alttakileri etkilemiyordu.
- *Kimyasal (mevcut durum doğrulandı):* Kimyasal zaten sınırlı ve rekabetçi: kaya hücre başına sınırlı ve doygunlaşan bir hızla üretiyor (C_max), canlılar bulundukları hücrenin kimyasalını tüketiyor ve aynı hücredekiler bunu paylaşıyor; tüketim yerel derişimi düşürdüğü için kaynağa yakın olanlar uzaktakilerin payını azaltıyor (tükenme bölgesi). Tuz döngüsü (Liebig) ikinci bir sınır. Yeni modülde bu mekanizmalar korunur; modül sınamasında toplam akışın sınırlı olduğu ve tüketimin derişimi düşürdüğü ayrıca doğrulanır.

### 22.5 Doğrulama sırası (her adım bir sonrakinin ön koşulu)

1. **Modül sınaması:** Toplam akışın korunması, kaynak hareketinin doğruluğu, Kademe 1 ayarlarıyla eski motorla aynı sonucu vermesi.
2. **Bilgi ölçümü:** Kaynağın yönünün o anki duyudan ve son T adımdan ne kadar tahmin edilebildiği. E1'de geçmiş, o andan belirgin şekilde daha bilgilendirici olmalı; E0 ve E3'te olmamalı.
3. **Pozitif ve negatif kontrol:** Ağlar ekolojisiz, doğrudan kaynak bulma başarısına göre optimize edilir. E1'de M_zaman > 0 (pozitif kontrol); E0'da ≈ 0 (negatif kontrol). Geçmezse ortam ayarlanır, evrim deneyine geçilmez.
4. **Yaşanabilirlik pilotu:** Yalnızca nüfus yaşıyor mu; bellek ölçümlerine bakılmaz.
5. **Ön kayıt, ana çalıştırma, analiz.**

## 23. Ortam modülü E: yazım ve sınama (26 Kasım 2026)

**Dosyalar:** o6_jax_e.py (modül), test_o6_e.py (sınamalar). Kademe 1 motoru (o6_jax.py) değiştirilmedi.

**Sınama sonucu: 29/29 geçti** (küçük gölet, 32 × 32 × 16):
- Toplam kimyasal akış dip, rampa ve nokta geometrilerinde eşit; rampa her derinlikte kaynak içeriyor.
- Tuz korunumu (300 adım, üreme açık): kayma 10⁻⁷ düzeyinde; kimyasal derişimi C_max'ı aşmıyor.
- Kendini gölgeleme: üstteki 40 fotosentetik, alttakinin ışığını %86 azaltıyor (0,607 → 0,083); komşu sütunu etkilemiyor.
- Işık yönü girdisi: yukarı bakan +0,47, aşağı bakan −0,46, yatay 0; gece 0.
- Kaldırma kuvveti: 50 adımda yukarı eğilimliler 8. katmandan 0,1'e, aşağı eğilimliler 14,9'a.
- Uyku: uyanma 21. adımda (wake_steps = 20); uyanma bedeli yalnızca başladığı adımda; uyurken duyu gürültüsü tam 5 kat; uyku kapalı kipinde kimse uyumuyor.
- Bellek sıfırlama: 'h' iç durumu sıfırlıyor, zaman girdisini koruyor; 'zaman' ikisini de sıfırlıyor.
- Kaynak hareketi: 0,1 hızla 100 adımda 10,00 hücre; 0,01 sıçrama oranıyla 1000 adımda 10 sıçrama.
- Kuşak penceresi, ölüm sayaçları, tarafsız başlangıç, toplu (vmap) çalışma, İ ve S koşulları, standart testin beş kipi (denetim, h, zaman, donuk, uykusuz).

**Hız:** Tam boyutta (128 × 128 × 32) işlemcide adım başına süre eski motorla aynı (~20 ms); gölgeleme ve yeni girdiler belirgin bir yük getirmiyor.

**Sınamaların ortaya çıkardığı iki tasarım sorusu (karar bekliyor):**
1. *Kimyasal kaynakta neredeyse tükenmiyor.* 100 kimyasal üretici kaynak hücrelerinin üzerindeyken derişim yalnızca %3 düşüyor (0,941 → 0,912). Kaynak her adım hücre başına chem_flux = 1 kadar üretip derişimi neredeyse doygun tutuyor. Toplam kaynak sınırlı (hücre başına adımda en çok bir birim), ama kaynağın yanında yerel bir tükenme bölgesi neredeyse oluşmuyor. Bu yüzden Kademe 1'de nüfusu kimyasal değil, büyük ölçüde tuz (Liebig) ve aynı hücrede kalabalık sınırlıyordu. Seçenekler: (a) olduğu gibi bırakmak (hidrotermal bacalar sürekli akış verir); (b) hücre başına akışı düşürüp kaynak alanını büyütmek (toplam aynı kalır, yerel tükenme ve uzaklığa göre rekabet güçlenir). Öneri: (b), değerler yaşanabilirlik pilotunda.
2. *Tarafsız başlangıç ve hareket eden kaynakla nüfus hızla çöküyor.* Tam boyutta ilk denemede 600 canlıdan 400 adımda 34 kaldı (rastgele konumlar, kaynaktan uzak, dengeli ama zayıf enerji yolları). Pilotta başlangıç enerjisi, başlangıç nüfusu ya da başlangıçta kaynağa yakın bir kesim gibi ayarlar denenecek.

**Güncelleme (26 Kasım 2026, 15:00; kullanıcıyla kararlaştırıldı):**
- *Gölgeleme kuralı:* Her canlı az (shade_body = 0,01), fotosentetikler pigment nedeniyle ek olarak (shade_k = 0,05 × fotosentez payı) gölgeliyor; yukarıdan aşağı birikimli. Sınama: 40 fotosentetiğin altında ışık 0,607'den 0,056'ya, 40 kimyasal üreticinin altında 0,375'e iniyor. Sınama, gölgelemenin iki kez ölçeklendiği bir hatayı yakaladı; düzeltildi.
- *Kimyasal: seçenek (b).* dip_scale parametresi kaynak alanını büyütüyor, toplam akış Kademe 1'deki gibi sabit kalıyor. Küçük gölette dip_scale = 2,5 ile kaynak hücresi 40'tan 119'a çıkıyor, hücre başına akış 1,0'dan 0,34'e iniyor; 300 canlıyla yerel tükenme %6,6'dan %19,3'e yükseliyor. Değer yaşanabilirlik pilotunda seçilecek.
- *Suyun berraklığı pilot etkeni:* depth_atten için 0,05 / 0,10 / 0,15 (katman başına ışığın %95, %90,5, %86'sı geçer; dipte yüzeyin %21, %4,5, %1'i). Hangi değerin ana deneylerde kullanılacağı pilotta, nüfusun yaşaması ve fotosenteze geçiş açısından karşılaştırılarak seçilir; seçim ön kayıtta gerekçesiyle yazılır.
- Sınamalar: 32/32 geçti. Dosya parmak izleri (ilk 16): o6_jax_e.py f88ebbcea5800d24, test_o6_e.py ddbd16064c458bec (kilitli değil; pilot sonrası kilitlenecek).

## 24. Red team: deney mantığı ve ortam modülü kodu (26 Kasım 2026)

### 24.1 Kritik (tasarımı değiştirir)

| No | Bulgu | Neden önemli | Öneri |
|---|---|---|---|
| K-1 | **1b'de canlılar bellek sorununu "atlayabilir".** Tarafsız başlangıç ve göz lekesiyle fotosentez kolaylaştı; yüzeyde ışık her yerde var. Evrim, hareket eden kimyasal kaynağı izlemek yerine fotosenteze yönelirse M_zaman ≈ 0 çıkar; ama bunun nedeni ortamın belleği ödüllendirmemesi değil, canlıların başka bir nişe kaçması olur. | Ö17'nin sınaması geçersizleşir. | 1b karanlık bir gölette yapılsın (ışıkla üretim yok, derin deniz karşılığı); tek enerji yolu hareket eden kimyasal kaynak. Fotosentez ve rampa sorusu Ö18'de ayrı kalsın. |
| K-2 | **"Rastgele sıçrama" (E3) belleği gereksiz kılmayabilir.** Sıçramalar seyrekse, her sıçramadan sonra canlıların yeni kaynağı gürültülü eğim üzerinden bulması gerekir; bu da tam olarak belleğin işe yaradığı durum. Ters U öngörüsü yanlış kurulmuş olabilir. | E3'te bellek beklenenden yararlı çıkar; öngörü yanlış biçimde çürür. | Koşulları etiketle değil bilgi ölçümüyle tanımla: E3, "geçmiş duyuların kaynağın yönü hakkında o andan fazla bilgi vermediği" hıza ayarlanır (çok sık sıçrama ya da hızlı titreşim). Öngörüdeki düzeyler bilgi ölçümünden sonra, ön kayıttan önce sabitlenir. |
| K-3 | **Kimyasal izin menzili kısa.** Difüzyon 0,15 ve bozunma 0,002 ile eğimin etkili uzunluğu ~9 hücre; 128 hücrelik gölette kaynak, alanın çok küçük bir kısmında algılanabiliyor. Uzaktaki canlı için hiçbir işaret yok, yalnızca rastgele arama mümkün. Tam boyutlu ilk denemedeki çöküşün (600 → 34) muhtemel nedeni bu. | Nüfus yaşamaz ya da bellek değil şans belirler. | Pilot etkeni: bozunmayı düşürmek (0,0005 ile ~17 hücre) ya da kaynak yarıçapını büyütmek. Ölçüt: eğimin gölette algılanabilir kısmı. |
| K-4 | **Pilotta "çatallanan yollar" riski.** Yeni modülde ayarlanacak parametre sayısı arttı (berraklık, kaynak alanı, bozunma, uyku bedelleri, kaldırma kuvveti, başlangıç). Pilotta bu değerler sonuçlara bakarak seçilirse, ön kayıt anlamını yitirir. | Sonuçlara uygun parametre seçmek gizli bir p-hacking olur. | Pilotun seçim ölçütleri pilottan önce yazılsın ve yalnızca yaşanabilirlikle ilgili olsun (nüfus yaşıyor mu, tavana dayanıyor mu, tuz korunuyor mu). Bellek, plastisite ve rekabet ölçülerine pilotta bakılmaz. Bütün denenen değerler ve seçim gerekçesi raporlanır. |

### 24.2 Önemli (kodda düzeltme)

| No | Bulgu | Öneri |
|---|---|---|
| Ö-1 | **Kaldırma kuvveti her adım yeniden hesaplanıyor.** Uyuyan canlının duyuları çok gürültülü olduğu için ağın çıkışı da gürültülü; uyurken rastgele yukarı aşağı kayıyor. Gerçek gaz kesecikleri yavaş yapılıp yıkılır (saatler). | Kaldırma kuvveti bir durum olsun: uyanıkken ağın çıkışına doğru yavaşça değişsin (zaman sabiti), uyurken son değerini korusun. |
| Ö-2 | **Tek adımda iki hücre hareket mümkün.** Yüzme ve kaldırma kuvveti aynı adımda birleşebiliyor. | Kabul edilebilir (iki ayrı mekanizma), ama raporda yazılsın; dikey hız kaldırma oranıyla sınırlı. |
| Ö-3 | **Uyanma sırasında bedel, uyuyan bedeli.** Spor çimlenmesi metabolik olarak aktif bir süreç. | Uyanma süresince bedel uyanık düzeyine çıksın (uyanma bedeli zaten tek seferlik ek bir bedel). |
| Ö-4 | **Nüfus farkı bir karıştırıcı.** Hareketli kaynakta nüfus küçük kalırsa seçilim zayıflar, rastgele kayma güçlenir; M farkı ortamdan değil nüfus büyüklüğünden gelebilir. | Etkin nüfus büyüklüğü ve kuşak sayısı her koşulda raporlansın; çok farklıysa duyarlılık analizi. |
| Ö-5 | **M_zaman bütün zaman bilgisini kaldırmıyor.** Enerji düzeyi girdisi geçmiş kazançların birikimini taşıyor; İ koşulunda öğrenme ilerlemesi sinyali (yavaş ve hızlı ortalamalar) bir tür bellek. | Raporda açıkça yazılsın: M_zaman "yinelemeli durum + son değişim" belleğini ölçer, enerji rezervini değil. 1b'de İ koşulu yoksa ikinci sorun ortadan kalkar. |

### 24.3 Küçük

- Ölen canlının kalıntısı hareketten önceki hücreye bırakılıyor (Kademe 1 ile aynı); etkisi önemsiz.
- Uyurken sıcaklık stresi de 0,2 ile çarpılıyor (uyku hali stresten de koruyor); biyolojik olarak savunulabilir, raporda yazılsın.
- Göz lekesi Weber biçiminde (göreli fark): dipte de yüzeydeki kadar iyi yön buluyor; gece sıfır. Mutlak eşik yok; berraklık pilotunda göz önünde tutulsun.
- Kademe 1-R'de girdi sayısı değiştiği için M_h, Kademe 1'deki M_bellek ile birebir aynı ölçü değil; karşılaştırma nitel yapılmalı.

### 24.4 Doğrulama adımlarının netleştirilmesi

- **Bilgi ölçümü (somut):** Sabit politikalı rastgele yüzücüler (öğrenme ve seçilim yok) her ortamda gezdirilir; her adımda "şu anki yönde ilerlersem kimyasal artacak mı?" sorusu, (a) yalnızca o anki girdilerden, (b) son T adımın girdilerinden, basit bir sınıflandırıcıyla tahmin edilir. Bellek değeri = (b)'nin doğruluğu − (a)'nınki. Bu fark E1'de büyük, E0'da ve E3'te ~0 olmalı; E3'ün hızı bu ölçüyle seçilir (K-2).
- **Pozitif kontrol (somut):** Evrim stratejisiyle (nüfussuz, üremesiz) iki ağ ailesi optimize edilir: bellekli ve baştan 'zaman' sıfırlamalı. Bellekli olanın ulaştığı kazanç belirgin şekilde yüksekse ve optimize edilmiş bellekli ağlarda M_zaman > 0 ise ortam belleği ödüllendiriyor demektir. E0'da iki aile eşit olmalı (negatif kontrol).

### 24.5 Madde 1 kararı ve yeni deney 1c-karar (26 Kasım 2026, kullanıcıyla)

**Karar (K-1):** 1b-bellek (Ö17) ışıksız bir gölette yapılır (light = 0; derin deniz bacası karşılığı). Tek enerji yolu hareket eden kimyasal kaynaktır; böylece bellek ölçüsü yalnızca kemotaksis üzerinden sınanır. Göz lekesi girdisi bu deneyde sabit sıfırdır.

**Kullanıcının eklemeleri ve düzenlenmesi:**
1. *Mevsim döngüsü* (ışığın uzun süre çok azaldığı ama geri döndüğü dönemler): 1b'nin karışıklık sorununu çözmez (ışıklı dönemlerde fotosentez yine bellek gerektirmeyen bir yol olur; bellek kaynağı izlemek için mi mevsimi izlemek için mi kullanıldı, ayrılamaz). Bu yüzden 1b'ye değil 1c'ye girer.
2. *Işık ve kimyasalı aynı anda, bilgiye dayalı tercih (karar öncülü)*: Hedef doğru ve 1b'den daha ileri bir basamak. Ama ilk deney olarak yapılırsa sıfır sonuç yorumlanamaz (bellek mi evrimleşmedi, kararda mı kullanılmadı, uzmanlaşma mı kararı gereksiz kıldı?). Kademe 1'de tam olarak uzmanlaşma oldu (%99,5 kimyasal). Bu yüzden sıra: önce 1b-bellek, sonra 1c-karar.

**Not:** Kademe 1 geçersiz sayılmadı. Ön kayıtlı sonuçları o düzenek için geçerli; düzenekteki tasarım kaynaklı engeller yüzünden K1-R ile yeniden yapılacak (§22.4b).

**1c-karar taslağı (Ö19):**
- *Ortam:* gece-gündüz döngüsünün üstünde, gündüz ışığının şiddetini yavaşça değiştiren bir mevsim döngüsü + hareket eden kimyasal kaynak. Hiçbir kaynak her zaman daha iyi değil.
- *Yeni yetenek:* birey beslenme biçimini değiştirebilir (yeni çıktı: hedef beslenme biçimi). Gerçek biçim bu hedefe gecikmeyle yaklaşır ve geçiş bedellidir (biyolojik karşılıkları: Euglena'nın karanlıkta dışarıdan beslenmeye geçmesi ve kloroplastı yeniden kurmasının zaman alması; diauxie gecikmesi).
- *Ana etken:* mevsim süresinin ortalama ömre oranı (ömür K1-R verisinden ölçülür; oranlar ön kayıttan önce sabitlenir). T12'ye göre beklenti: ömürden çok uzun mevsimlerde genetik uzmanlaşma veya risk dağıtma, ömür içinde değişen mevsimlerde bireyin geçişi.
- *Ölçü:* karar doğruluğu, yani bireyin o anda daha yüksek kazanç veren beslenme biçiminde olduğu zaman oranı. "Daha yüksek kazanç" bireyin konumundaki alanlardan hesaplanan karşı-olgusal kazançtır; tanımı ön kayıtta yazılır. Bellek değeri: belleği kapatınca (zaman ablasyonu) doğruluğun düşüşü. Öngörü ölçüsü: geçişlerin, kaynakların sırası değişmeden önce başlayıp başlamadığı.

**Son kontrol (1c red team):**

| No | Risk | Önlem |
|---|---|---|
| R1 | Geçiş anlık ve bedelsizse, canlı o anki kazancına bakıp tepki verir; bellek gerekmez. | Geçiş gecikmesi ve bedeli zorunlu. Gecikme, önceden hazırlanmayı (uyarlamalı öngörü) değerli kılan şey. |
| R2 | Kaynaklardan biri ortalamada açıkça üstünse uzmanlaşma kazanır ve karar gerekmez. | Pilot ölçütü (önceden yazılır): sabit stratejili canlılarla (yalnız ışık, yalnız kimyasal, sabit karışık) ortalama kazançlar birbirine yakın olmalı. Evrim sonuçlarına bakılmaz. |
| R3 | Nüfus iki uzman tipe ayrılırsa nüfus düzeyinde "doğru seçim" bireyin kararı gibi görünür. | Ölçü birey düzeyinde: aynı bireyin zaman içinde geçiş yapıp yapmadığı. Nüfus düzeyinde çok biçimlilik ayrıca raporlanır (T12'nin öngördüğü stratejilerden biri). |
| R4 | Gece-gündüz döngüsü mevsim eğilimini gizler; dört gizli birimli ağ mevsim ölçeğinde bilgi tutamayabilir. | Bilgi ölçümü 1c ortamında da yapılır (geçmiş duyular mevsim yönünü o anki duyudan iyi tahmin ediyor mu?). Mevsim uzunluğu ağın tutabileceği zaman ölçeğiyle birlikte değerlendirilir; enerji rezervinin yavaş birleştirici rolü ayrıca not edilir (§24.2 Ö-5). |
| R5 | Beslenme tercihi bireyin elinde olunca enerji paylaşım kuralı (dışbükey) karışık beslenmeyi yine cezalandırabilir. | **Düzeltildi (§24.6):** ceza literatürle destekleniyor ve korunur; seçimi karar hâline getiriyor. Denge R2 pilotuyla sınanır. |
| R6 | 1b sıfır çıkarsa 1c'nin bellek varsayımı boşa düşer. | 1c'nin tasarımı 1b sonucundan sonra kesinleşir. 1b sıfır çıkarsa önce nedeni (ortam mı, ağ mı) çözülür. |
| R7 | Yeni çıktı ve gecikme parametreleri çatallanan yolları artırır. | §24.1 K-4 kuralı aynen geçerli. |

**Sıra:** K1-R → 1b-bellek (ışıksız) → 1c-karar (mevsim + kimyasal + bireyin beslenme seçimi) → 1b-öğrenme (değerin tersine dönmesi). Ö18 (rampa) ayrı kalır.

### 24.6 1c risklerinin çözümü (26 Kasım 2026)

Mekanizma ve pilot yöntemi şimdi sabitlenir; sayısal değerler (mevsim süresi, gecikme) K1-R'den ömür ölçüldükten sonra, ön kayıttan önce sabitlenir (R6).

**R1: Geçiş gecikmeli ve bedelli.**
- Yeni durum değişkeni: beslenme biçimi m ∈ [0,1] (0 = kimyasal, 1 = ışık). Ağın yeni çıktısı hedef biçimi verir; m hedefe τ_geçiş zaman sabitiyle yaklaşır.
- Bedel: geçiş süresince yeniden yapılanma enerjisi (|Δm| ile orantılı), artı geçiş sırasında iki yoldan da tam kazanç alamamak.
- Biyolojik dayanak: karanlığa alışmış Euglena hücrelerinde kloroplastın yeniden olgunlaşması ışıkta yaklaşık 3 gün sürüyor (Stern 1964; Chen 2022) ve bu süreçte depo karbonhidrat (paramylon) harcanıyor (Freyssinet ve Schwob). Diauxide geçişte büyümenin durduğu gecikme evresi var; bu evre evrimsel bir ödünleşim: kısaltmak kalıcı büyüme kaybı getiriyor, sık değişen ortamda kısa, seyrek değişen ortamda uzun evrimleşiyor (Chu ve Barnes 2016).
- Karar: τ_geçiş 1c'de sabit (tutumluluk kuralı). Chu ve Barnes ödünleşimiyle evrimleşebilir gecikme, ayrı bir uzantı olarak ileriye bırakılır.
- **Kalıtım kararı:** Yavru, annenin o anki beslenme biçimini (m) devralır. Biyolojide organeller ve proteinler bölünmede paylaştırılıyor; Euglena'da geçiş birkaç kuşak sürebiliyor. Bu, durumun kuşaklar arası taşınmasına izin verir (Jablonka ve Lamb'in genetik olmayan kalıtım kanalı) ve "gecikme ömürden uzun olamaz" kısıtını kaldırır. Raporda ayrıca belirtilir.

**R2: Kaynak dengesi, evrim sonuçlarına bakmadan.**
- Karışık beslenmenin cezası (dışbükey paylaşım) **korunur**. Literatür bunu destekliyor: karışık beslenenler, iki yolun aynı anda bakımını gerektirdiği için uzmanlardan daha düşük en yüksek büyüme hızına sahip (Raven 1997; Ward 2011). Önceki R5 önerisi ("ne ödüllendir ne cezalandır") bu yüzden düzeltildi. Bu ceza aynı zamanda tasarıma yarıyor: birey aynı anda ikisini değil, sırayla birini kullanmaya itilir; bu da seçimi bir karar hâline getirir.
- Pilot ölçütü (önceden yazılır), elle yazılmış sabit stratejilerle (evrim ve öğrenme yok), uzun dönem ortalama kazanç:
  - (a) yalnız ışık, (b) yalnız kimyasal: birbirine yakın olmalı (ör. oran 0,8–1,25).
  - (c) rastgele geçiş (Kussell–Leibler risk dağıtma; geçiş hızı ortamın değişim hızına eşit),
  - (d) tepkisel geçiş: yalnızca o anki ışık ve kimyasal girdisine bakar,
  - (e) öngörülü geçiş: son T adımın eğilimine bakar (bellek),
  - (f) kâhin: ortamın gelecek durumunu bilir (üst sınır).
  - **Kabul:** (e) > (d) > max(a,b) ve aralar belirgin. (e) ile (d) arasında fark yoksa ortam belleği ödüllendirmiyor demektir; parametreler evrimden önce yeniden ayarlanır.
- Not: gece-gündüz döngüsü tepkisel stratejiyi (d) her gece kimyasala geçmeye zorlar; gecikme bedeli bunu cezalandırır. Mevsim eğilimini günlük salınımdan ayırmak için geçmişin özetlenmesi gerekir, yani bellek. Bu, 1c'de belleğin değerinin ana kaynağı olabilir ve ölçüyle (e > d) doğrulanır.

**R3: Bireyin kararı, rastgele geçiş ve nüfus düzeyi çok biçimlilikten ayrılır.**
- Kussell ve Leibler'e (2005) göre ortam seyrek değiştiğinde algılamak yerine rastgele geçiş seçilebilir; bu da bireyde zaman içinde geçiş üretir. Bu yüzden "aynı birey kaynak değiştiriyor mu" ölçüsü tek başına yetmez.
- Ölçüler:
  1. **Doğruluk, eşlenmiş rastgele sıfır hipotezine karşı:** Bireyin daha iyi biçimde geçirdiği zaman oranı, aynı bireyin geçiş sayısı korunup zamanlaması rastgele karıştırılmış hâliyle karşılaştırılır.
  2. **Zamanlama:** Geçişlerin mevsim evresine göre dağılımı. Bilgiye dayalı geçişte geçişler mevsim dönüşlerinde toplanır (dairesel istatistik, Rayleigh); rastgele geçişte evreden bağımsızdır.
  3. **Öngörü:** Bireyin hedef biçimi ile "daha iyi biçim" dizisi arasındaki çapraz ilişkinin tepe noktası; tepe negatif gecikmedeyse geçiş değişimden önce başlıyor demektir.
  4. **Belleğin payı:** Zaman ablasyonu (§24.2 Ö-5 sınırlarıyla) doğruluğu ve öngörüyü ne kadar düşürüyor.
- Nüfus düzeyi çok biçimlilik ayrıca ölçülür (genomların beslenme genlerine göre kümelenmesi). Bu bir başarısızlık değil, T12'nin öngördüğü stratejilerden biri; yalnızca bireyin kararıyla karıştırılmaz.
- "Daha iyi biçim": bireyin konumundaki alanlardan hesaplanan karşı-olgusal kazanç (m = 0 ve m = 1 için). Tanım ön kayıtta yazılır.

**R6: 1b'ye bağımlılık.** Şimdi sabitlenen: mekanizma (m, τ_geçiş, kalıtım), ölçüler, pilot ölçütü ve sabit stratejiler. 1b sonucundan sonra sabitlenen: sayısal değerler ve öngörülerin yönü. 1b sıfır çıkarsa nedeni (ortam mı, ağ kapasitesi mi) çözülmeden 1c'ye geçilmez.

### 24.7 Madde 2 kararları: Ö17'nin yeniden yazılması ve koşulların bilgiyle tanımlanması (26 Kasım 2026, kullanıcı onayladı)

**Bulgu:** Canlıların kimyasal yön algısı yok (Berg ve Purcell); kaynağa yaklaşmanın tek yolu zamansal karşılaştırma, yani kemotaksi kendi başına bir bellek işlemi. Bu yüzden durağan tek noktalı kaynakta da bellek yararlı olabilir. Ö17'nin "tamamen sabit ortamda bellek evrimleşmez" kısmı büyük olasılıkla yanlış kurulmuştu (Kademe 1'de bellek gerekmemesinin nedeni kayanın bütün dibi kaplaması ve canlıların kaynağın üstünde doğmasıydı).

**Kararlar:**
1. Ö17 ön kayıttan önce yeniden yazılır (veri yok; meşru değişiklik): *Evrimleşen bellek kullanımı (M_zaman) ortamdaki geçmişin bilgi değeriyle sıra korelasyonu gösterir; N'de ve E3'te sıfıra yakındır.* Ters U varsayılmaz; bilgi ölçümü ters U çizerse bellek de onu izlemelidir.
2. Koşullar (tek eksen: kaynağın hızı): N (negatif kontrol; kimyasal bütün dipte eşit, source='dip'), E0 (tek noktalı durağan kaynak), E1 (yavaş), E2 (orta), E3 (bilgi değerinin sıfıra yakın olduğu hız). Hızla sıfıra ulaşılamazsa yedek: kimyasalın iz oluşturma süresinden sık sıçrama.
3. E1, E2 hızları ve E3, bilgi ölçümünden sonra ve ön kayıttan önce sabitlenir. Eşik kuralı: bilgi değeri, ölçülen en yüksek değerin %10'unun altındaysa "sıfıra yakın".
4. Bilgi ölçümü kod düzeltmelerinden sonra yapılır.

**Bilgi ölçümü:** Öğrenmeyen, evrimleşmeyen rastgele yüzücüler her koşulda gezdirilir. Tahmin hedefi (bütün koşullarda tanımlı olsun diye; bkz. §24.8 D-3): "bu yönde k adım daha gidersem kimyasal artacak mı?". Sınıflandırıcı (a) o anki girdilerle, (b) son T adımın girdileriyle eğitilir; bilgi değeri = (b) − (a), bit cinsinden (çapraz entropi düşüşü) ve doğruluk olarak. Birkaç T için tekrarlanır (belleğin yararlı olduğu zaman ölçeği; R4). Sınırı: ortamdaki bilgiyi ölçer, 4 birimli ağın onu kullanıp kullanamayacağını değil; pozitif kontrol (§24.4) bu açığı kapatır.

### 24.8 Sürüm 2 kod değişiklikleri ve yeniden denetim (26 Kasım 2026)

**Uygulanan değişiklikler (o6_jax_e.py sürüm 2; sürüm 1 o6_jax_e_v1.py olarak saklandı):**
- `light_scale` (0 = karanlık gölet; 1b-bellek bu kipte).
- Kaldırma kuvveti kalıcı durum (`bst`): uyanıkken ağın istediği değere `buoy_tau` = 30 adım (t_day = 300 ile ~2,4 saat) zaman sabitiyle yaklaşır; uyurken değişmez; yavru annenin değerini devralır. `buoy_tau` biyolojik ölçekten (gaz kesecikli siyanobakterilerde kaldırma ayarı saatler sürer) sabitlenir, pilot etkeni değildir (çatallanan yolları azaltmak için).
- Uyanma süresince metabolik bedel uyanık düzeyinde (hareket yok, kazanç yok); tek seferlik wake_cost ayrıca.
- Özet çıktısına `buoy_mean` eklendi.

**Sınamalar:** test_o6_e.py 39/39 geçti (7 yeni: karanlıkta ışık sıfır, karanlıkta fotosentez kazancı aydınlığın < %1'i, karanlıkta ışık yönü girdisi yalnızca gürültü, kaldırma durumu zaman sabiti, uykuda korunma, kalıtım, uyanma bedeli oranı 5,02 / beklenen 5,0). Üç sınama ilk denemede kaldı; üçü de sınamanın kusuruydu (50 canlı aynı hücrede olduğundan ortak atık stresi; sabit cost_B'nin hesaba katılmaması; toplam kazancın kimyasal payı içermesi) ve düzeltildi. Kod sha256 (ilk 16): o6_jax_e.py 583fe933424928cc, test_o6_e.py 539752cd80d47b42.

**Yeniden denetim bulguları:**

| No | Bulgu | Önem | Öneri |
|---|---|---|---|
| D-1 | **1b'de dönemsel sinyaller açık.** Işık kapalı olsa da sıcaklık günlük döngüsü (temp_amp = 1), hava olayları ve gece karışması (mix_night 0,4, mix_day 0) sürüyor. Bunlar kaynaktan bağımsız, öngörülebilir bir ritim yaratır; bellek bu ritmi izlemek için de seçilebilir ve negatif kontrolde (N) bellek sıfırdan büyük çıkabilir. Derin deniz bacasında günlük döngü de yok. | Kritik | 1b'de temp_amp = 0, weather_sd = 0, karışma sabit (mix_day = mix_night = 0,2; ortalama korunur). Böylece tek zamansal yapı kaynağın hareketi olur. Sabit karışmanın tuz döngüsüne etkisi pilotta yaşanabilirlik ölçütüyle denetlenir. |
| D-2 | **Bedensel (fizyolojik) bellek kanalları.** `bst`, enerji rezervi ve 1c'deki beslenme biçimi m, geçmişi taşıyan yavaş durumlar; zaman ablasyonu bunları kaldırmaz. 1b'de etkisi küçük (bst yalnızca dikey konumu etkiler, kaynak takibi yataydır). 1c'de büyük: mevsim öngörüsü sinirsel bellek yerine bu yavaş durumlarla yapılabilir. Bu biyolojik olarak gerçek (Mitchell 2009'daki öngörü düzenleyici ağlarla yapılıyor) ama ölçülerin ayrılması gerekir. | Önemli (1c) | 1c'de iki ölçü: M_zaman (sinirsel) ve toplam öngörü. Aradaki fark "bedensel öngörü" olarak raporlanır; ikisi de başarı sayılır ama ayrı. 1b'de not olarak yazılır. |
| D-3 | **Bilgi ölçümünün hedefi N'de tanımsızdı** ("kaynağa doğru mu gidiyorum?" kaynak bütün dip olunca anlamsız). | Önemli | Hedef genelleştirildi: "bu yönde k adım gidersem kimyasal artacak mı?" (§24.7). |
| D-4 | Standart testte canlılar `bst` = 0 ile başlıyor (evrim sonundaki değer taşınmıyor). | Küçük | Test 3000 adım, zaman sabiti 30; etkisi ihmal edilebilir. Raporda yazılır. |
| D-5 | S koşulunda genomlar karıştırılırken `bst` bedende kalıyor. | Bilgi | Doğru davranış: fizyoloji bedenle, genom karıştırılır. |
| D-6 | Küçük gölette 'nokta' kaynağında nüfus 300 adımda 150 → 23'e düşüyor (tuz sınamasında görüldü). | Bilinen (K-3) | Kimyasal menzili pilotta ayarlanacak. |

### 24.9 Kullanıcı kararları ve sürüm 3: mağara ortamı ve bellek kanalları (26 Kasım 2026)

**Karar 1 (D-1, kullanıcı): 1b karanlık bir mağara gibi modellenir.** Sıcaklık güneşe ve günlük döngüye bağlı olmamalı; kaynaktan çevreye bir sıcaklık eğimi yayılabilir.

*Biyolojik dayanak:*
- Movile Mağarası (Romanya): yüzeyle bağlantısı kesilmiş, yalnızca kimyasal üretime dayanan bir ekosistem. Hava ve su sıcaklığı sabit 21 °C; sülfürlü yeraltı suyu alt geçitlerden sürekli giriyor, yüzeye yakın su neredeyse durgun (Sarbu 1996; Kumaresan 2014).
- Derin deniz yaygın akışlı bacalar: sıcaklık ve sülfür, baca sıvısının deniz suyuyla karışmasından gelir. Bu yüzden sıcaklık sülfürün vekili olarak kullanılıyor, ama bu ilişki canlı topluluğunun bulunduğu yerde değişiyor (Le Bris ve ark.; Luther ve ark. 2012).

*Uygulama (o6_jax_e.py sürüm 3, ortam = 'magara'):*
- Işık sıfır; günlük döngüye bağlı hiçbir şey yok (sıcaklık döngüsü, hava olayları, gece karışması kapalı). Karışma sabit (mix_cave = 0, yalnızca yayılma; Movile'de yüzey suyu durgun).
- Sıcaklık bir "kaynak sıvısı izleyicisi"nden (V) gelir. V kimyasalla aynı kaynaktan aynı akışla çıkar, aynı biçimde yayılır ve seyrelir, ama canlılar onu tüketmez (ısı tüketilmez). Yeni bir fizik parametresi gerekmez. Sonuç: canlısız ortamda sıcaklık ile kimyasal aynı karışım doğrusunu izler (sınamada r = 0,992); canlıların tükettiği yerde ayrışır (kimyasal %3,5 düşerken sıcaklık değişmedi). Bu, baca literatüründeki gözlemle aynı yapı.
- Sıcaklık = t_vent · V / V_ref. V_ref başlangıç dengesindeki en yüksek V'dir; böylece sıcaklığın genliği pilot etkenlerinden (bozunma, kaynak yarıçapı) bağımsız kalır. t_vent = 0,5: kaynakta sıcaklık stresi temel bedelin %25'i. Ölümcül sıcak bölge yok; Alvinella benzeri "çok sıcak, çok besinli" ödünleşimi ileride ayrı bir etken olabilir (tutumluluk kuralı).
- Negatif kontrolde (N, kimyasal bütün dipte) sıcaklık da dipte eşit; eğim yok, tutarlı.
- **Bilinçli olarak dışarıda bırakılanlar:** (a) Bacanın jeotermal ışığı. Gerçek bir olgu: bir yeşil kükürt bakterisi baca ışığıyla fotosentez yapıyor (Beatty ve ark. 2005). Ama göz lekesi bu ışığın yönünü algılayacağı için kaynağa uzamsal bir yön işareti verir ve bellek sorusunu boşa çıkarır. Fotosentezin baca ışığında başlamış olabileceği önerisi ileride ayrı bir deney fikri olarak not edildi. (b) Dışarıdan gelen organik madde darbeleri (mağaralarda sel), çünkü yeni bir ritim ekler.
- Isınma süresi düzeltildi: önceden sabit 500 adımdı ve bozunma zaman sabiti de 500 adım olduğu için alan dengenin ancak %63'üne ulaşıyordu. Artık 5 / c_decay adım (denge %99). Bu, K1-R'nin başlangıç alanını Kademe 1'den biraz farklı kılar (§24.1 L13 karşılaştırılabilirlik notuna eklenir).
- Hız: tam boyutta işlemcide 20,5 → 23,9 ms/adım (+%17).

**Karar 2 (D-2, kullanıcı): bedensel bellek ayrı raporlanır; bilinen başka mekanizmalar da değerlendirildi.** Bilinen bellek kanalları, modeldeki karşılıkları ve ölçüleri:

| Kanal | Biyolojik örnek | Modeldeki karşılığı | Ölçü |
|---|---|---|---|
| Hızlı iç durum | E. coli kemotaksisinde reseptör metilasyonu (birkaç saniyelik karşılaştırma belleği; biyokimyasal, sinirsel değil) | Yinelemeli durum h + son enerji değişimi girdisi | M_zaman (birincil) |
| Yaşam boyu plastisite | Öğrenme | Hebb ağırlıkları (Wl) | M_plast (dondurma) |
| Yavaş fizyolojik durum, histerezis | Lambert ve Kussell 2014: indükleyici kalktıktan sonra gen ifadesinin sürmesi (yanıt belleği); lac sisteminde çok kararlılık | Enerji deposu, kaldırma durumu (bst), 1c'de beslenme biçimi m | Doğrudan sıfırlanamaz (fiziği değiştirir); 1c'de "toplam öngörü − M_zaman" farkı olarak raporlanır |
| Kuşaklar arası taşınan durum | Lambert ve Kussell 2014: kararlı lac proteinlerinin yavrulara geçmesi (fenotipik bellek) gecikmeyi kısaltıyor | Yavrunun bst (ve 1c'de m) devralması | Rapor; standart testte üreme olmadığından ölçülemez |
| Dış (çevresel) bellek | Physarum kendi sümük izini algılayıp daha önce gezdiği yerlerden kaçınıyor; bu dış uzamsal bellek, iç belleğin işlevsel öncülü olarak öneriliyor (Reid ve ark. 2012). Karıncaların feromon izleri. | Canlıların ürettiği ve algıladığı atık alanı (W); tüketilmiş kimyasal izi | **Yeni:** M_dış = atık girdisi sıfırlanınca kazanç kaybı (ablate = 'atik'); M_hepsi ('zaman' + 'atik') ikincil ölçü |
| Soy düzeyi (genetik) | Mitchell 2009: çevresel sıranın genlere işlenmesi | Genomun evrimi | Bellek değil uyum olarak raporlanır (T12) |

*Önemli ek:* Atık girdisi Kademe 1'de de vardı; dış bellek kanalı o deneyde de açıktı ve ölçülmemişti. 1b'de M_dış ikincil ölçü olarak ön kayda girer. Ö17'nin birincil ölçüsü M_zaman olarak kalır.

*Adlandırma düzeltmesi:* §24.8 D-2'de "sinirsel bellek" dedim. Tek hücreli canlının hızlı belleği biyokimyasal olduğu için doğru ad "hızlı iç bellek".

**Karar 3 (D-3):** Kabul edildi; bilgi ölçümünün hedefi genelleştirildi (§24.7).

**Sınamalar:** test_o6_e.py 48/48 geçti (9 yeni: mağarada ışık ve genel sıcaklık her adımda sıfır; en sıcak nokta kaynakta; karışım doğrusu r = 0,992; canlılar kimyasalı tüketiyor ısıyı tüketmiyor; sıcaklık girdisinin kaynağı; tuz korunumu 1,9·10⁻⁷; ısınma süresi; 'atik' ve 'hepsi' sıfırlamaları). Sürüm 2 o6_jax_e_v2.py olarak saklandı. sha256 (ilk 16): o6_jax_e.py 011990805aa0f737, test_o6_e.py d8c30ed5f0432a62.

**Değerlendirilip eklenmeyenler (kullanıcının sorusu, 26 Kasım 2026): sıcaklığa bağlı hızlar.**
- *Yayılma:* Stokes–Einstein ilişkisine göre D, sıcaklık bölü suyun viskozitesiyle orantılı. 5 °C'den 25 °C'ye viskozite 1,52'den 0,89 mPa·s'ye düştüğü için D yaklaşık 1,8 katına çıkar (°C başına ~%3). Etkisi: kaynağa yakın sıcak bölgede kimyasal biraz daha hızlı yayılır, iz biraz daha geniş olur. Bilginin yapısını (iz var mı, geçmiş işe yarar mı) nitel olarak değiştirmez; bilgi ölçümü zaten var olan izi ölçer.
- *Metabolizma:* Enzim hızları sıcaklıkla üstel artar (Q10 ≈ 2–3; metabolik kuram, Gillooly ve ark. 2001). Kaynağa yakın yerde hem kazanç hem bedel hızlanır; yaşam hızı (kuşak süresi) konuma bağlı olur.
- *Isıl performans eğrisi ve protein bozulması:* Enzimler belli bir sıcaklıkta en iyi çalışır, üstünde hızla bozulur (eğri asimetrik; Huey ve Kingsolver 1989). Sıcaklık uzmanlaşması da evrimleşir (termofil, mezofil).
- *Modeldeki mevcut karşılık:* Sıcaklık stresi T² ile artan simetrik bir bedel; en uygun sıcaklık sabit ve evrimleşmiyor. Bu, ısıl performans eğrisinin en basit biçimi.
- *Karar: 1b'de eklenmez.* Gerekçe: (1) Tutumluluk kuralı: eklemeler ancak ön kayıtlı bir öngörü tutmadığında ve yeni sınanabilir bir öngörü getirdiğinde yapılır. (2) Evrimleşebilir en uygun sıcaklık ikinci bir görev yaratır: canlılar kaynağı izlemek yerine belli bir sıcaklık bandına uzmanlaşabilir. Bu, 1b'nin bellek sorusunu karıştırır (Kademe 1'deki "bellek gerektirmeyen kaçış yolu" sorununun bir benzeri). (3) Modeldeki sıcaklık birimleri soyut; Q10 ya da Stokes–Einstein için bir °C eşlemesi gerekir, bu da dayanaksız yeni bir parametre olur.
- *Raporda sınırlılık olarak yazılır:* yayılma ve metabolizma hızları sıcaklıktan bağımsız.
- *İleride ayrı deney adayı ("ısıl niş"):* evrimleşebilir en uygun sıcaklık ve asimetrik performans eğrisi. Öngörü adayı: kaynak çevresinde sıcaklığa göre halkalar hâlinde uzmanlaşma (bacalardaki Alvinella–Riftia–midye dizilimi gibi) ve kaynak hareket ettiğinde bu halkaların yeniden kurulma hızı.

**1b için kesinleşen ortam:** ortam = 'magara', source = 'nokta' (N koşulunda 'dip'), koşullar §24.7. Açık kalan: kimyasal menzili ve kaynak yarıçapı (madde 4, pilot etkeni).

### 24.10 Madde 4–5: Ortam ayarlarının seçimi ve pilotun ön kabul ölçütleri (26 Kasım 2026, pilottan önce yazıldı)

**Canlısız alan hesabı** (mağara, tam boyut, kaynak ortada, dipte kaynaktan uzaklığa göre kimyasal derişimi; yalnızca fizik, sonuç verisi değil):

| c_decay | src_R | Etkin uzunluk λ = √(D/k) | C(0) | C(10) | C(20) | C(40) | C < 0,01 uzaklığı | Toplam C | Isınma |
|---|---|---|---|---|---|---|---|---|---|
| 0,002 (K1) | 6 | 8,7 | 0,980 | 0,225 | 0,034 | 0,0016 | 28 | 3025 | 2500 |
| 0,002 | 10 | 8,7 | 0,955 | 0,653 | 0,077 | 0,0036 | 33 | 5649 | 2500 |
| 0,001 | 6 | 12,2 | 0,983 | 0,271 | 0,058 | 0,0058 | 35 | 5393 | 5000 |
| 0,001 | 10 | 12,2 | 0,964 | 0,688 | 0,118 | 0,0115 | 42 | 9689 | 5000 |
| 0,0005 | 6 | 17,3 | 0,985 | 0,311 | 0,086 | 0,0153 | 47 | 9864 | 10000 |
| 0,0005 | 10 | 17,3 | 0,970 | 0,716 | 0,163 | 0,0279 | 62 | 17103 | 10000 |
| 0,00025 | 6 | 24,5 | 0,987 | 0,347 | 0,119 | 0,0335 | 64 | 18348 | 20000 |
| 0,00025 | 10 | 24,5 | 0,974 | 0,739 | 0,212 | 0,0576 | 64 | 30771 | 20000 |

*Bu hesaptan çıkan üç bulgu:*
1. **Kaynağın gerçek akışı adlandırılan akış değil.** Kaynak girdisi C_max'a yaklaştıkça kısılıyor (doyma). Canlısız dengede gerçek giriş = bozunma × toplam C ≈ 6 (c_decay 0,002) ile 4,6 (0,00025) arası; adlandırılan akış 40. Canlılar kaynak çevresindeki kimyasalı tükettikçe giriş artıyor. Yani kaynak "sabit akış" değil, "derişimi sınırlı" bir kaynak gibi davranıyor. §23'teki "her geometride toplam akış eşit" ifadesi yalnızca en yüksek akış için doğru. **Pilotta gerçek giriş hızı ölçülüp raporlanır.**
2. **Bozunmayı düşürmek kaynağı da büyütüyor.** Toplam kimyasal stoku 0,002'den 0,00025'e 6 kat artıyor; yalnızca menzil değil, bekleyen besin de artıyor. Nüfus büyüyüp üst sınıra (nmax) dayanabilir. Bu yüzden pilot ölçütlerinde üst sınır denetimi var.
3. **Tek okumada eğim gürültüye gömülü.** Kimyasal duyu gürültüsü 0,1; 20 hücre uzakta hücre başına eğim ~0,005 (c_decay 0,0005). Tek adımlık karşılaştırmanın sinyal/gürültü oranı ~0,05. Kaynağı uzaktan bulmak, birçok okumayı zaman içinde birleştirmeyi gerektiriyor. Bu Berg ve Purcell'in bakteriler için gösterdiği durumun aynısı ve belleğin değerini doğrudan artıran bir özellik. Sıcaklık girdisi tüketilmediği için kaynak çevresinde ek bir işaret taşıyor (gürültüsü 0,2).

**Aşamalar (her biri bir sonrakinin ön koşulu):**

*A. Bilgi ölçümü (evrimsiz):* 8 aday ayarın hepsinde E0 (durağan kaynak) için bilgi değeri (§24.7) ölçülür. Ucuz; evrim yok.

*Seçim kuralı (şimdi sabitlendi):* Aşağıdaki sırada, ölçütleri karşılayan **ilk** ayar seçilir. Sıra, Kademe 1'den en az sapmayı önceler. Menzil sorunu bozunmayla ilgili olduğu için önce bozunma, sonra kaynak yarıçapı değişir:
(0,002; 6) → (0,001; 6) → (0,0005; 6) → (0,00025; 6) → (0,002; 10) → (0,001; 10) → (0,0005; 10) → (0,00025; 10).

*A ölçütü (bilgi var mı):* E0'da bilgi değeri sıfırdan büyük (tohumlar arası %95 güven aralığı 0'ı dışlar).

*B. Hız taraması:* Seçilen ayarda kaynak hızı taranır; E1, E2 ve E3 hızları §24.7 kuralıyla sabitlenir. Hızla E3'e ulaşılamazsa yedek: sıçrama.

*C. Pozitif ve negatif kontrol (evrimsiz, §24.4):* Bellekli ağ, belleksiz ağı E0–E2'de belirgin biçimde geçmeli; N'de geçmemeli. Geçmezse ortamda bilgi olsa bile 4 birimli ağ onu kullanamıyor demektir; ağ kapasitesi sorunu ön kayıttan önce çözülür.

*D. Yaşanabilirlik pilotu (evrimli):* 5 koşul (N, E0, E1, E2, E3) × 2 tohum × 100 bin adım (~190 kuşak, Kademe 1 kuşak süresiyle). **Pilot betiği yalnızca şunları kaydeder:** nüfus, doğum, açlık ve yaşlılık ölümleri, kuşak süresi, tuz dengesi, kaynağın gerçek giriş hızı, nesli tükenme. **Kaydetmez:** bellek, plastisite, özellik dağılımları, kaynağa uzaklık, standart test kazancı. Böylece körlük tasarımla sağlanıyor, irade gücüne bırakılmıyor.

*D ölçütleri (her koşulda, her tohumda):*
- V1: Nesil tükenmesi yok.
- V2: Son yarıda ortalama nüfus < 0,8 × nmax (üst sınır seçilimi bozmasın).
- V3: Son yarıda nüfus hiç 200'ün altına düşmüyor (rastlantısal kayma baskın olmasın).
- V4: Tuz kayması < 10⁻³; bütün sayılar sonlu.
- V5 (yalnızca rapor, ölçüt değil): koşullar arası ortalama nüfus oranı; 3'ten büyükse ana analizde duyarlılık analizi zorunlu (§24.2 Ö-4).

*Ölçüt tutmazsa (sıra şimdi sabitlendi):*
1. V1 ya da V3 tutmuyorsa: seçim sırasındaki bir sonraki ayara geçilir (A'dan yeniden).
2. Yalnızca V2 tutmuyorsa: nmax artırılır (bellek ve hız izin verdiği ölçüde); olmazsa bir önceki ayara dönülür.
3. Tuz kaynak çevresinde tükeniyorsa (tanı: kaynak hücrelerinde N düşük, kimyasal yüksek): mix_cave 0,05'e çıkarılır.
4. Her deneme, sonucu ve gerekçesi raporlanır; hiçbir değişiklik bellek ölçülerine bakılarak yapılmaz.

*E. Ana koşu uzunluğu kuralı:* En yavaş koşulda en az 1000 kuşak ve en az 1 milyon adım; pilot kuşak süresinden hesaplanır, 100 bin adıma yuvarlanır. Bütçeyi aşarsa tohum sayısı değil süre önceliklidir; karar ön kayıtta yazılır.

**Kademe 1-R için:** V1–V5 ölçütleri ve körlük kuralı aynen geçerli. Etkenler: suyun berraklığı (depth_atten 0,05 / 0,10 / 0,15) ve hareket bedeli (§22.4b).

### 24.11 Güncel 1b-bellek tasarımı ve tamamlanan değişiklikler (26 Kasım 2026)

**Karar 6 (kullanıcı onayladı):** 1b'de yalnızca 0 koşulu. S'nin sorusu Kademe 1'de yanıtlandı; İ'nin öğrenme ilerlemesi sinyali bellek ölçüsüne zaman bilgisi sızdırıyor. 5 ortam × 10 tohum = 50 koşu.

**Güncel tasarım (tek yerde):**
- Ortam: mağara (ışık yok, günlük döngü yok, sabit karışma, sıcaklık kaynak sıvısından) (§24.9).
- Koşullar: N, E0, E1, E2, E3; tek eksen kaynağın hızı (§24.7). N'nin tanımı §24.12'de düzeltildi.
- Birincil ölçü M_zaman; ikincil M_dış ('atik'), M_hepsi, M_h, M_plast (§24.9).
- Öngörü: M_zaman bilgi değeriyle sıra korelasyonu gösterir (Ö17, §24.7). İstatistik planı §24.12'de.
- Ayar seçimi, aşamalar ve pilot ölçütleri §24.10.

**Kodda tamamlananlar (o6_jax_e.py sürüm 4; sürüm 3 o6_jax_e_v3.py olarak saklandı):**
- Gerçek kaynak girdisi sayacı (chem_in_w) ve pencere adım sayacı (win_t).
- `pilot_summary`: kör pilot özeti; yalnızca izinli 8 alan, başka alan eklenirse hata verir.
- `params_1b(kosul, ...)`: 1b ayar kalıbı. E1–E3 hızı verilmeden çalışmaz (yanlışlıkla varsayılanla koşu olmasın).
- Mağarada ışık alanı hesaplanmıyor (tam boyutta 24,2 ms/adım).
- Modül açıklamasındaki "toplam akış eşit" ifadesi "en yüksek (adlandırılan) akış eşit; gerçek giriş doyma nedeniyle daha düşük" olarak düzeltildi; sınamanın adı da.
- Homojen kaynak ('homojen', homo_flux) ve kaynaksız başlangıçta rastgele konum (§24.12).
- Sınamalar 58/58.

### 24.12 Red team 3 (26 Kasım 2026, değişiklikler tamamlandıktan sonra)

| No | Bulgu | Önem | Durum / öneri |
|---|---|---|---|
| R3-1 | **N negatif kontrol değildi.** 'dip' kaynağı Kademe 1'in köşedeki 150 hücrelik kayası; bütün dip değil. N'de güçlü bir eğim vardı. | Kritik | Düzeltildi: hacmin her hücresine eşit giren 'homojen' kaynak. Canlısız dengede kimyasal ve sıcaklık her yerde eşit (sınandı). |
| R3-2 | **(Karar: §24.13)** **Gerçek anlamda eğimsiz ve enerjisi eşlenmiş bir N kurulamıyor.** E0'ın gerçek girişi (canlısız ~4–6/adım) hacme eşit dağıtılınca derişim 0,006–0,06; alım derişimle orantılı (chem_rate · C) olduğundan canlılar bedelini karşılayamaz, N'nin nesli tükenir. Noktasal kaynak enerjiyi yoğunlaştırarak yaşamı mümkün kılıyor; yoğunlaşmanın kendisi kaynağın yapısının parçası. | Kritik (karar gerekli) | Seçenekler: (a) N'yi nüfus büyüklüğüne göre eşlemek: homo_flux, N'nin pilot nüfusu E0'ınkinin ±%20'si içinde kalacak biçimde ayarlanır (yalnızca yaşanabilirlik ölçüsü; izinli). Enerji girişi farkı raporlanır. Seçilimi belirleyen nüfus büyüklüğü eşlenmiş olur (§24.2 Ö-4). (b) N'yi çıkarmak; düşük bilgi ucunu yalnızca E3 temsil eder. **Öneri: (a).** N, varsayıma dayanmayan tek kontroldür; E3'ün bilgi değeri ölçümle tanımlanıyor. |
| R3-3 | **Ö17'nin istatistik planı yok.** 5 ortamla sıra korelasyonu zayıf: 5 noktalı Spearman'ın en küçük tek yönlü p değeri 1/120 ≈ 0,008. | Önemli | Öneri: Birincil test Jonckheere–Terpstra eğilim testi: 50 koşunun M_zaman değerleri, evrimden önce ölçülen bilgi değeri sırasıyla dizilmiş 5 grupta (sıra ön kayıtta sabit; bilgi değerlerinin güven aralıkları çakışan koşullar aynı sırada sayılır). İkincil: N ve E3'te M_zaman için eşdeğerlik testi (TOST); sınır, pozitif kontroldeki (evrimsiz optimize edilmiş bellekli ağ) E1 M_zaman değerinin %10'u. Böylece sınır keyfî değil, ortamın sunduğu en büyük bellek kazancına göre tanımlanır. |
| R3-4 | **Derinlik 32 katman, mağarada işlevsiz.** Işık yok, kaynak dipte; dikey eksen yalnızca yayılma hacmi. | Önemli (verim) | Öneri: 1b'de derinlik 8. Ölçülen: 24,2 → 15,7 ms/adım (%35 hızlı). Alan yarı iki boyutlu olduğu için menzil uzuyor (c_decay 0,002'de kimyasalın 0,01'in altına düştüğü uzaklık 28 → 34 hücre; 0,001'de 35 → 45). Bu bir ortam değişikliği; aşama A'dan önce karar verilmeli, çünkü bilgi ölçümü buna bağlı. |
| R3-5 | Kuşak süresi tahmini (~530 adım) Kademe 1 göletinden; mağarada farklı olabilir. | Küçük | Ana koşu uzunluğu kuralı zaten pilot kuşak süresine dayanıyor (§24.10 E). |
| R3-6 | Kimyasal başlangıçta 600 canlı kaynak çevresindeki sıcak hücrelere (C > 0,3) yığılıyor; ilk adımlarda yoğun rekabet ve darboğaz olabilir. | Küçük | Pilot ölçütleri son yarıya bakıyor; ilk çöküş raporlanır. Darboğaz başlangıç çeşitliliğini azaltabilir; bütün koşullarda aynı olduğu için karşılaştırmayı bozmaz. |
| R3-7 | Uzun koşuda nüfusun her 300 bin adımda bütün tohumlarda birlikte salınması. | Bilgi | Kayıt aralığı ile gün uzunluğunun örnekleme kayması; bkz. §21.1 notu. |
| R3-8 | Kod: çift sayım, sızıntı, rastgelelik denetimi. | — | Yeni sayaçlar (chem_in_w, win_t) pencereyle sıfırlanıyor; kör özet alan listesini doğruluyor; mağarada hava olayı süreci hâlâ hesaplanıyor ama hiçbir şeyi etkilemiyor (rastgele anahtar tüketimi aynı kalsın diye bırakıldı). Mağarada dönemsel girdi kalmadı: ışık, sıcaklık döngüsü, karışma ve hava olayları kapalı; kaynağın hareketi ilişkili rastgele yürüyüş, dönemsel değil. |

### 24.13 Red team 3 kararları (26 Kasım 2026, kullanıcıyla)

**Karar 1: N'nin kaynağı.** Kullanıcının sorusu: kaynak tüm hacim yerine küçük bir bölge olursa sorun çözülür mü, deney bozulur mu?
- *Yanıt:* Yaşanabilirliği çözer ama negatif kontrolü bozar. Enerjiyi bir bölgede yoğunlaştırmak, o bölgenin çevresinde kaçınılmaz olarak bir eğim (yani bilgi) yaratır. Küçük bölge kaynağı E0'ın kendisi: 'nokta' kaynağı zaten tek bir nokta değil, 6 hücre yarıçaplı bir disk (~113 hücre). Yoğun enerji ile eğimsizlik bu modelde birbirini dışlıyor, çünkü alım derişimle orantılı.
- *Karar:* Seçenek (a). N homojen kaynakla kurulur; homo_flux, N'nin pilot nüfusu E0'ınkinin ±%20'si içinde kalacak biçimde ayarlanır. Ayar yalnızca nüfusa bakılarak yapılır (yaşanabilirlik ölçüsü; §24.10 körlük kuralına uygun). N'nin gerçek enerji girişi E'lerden yüksek olacak; bu fark raporlanır. Seçilimin gücünü belirleyen nüfus büyüklüğü eşlenmiş olur (§24.2 Ö-4).
- *Ek sınırlılık (raporda):* N'de besin her yerde; E'lerde kaynak çevresinde kalabalık ve yerel tükenme var. Rekabetin biçimi farklı. N, "bilgi yok" kontrolüdür; "aynı ekoloji, bilgi yok" kontrolü değildir. Bu yüzden Ö17'nin birincil testi N'ye değil, bütün koşulların bilgi sırasına dayanır (Karar 2).
- *Aşama sırası:* homo_flux ayarı aşama D'de (yaşanabilirlik pilotu), E0 pilot nüfusu ölçüldükten sonra yapılır.

**Karar 2: Ö17 istatistik planı (kabul).**
- Birincil: Jonckheere–Terpstra eğilim testi. 50 koşunun M_zaman değerleri, evrimden önce ölçülen bilgi değeri sırasıyla dizilmiş 5 grupta sınanır. Sıra ön kayıtta sabittir; bilgi değerlerinin %95 güven aralıkları çakışan koşullar aynı sırada sayılır. Tek yönlü, α = 0,05.
- İkincil: N ve E3'te M_zaman için eşdeğerlik (TOST). Sınır Δ = pozitif kontrolde (evrimsiz optimize edilmiş bellekli ağ) E1'de ölçülen M_zaman'ın %10'u. Pozitif kontrol ön kayıttan önce yapıldığı için Δ ön kayıtta sayı olarak yazılır.
- İkincil ölçüler (M_dış, M_hepsi, M_h, M_plast) betimsel; Holm düzeltmesiyle aynı eğilim testi.

**Karar 3: 1b'de derinlik 8 katman (kabul).** Mağarada ışık yok, kaynak dipte; dikey eksen yalnızca yayılma hacmi. `params_1b` artık (128, 128, 8) kullanıyor. Ölçülen etkiler:
- Hız: 24,2 → 15,7 ms/adım (işlemci, tam boyut; %35 hızlı).
- Alan yarı iki boyutlu, menzil uzuyor (kimyasalın 0,01'in altına düştüğü uzaklık): c_decay 0,002'de 28 → 34, 0,001'de 35 → 45, 0,0005'te 47 → 64 hücre.
- §24.10'daki aday tablosu 32 katmanla hesaplanmıştı; aşama A bütün adaylar için 8 katmanla yeniden hesaplar. Seçim kuralı ve sırası değişmez.
- Kademe 1-R gölette kalır ve 32 katman kullanır (ışığın derinlikle sönümü orada sorunun parçası).

Kod: o6_jax_e.py sha256 (ilk 16) 192ee7b0ecb292e9; test_o6_e.py e38a4326a7a04c2a; 58/58.

### 24.14 Literatür taraması: benzer deneyler ve kurgumuz için çıkan riskler (26 Kasım 2026)

**Benzer çalışmalar (bulunanlar):**

| Çalışma | Ne yaptı | Bizimle ilişkisi |
|---|---|---|
| Grabowski ve ark. 2008–2013 (Avida) | Dijital organizmalarda kemotaksis benzeri yanıt ve bir adımlık bellek evrimleşti; bellek kullanımı yalnızca belirgin avantaj sağladığında evrimleşti ve organizmalar çoğu zaman bellek kullanmayan şaşırtıcı derecede başarılı stratejiler buldu. | En yakın öncül. Bulgusu bizim Kademe 1 sonucumuzla uyumlu ve 1b'nin riskini doğruluyor. |
| Goldstein ve Soyer 2008; Soyer ve Goldstein 2011 (sanal bakteriler) | Taksis evrimi simüle edildi. Tutarlı biçimde "uyumsal olmayan" dinamikler evrimleşti: yuvarlanma olasılığı doğrudan uyarana bağlanıyor (belleksiz). E. coli'deki uyumsal (bellekli) dinamik evrimleşmedi. Bazı koşullarda doğrusal ve uyumsal yanıtların başarımı örtüşüyor. | **Ana risk (L-1).** Belleksiz kinezis kaynağı bulabiliyor. |
| Celani ve Vergassola 2010; Gosztolai ve Barahona 2020 | Uyumsal olmayan yanıtla kemotaksis yayılma ağırlıklı (yığılma), uyumsal yanıtla yönlü sürüklenme ağırlıklı. Uyumun evrimini zamansal-uzamsal dalgalanmalar sürüklüyor. Hücresel bellek engebeli ortamlarda gezinmeyi iyileştiriyor, bellek ve dalgalanma zaman ölçekleri ayrıksa. | Hareketli kaynak tasarımını destekliyor. Durağan kaynakta (E0) belleksiz yığılma yeterli olabilir. |
| Mattingly ve ark. 2021, 2026 | E. coli'nin eğim tırmanma hızı aldığı bilgi miktarıyla sınırlı ve bu sınıra yakın çalışıyor; bilgiyi sınırlayan, fiziksel molekül sayımı değil hücrenin kendi gürültülü sinyal işlemesi. | Bilgi ölçümü yaklaşımımızı destekliyor; "bilgi hızı" (bit/adım) daha doğru ölçü. |
| Becker, Mugler, ten Wolde 2015 | E. coli'nin yanıt çekirdeğinin bütünleme süresi, hızlı yanıt ile gürültü bastırma arasındaki ödünleşimden çıkıyor. | Belleğin en uygun zaman ölçeği ortama bağlı; bilgi ölçümünü birkaç T için yapma kararını destekliyor. |
| Bergstrom ve Lachmann 2004–2005; Donaldson-Matasci ve ark. 2010 | Bilginin uyum değeri, karşılıklı bilgi ile karar kuramsal değerin bileşimi; ortamın entropisi uyum değerine üst sınır koyuyor; yalnızca bazı durumlarda ikisi eşit. | **Kavramsal risk (L-2).** Bilgi miktarı (ΔI), belleğin uyum değerini değil üst sınırını verir. |
| Kozielska ve Weissing 2024 | Sinir ağı modelinde öğrenme kolayca evrimleşti ama sabit ortamlarda ve kısa ömürlü canlılarda daha az. Evrimleşen strateji değişim sıklığı ve büyüklüğüyle şaşırtıcı biçimde az değişti; ömür ve kaynak dağılımıyla çok değişti. Bazı tekrarlarda öğrenme kayboldu ve yeniden evrimleşti; tekrarlar arası fark büyüktü. | **Karıştırıcı riski (L-3, L-4).** |
| Pontes ve ark. 2020 (Avida) | Kuşaklar boyunca kararlı örüntüler refleksleri, kuşaklar arasında değişip ömür içinde kararlı kalan örüntüler öğrenmeyi besledi; refleksler öğrenmenin yapı taşı. | Stephens çerçevesini ve 1c sıralamasını destekliyor. |
| Marstaller, Hintze, Adami 2013 | Temsilin bilgi kuramsal ölçüsü (R), evrimde artıyor. | İleride bellek içeriği için ek ölçü adayı. |

**Bulamadığım (bu, olmadığı anlamına gelmez):** evrimden önce ölçülen "geçmişin bilgi değerini" ortamlar arası ön kayıtlı bir öngörü değişkeni olarak kullanan ve evrimleşen bellek kullanımını sıfırlama ile işlevsel olarak ölçen bir çalışma. Kurgumuzun özgün katkısı burada olabilir; makale aşamasında daha geniş tarama gerekir.

**Kurgumuz için çıkan riskler ve öneriler:**

- **L-1 Belleksiz kinezis (kritik).** Modelde yuvarlanma çıkışı o anki kimyasal girdisine bağlanabilir; uyku da kimyasalın yüksek olduğu yerde durmayı sağlar. Bu, belleksiz yığılmadır (Goldstein ve Soyer'in uyumsal olmayan dinamikleri). Özellikle durağan kaynakta (E0) bilgi değeri yüksek çıkıp bellek kullanımı düşük kalabilir. Bu Ö17'yi yanlış nedenle çürütür. Zaman sıfırlaması kinezisi bozmaz (kimyasal girdisi kalır); yani M_zaman zaten "kinezisin ötesindeki bellek" ölçüsüdür, ölçü doğru. Sorun öngörü değişkeninde (L-2).
- **L-2 Öngörü değişkeni (kritik).** ΔI, belleğin uyum değerinin yalnızca üst sınırı. Öneri: Ö17'nin sıralama değişkeni, pozitif kontrolden gelen **belleğin uyum değeri** ΔF olsun: aynı ortamda evrimsiz optimize edilmiş bellekli ağın kazancı eksi belleksiz ağın kazancı (belleksiz ağ kinezisi bulabilir; yani ΔF kinezisin ötesindeki değeri ölçer). ΔI ikincil ve açıklayıcı. Öngörü: "Evrimleşen M_zaman, ortamın sunduğu bellek değeriyle (ΔF) sıralı artar." Bu döngüsel değil: ΔF neyin mümkün olduğunu söyler; soru, rekabet, kayma ve ekolojik geri beslemeli bir nüfusta evrimin bunu bulup bulmadığıdır. Grabowski'nin bulgusu, bunun önemsiz olmayan bir soru olduğunu gösteriyor.
- **L-3 Ömür karıştırıcısı (önemli).** Kozielska ve Weissing'e göre ömür, öğrenmenin evrimini değişim hızından daha güçlü etkiliyor. Bilgisi düşük ortamlar büyük olasılıkla daha zor (daha çok açlık) olacak ve ömrü kısaltacak; bu da belleği azaltıp Ö17'yi yanlış nedenle doğrulayabilir. Öneri: her koşulda ortalama ömür ve ölüm nedenleri raporlanır (pilotta izinli alanlar); ikincil analizde ömür ortak değişken olarak girer. Nüfus eşlemesi bunu çözmez.
- **L-4 Tekrarlar arası değişkenlik ve kaybolup yeniden evrimleşme (önemli).** Öneri: (a) M_zaman yalnızca sonda değil, ana koşu boyunca birkaç kontrol noktasında ölçülür (ön kayıtta sabit; birincil test son noktada). (b) Güç hesabı: Kademe 1'in yayımlanmış M_bellek dağılımı (30 koşu) değişkenlik tahmini olarak kullanılır; 10 tohumun yetip yetmediği ön kayıttan önce hesaplanır. Yeni veriye bakılmaz.
- **L-5 Bilgi hızı (küçük).** Bilgi ölçümü bit/adım olarak da raporlanır (Mattingly).
- **L-6 Pozitif kontrolün belleksiz kolu (önemli).** Belleksiz ağ ailesi, kinezisi bulabilecek kadar serbest olmalı (yuvarlanma ve uyku çıkışları açık). Böylece ΔF gerçekten "belleğin katkısı" olur, "hareket yeteneğinin katkısı" değil.

### 24.15 Literatür önerilerinin uygulanması (26 Kasım 2026, kullanıcı onayladı)

**Ö17 yeniden yazıldı (veriden önce, ikinci kez; gerekçe §24.14 L-1, L-2):** *Evrimleşen bellek kullanımı (M_zaman), ortamın sunduğu belleğin uyum değeriyle (ΔF) sıralı olarak artar. ΔF, evrimden önce aynı ortamda ölçülen, bellekli en iyi stratejinin kazancı eksi belleksiz en iyi stratejinin kazancıdır. Belleksiz strateji kinezisi (yuvarlanmayı ya da durmayı o anki kimyasala bağlamayı) bulabildiği için ΔF, kinezisin ötesinde belleğin kattığı değeri ölçer.* Bilgi değeri ΔI ikincil, açıklayıcı ölçü (bilginin uyum değerinin üst sınırı; Bergstrom ve Lachmann).

**ΔF'nin ölçümü (pozitif kontrol, §24.4'ün yerini alır):**
- Para birimi: standart test (100 klon, üreme yok, 3000 adım, ortalama kazanç). M_zaman da aynı testle ölçüldüğü için iki ölçü aynı birimde.
- İki yol, ikisi de raporlanır: (1) **Elle yazılmış stratejiler** (eniyileyicinin başarısından bağımsız alt sınır): belleksiz kinezis (yuvarlanma o anki kimyasal düzeyine bağlı), belleksiz rastgele yüzme, bellekli zamansal karşılaştırma (kimyasal düştüyse yuvarlan; E. coli kuralı). (2) **Evrim stratejisi (ES)** ile eniyilenmiş iki ağ ailesi: bellekli ve belleksiz ('zaman' sıfırlaması baştan açık; yuvarlanma ve uyku çıkışları serbest, kinezisi bulabilir). Her aile için birden çok yeniden başlatma; en iyisi alınır.
- ΔF = max(bellekli) − max(belleksiz), iki yolun büyüğü. Güven aralığı test tohumları üzerinden.

**Sıralama ve E3:** Koşulların sırası ΔF'ye göre. Bilgi ölçümüyle (ΔI) seçilen E3 hızı, ΔF(E3) eşdeğerlik sınırı içinde sıfırsa kabul edilir; değilse daha yüksek hız ya da sıçrama denenir.

**İstatistik planı (güncel):**
- Birincil: Jonckheere–Terpstra eğilim testi; 5 grup ΔF sırasıyla dizilir (güven aralıkları çakışan koşullar aynı sırada). Tek yönlü, α = 0,05. Son kontrol noktasındaki M_zaman.
- İkincil 1: N ve E3'te M_zaman için eşdeğerlik (TOST). Sınır Δ = ES ile eniyilenmiş bellekli ağın koşullar arasındaki en yüksek M_zaman'ının %10'u.
- İkincil 2 (L-3): M_zaman ~ ΔF + ortalama ömür (koşul rastgele etki); ömür karıştırıcısının payı.
- İkincil 3 (L-4): M_zaman 4 kontrol noktasında (koşu uzunluğunun %25, 50, 75, 100'ü); kaybolup yeniden evrimleşme betimsel raporlanır.
- İkincil 4: M_dış, M_hepsi, M_h, M_plast için aynı eğilim testi, Holm düzeltmesi.

**Güç hesabı (kaba, Kademe 1'in raporlanmış güven aralığından):** Kademe 1'de M_bellek farkının %90 aralığı genişliği 0,111 (grup başına 30) → koşu başına SD ≈ 0,13. Simülasyon (2000 tekrar, Jonckheere–Terpstra normal yaklaşım):

| Etki biçimi | n = 10 | n = 15 | n = 20 |
|---|---|---|---|
| Doğrusal, sıra başına 0,03 | 0,72 | 0,85 | 0,93 |
| Doğrusal, sıra başına 0,04 | 0,89 | 0,97 | 1,00 |
| Basamak (N, E3 = 0; diğerleri δ), δ = 0,06 | 0,36 | 0,49 | 0,57 |
| Basamak, δ = 0,08 | 0,52 | 0,69 | 0,79 |

*Kural (şimdi sabitlendi):* Beklenen etki δ_b = ES bellekli ağın E koşullarındaki M_zaman'ının yarısı (evrimin en iyinin yarısına ulaştığı varsayımı). Tohum sayısı, basamak biçiminde %80 güç verecek en küçük n (en az 10), bütçe izin verdiği ölçüde. SD, Kademe 1'in ham verisinden (bilgisayardaki analiz çıktısı) yeniden hesaplanır; yeni veriye bakılmaz. Bütçe yetmezse güç ön kayıtta açıkça yazılır.

**Kod (sürüm 5):** ömür sayacı (ölüm yaşı toplamı ve sayısı, pencere başına); pilot özetinde 'lifespan' (izinli alan). Sınamalar 60/60. sha256 (ilk 16): o6_jax_e.py a4308bb6c2eec56c, test_o6_e.py 72d8c1ef7ae19e3c. Sürüm 4, o6_jax_e_v4.py olarak saklandı.

**Güncel aşama sırası (§24.10'un yerini alır):**
- A. Bilgi ölçümü (ΔI), 8 aday ayar, E0 → ayar seçimi (§24.10 kuralı).
- B. ΔI hız taraması → E1, E2, E3 aday hızları.
- C. Belleğin değeri (ΔF): elle yazılmış stratejiler + ES, beş koşulda → sıralama, E3 doğrulaması, eşdeğerlik sınırı, beklenen etki.
- D. Yaşanabilirlik pilotu (kör) + N'nin homo_flux eşlemesi.
- E. Güç → tohum sayısı; pilot kuşak süresi → koşu uzunluğu.
- F. Ön kayıt.

### 24.16 Son değerlendirme ve red team 4 (26 Kasım 2026)

| No | Bulgu | Önem | Öneri |
|---|---|---|---|
| F-1 | **Eniyileyici yetersizse ΔF düşük çıkar ve sıralama yanlış olur.** ES belleği kullanan çözümü bulamayabilir. | Önemli | Elle yazılmış stratejiler eniyileyiciden bağımsız bir alt sınır veriyor (§24.15). ES için birden çok yeniden başlatma. ES'in elle yazılmış bellekli stratejiyi geçemediği koşul raporlanır. |
| F-2 | **Erişilebilirlik ile değer karışabilir.** Goldstein ve Soyer'de E. coli'nin bellekli dinamiği daha iyi olabilecekken evrimleşmedi. ΔF > 0 ama M_zaman ≈ 0 çıkarsa bu "bellek değersiz" değil, "evrim belleğe ulaşamadı" demek olabilir. | Önemli | Yorum ağacı ön kayda yazılır: (a) ΔF > 0 ve M sıralı artıyor → Ö17 tuttu. (b) ΔF > 0, M ≈ 0 her yerde → erişilebilirlik sınırı; izleyen deney: ES bellekli genomlarıyla başlatılan nüfuslarda bellek korunuyor mu (kararlılık mı erişim mi). (c) ΔF ≈ 0 her yerde → ortam belleği ödüllendirmiyor; Ö17 sınanamadı (çürütülmedi). (d) ΔF ≈ 0 ama M > 0 → bellek yan ürün ya da sürüklenme; çürütücü. |
| F-3 | **ES'in hesap yükü bilinmiyor.** Tam boyutlu gölette (128×128×8) 64 aday × 3000 adım × ~100 kuşak ≈ 19 milyon gölet adımı, beş koşul ve iki aile için. | Önemli | Kodlamada önce ölçüm (dizüstü ekran kartında toplu çalıştırma). Gerekirse ES aynı ortamın küçük bir kopyasında değil, aynı göletin daha kısa testinde (ör. 1000 adım) yapılır ve en iyi adaylar tam testle yeniden değerlendirilir. Bulut seçeneği (§22.4c) açık. |
| F-4 | **Güç düşük olabilir.** Basamak biçiminde n = 10 ile δ = 0,08'de güç 0,52. Kademe 1'de M_bellek ortancası 0,006 idi. | Önemli | §24.15 kuralı: tohum sayısı beklenen etkiden hesaplanır. Derinlik 8 ile koşu başına maliyet düştüğü için n = 20 olası (kaba tahmin: ekran kartında 50 koşu × 1 milyon adım ≈ 7 saat; 100 koşu ≈ 14 saat; ölçülecek). |
| F-5 | **SD tahmini kaba.** Farkın güven aralığından geri hesaplandı; M'nin dağılımı ağır kuyruklu olabilir (Kademe 1'de Wilcoxon kullanılmıştı). | Küçük | Ham veriyle yeniden hesaplanır; güç simülasyonu ham verinin kendisinden yeniden örnekleme (bootstrap) ile tekrarlanır. |
| F-6 | **Ölçülerin para birimi tutarlı mı?** ΔF ve M_zaman ikisi de standart testte kazanç farkı. Ama M_zaman göreli (oran) ise ΔF de oran olmalı. | Küçük | Kodlamada ikisi de aynı formülle (göreli kazanç kaybı) hesaplanır; sınamayla doğrulanır. |
| F-7 | **Sıralama değişkeni de bir ölçüm; belirsizliği var.** | Küçük | Güven aralıkları çakışan koşullar aynı sırada (bağ). Duyarlılık: ΔF yerine ΔI sırasıyla aynı test (ikincil). |
| F-8 | **Kademe 1-R sırası.** Genel planda K1-R, 1b'den önce. 1b tasarımı bitti ama K1-R'nin pilotu ve ön kaydı da gerekiyor. | Bilgi | Kodlama sırası: önce ortak araçlar (bilgi ölçümü, elle yazılmış stratejiler, ES, kör pilot betiği); bunlar hem K1-R hem 1b için kullanılabilir. |

**Değerlendirme:** Tasarım artık literatürdeki üç bilinen tuzağa karşı korumalı: belleksiz kinezis (ΔF'nin belleksiz kolu ve M_zaman'ın tanımı), bilginin değer sanılması (ΔF birincil, ΔI ikincil) ve ömür karıştırıcısı (ortak değişken). Kalan en büyük belirsizlik, evrimin bellekli çözüme erişip erişemeyeceği; bu bir tasarım kusuru değil, deneyin yanıtlayacağı sorulardan biri ve yorum ağacı bunu önceden ayırıyor.

### 24.17 Red team 4 düzeltmeleri, çalıştırma planı ve proje paketi (26 Kasım 2026)

- **F-6 (uygulandı):** `goreli_kayip` ve `bellek_olculeri` modüle eklendi; evrimleşen genomların M_* ölçüleri ve belleğin uyum değeri ΔF aynı işlevle, Kademe 1 tanımıyla ((tam − kısıtlı) / tam) hesaplanacak.
- **Bulunan hata (düzeltildi):** Standart testte kaynak konumu 128'lik gölete göre sabit yazılmıştı (63,5; 63,5); farklı boyutlu gölette kaynak dışarı düşüyordu. Artık gölet merkezinden hesaplanıyor (`test_src`). Ana deneyleri etkilemiyordu (hepsi 128'lik gölette).
- **Yeni betikler:** o6_uzun_analiz.py (uzun koşu; gün evresi düzeltmeli), o6_k1_guc.py (Kademe 1 ham bellek verisi ve yeniden örneklemeli güç hesabı), o6_hiz_e.py (ekran kartında hız). Sahte verilerle sınandı.
- **Çalıştırma planı:** proje_paketi/03_CALISTIRMA_PLANI.md, Adım 0–5 (uzun koşu bittikten sonra).
- **Sınamalar:** 62/62. sha256 (ilk 16): o6_jax_e.py 598c8d4246c87479; test_o6_e.py f50b991df75adbd7.
- **Proje paketi** (proje_paketi.zip) ve **arkadaş paketi** (arkadas_paketi.zip) hazırlandı. Arkadaş paketi temiz bir klasöre açılınca sınamalar 62/62 geçti. Yeni modülün o6_kademe1.py'ye bağımlı olduğu bu denemede görüldü; dosya ortam_E klasörüne de kondu.

### 24.18 Aşama A–B betiği (o6_bilgi.py), önceden sabitlenen ayarlar ve red team 5 (27 Kasım 2026, veriden önce)

**Betik:** o6_bilgi.py sürüm 1, sınamalar test_o6_bilgi.py (13/13). Bulut çalışma alanında, işlemcide yazıldı ve sınandı. Ekran kartı gerekmez. Yalnızca küçük gölette (48 × 48 × 4) uçtan uca denendi. Küçük gölet sayıları veri değildir ve hiçbir seçimde kullanılmadı.

**Ölçüm (§24.7'nin somutlaşması):**
- *İzleyiciler:* öğrenmeyen, evrimleşmeyen ve kaynak tüketmeyen yüzücüler. Yuvarlanma olasılığı sabittir. Başlangıçta göletin her yerine düzgün dağılırlar. Alan canlısızdır.
- *Soru:* y_t = 1 ⇔ C_{t+k}(p_t + k·yön_t) > C_t(p_t). Alan gerçek ve gürültüsüzdür; kaynağın hareketi soruya dahildir.
- *(a) şu anki girdiler:* gürültülü kimyasal ve sıcaklık. Bunlar 'zaman' sıfırlamasının bıraktığı girdilerdir.
- *(b) geçmiş:* son T adımın gürültülü kimyasal, sıcaklık ve enerji değişimi (dEin) girdileri.
- *Bilgi değeri:* ΔI(T) = CE(a) − CE(b, T), bit/örnek. Ridge cezalı lojistik bağlanımla ölçülür. İzleyicilerin yarısıyla eğitilir, öbür yarısında ölçülür.
- *Canlının girdileriyle eşleşme:* kimyasal, sıcaklık ve dEin, motordaki perceive/step ile aynı tanımla hesaplanır. Bedel biçimi, tek başına uyanık bir kimyasal üreticininkidir; sınamada motorla fark 1,4·10⁻⁸ çıktı. Kaynak hareketi motorla aynı rastgele sayı zincirini kullanır ve birebir aynıdır (sınandı). Organik, atık, ışık ve ışık yönü girdileri alınmaz: mağarada izleyiciler için bunlar sabit ya da saf gürültüdür. Enerji düzeyi girdisi de alınmaz (izleyicinin enerji deposu yok; yavaş kanal, §24.2 Ö-5).

**Önceden sabitlenen ayarlar:**

| Ayar | Değer | Gerekçe |
|---|---|---|
| Soru ufku k | 5 adım | Ortalama koşu uzunluğunun (10) yarısı; kısa vadeli yön kararı |
| Yuvarlanma olasılığı | 0,1 (ikincil duyarlılık: 0,3) | E. coli benzeri koş-yuvarlan; politikaya bağımlılık ikincil olarak raporlanır |
| T listesi | 1, 2, 4, 8, 16, 32; **birincil T = 32** | Ağın zaman sabiti uzun olabilir; T = 1 yalnızca dEin kanalını ölçer |
| Eşitlik eşiği | \|ΔC\| < 10⁻⁶ olan örnekler dışarıda; oranı raporlanır | Eğimsiz bölgede soru tanımsız |
| Duvara dönük örnekler | Dışarıda (ilk adım atılamıyorsa); oranı raporlanır | Soru tanımsız (red team 5, RT-4) |
| Ölçek | 600 izleyici, 3000 adım, her 6 adımda bir örnek, tohum başına ~300 bin örnek | Aşırı uyum yanlılığı ~5·10⁻⁴ bit (eksi yönde, tutucu) |
| Tohumlar | 101–106 (6) | Evrim tohumlarından ayrı |
| Ön koşu | Kaynak hareket ediyorsa n_warm = 5 / c_decay adım; durağansa 0 | Alanın kaynağın hareketine oturması |
| Güven aralığı | Tohumlar üzerinden t dağılımıyla %95 | §24.10 A ölçütü |

**Aşama A:** §24.10'daki 8 aday sırayla ölçülür ve E0 kullanılır. Ölçüt: tohumlar üzerinden %95 güven aralığının alt sınırı > 0. Seçilen ayar, ölçütü karşılayan ilk adaydır. Her aday için canlısız alan profili de yazılır (§24.10 tablosunun 8 katmanlı hâli, §24.13): uzaklığa göre C, C'nin 0,01'in altına düştüğü uzaklık, toplam stok, gerçek giriş.

**Aşama B:** Seçilen ayarda hız ızgarası taranır: 0,001; 0,002; 0,005; 0,01; 0,02; 0,05; 0,1; 0,2; 0,5; 1,0 hücre/adım. Ayrıca E0 ve N (2 tohum) ölçülür. Yedek ızgara sıçrama oranıdır: 10⁻⁴; 3·10⁻⁴; 10⁻³; 3·10⁻³; 10⁻²; 3·10⁻².
- *E3 (kural §24.7, onaylı):* ΔI'nin ortalaması ölçülen en yüksek değerin %10'una inen en küçük hız. Hızla inilemezse sıçrama ızgarası denenir.
- ***E1 ve E2 (kullanıcı onayladı, 28 Kasım 2026, 03:37; B'den önce):*** E3'ten yavaş ızgara noktaları arasından seçilir. E1, ΔI'si en yüksek değerin 0,7'sine; E2, 0,4'üne en yakın olan hızdır. Aynı nokta çıkarsa E1 bir sonraki en yakın noktayı alır; E1 < E2 olacak şekilde sıralanır. Bu seçim yalnızca hız düzeylerini belirler. Birincil sıralama aşama C'deki ΔF'dir (§24.15).

**Red team 5 (kod ve ölçüm):**

| No | Bulgu | Önem | Durum |
|---|---|---|---|
| RT-1 | **dEin neredeyse gürültüsüz bir kimyasal okumasıdır.** Kazanç gerçek C ile orantılı, gürültü yok. Bu yüzden şu anki gürültülü kimyasal girdisiyle bir önceki adımın temiz okuması karşılaştırılabilir; tek adımlık zaman karşılaştırması güçlüdür. Bu, canlının gerçek kanalıdır (Kademe 1'den beri). | Önemli (yorum) | ΔI(T = 1) yalnızca bu kanalı ölçer ve ayrıca raporlanır. 'zaman' sıfırlaması bu kanalı da kapattığı için M_zaman ve ΔF'nin belleksiz kolu tutarlıdır. |
| RT-2 | dEin, hareket bedeli üzerinden son adımda yer değiştirilip değiştirilmediğini de taşır (duvar algısı). | Bilgi | Gerçek kanal; korunur. |
| RT-3 | İzleyiciler düzgün dağılır. Ortalama ΔI, eğimin zayıf olduğu uzak bölgelerle seyrelir; canlılar ise kaynağa yakın yaşar. | Önemli (yorum) | A ölçütü (> 0) etkilenmez. B'de bütün hızlar aynı dağılımla karşılaştırılır. Uzaklık katmanlarına göre ΔI (0–10, 10–20, 20–40, 40+) betimsel olarak raporlanır. |
| RT-4 | Duvara dönük izleyicide soru "yerimde kalırsam alan artar mı?" sorusuna dönüşüyordu. | Önemli | **Düzeltildi:** bu örnekler dışarıda; oranı raporlanır (küçük gölette ~%48, 4 katman nedeniyle). |
| RT-5 | Doğrusal sınıflandırıcı gözlenmeyen yuvarlanmalara göre koşullama yapamaz; ΔI bir alt sınırdır. | Küçük | Tutucu yönde: E3 gerçekte olduğundan yavaş bir hızda seçilebilir. Bunu §24.15'teki ΔF(E3) doğrulaması yakalar. |
| RT-6 | ΔI sabit yuvarlanma politikasına bağlıdır. | Küçük | İkincil duyarlılık: `--p_yuvarlan 0.3`. |
| RT-7 | Aşırı uyum: 97 öznitelik ve ~150 bin eğitim örneğinde yanlılık ~5·10⁻⁴ bit, eksi yönde. | Küçük | Bilgisiz yapay veride en büyük \|ΔI\| 7·10⁻⁴ (sınama). |
| **RT-8** | **E3'e hızla ulaşılamayabilir (veriden önce yazılan beklenti).** Kimyasalın kendisi besindir. Alanda eğim olduğu sürece zamansal karşılaştırma, nerede daha çok besin olduğunu söyler. Kaynağın hareketi eğimi yaymakla birlikte ortadan kaldırmaz: yayılma, izi her zaman düzgün bir alana çevirir. Küçük gölet denemesinde (veri değil) 1,0 hücre/adım hızda ΔI, en yüksek değerin yaklaşık üçte ikisinde kaldı. Sıçrama da bunu değiştirmeyebilir: her sıçramadan sonra eski iz 1/c_decay zaman ölçeğinde söner ve yeni iz kurulur; eğim yine vardır. | **Kritik (tasarım)** | Karar B'nin tam ölçekli sonucundan sonra, ön kayıttan önce verilecek. Seçenekler: (i) sıçrama yedeği; (ii) E3'ü kaldırmak; düşük bilgi ucunu yalnızca N temsil eder ve Ö17 testi N, E0, E1, E2 üzerinde ΔF sırasıyla yapılır; (iii) E3'ü bilgiyi gerçekten yok eden bir ortamla yeniden tanımlamak, örneğin k adımdan kısa ölçekte titreşen bir kaynak alanı. (iii) yeni bir ortam yapısıdır; tutumluluk kuralı gereği gerekçesi ve öngörüsüyle kayda geçmeden eklenmez. |
| RT-9 | Durağan alanda ön koşu yok, hareket eden kaynakta n_warm. | Bilgi | Tasarım. |
| RT-10 | §24.14 L-5'teki "bilgi hızı" uygulanmadı; ΔI karar örneği başına bittir. | Küçük | Raporda yazılır. |

**Hız (bulut işlemcisi, 2 çekirdek, tam boyut 128 × 128 × 8):** 3000 adımlık kayıt (600 izleyici) 9 s; sınıflandırıcının 7 uydurması 2 s; ısınma (c_decay 0,002) 3 s. Aşama A yaklaşık 15 dakika sürer. Aşama B, en küçük bozunmada ön koşu nedeniyle en çok ~1 saat sürer. İkisi de ekran kartını beklemeden bulutta çalışabilir.

**Sıra:** A → (seçim kuralıyla ayar) → B → E1/E2 kuralının onayı ve RT-8 kararı → aşama C (ΔF). Hiçbiri evrim çalıştırmaz ve hiçbiri bellek ya da uyum ölçüsü üretmez.

### 24.19 Çalıştırma planı Adım 2–5 sonuçları (28 Kasım 2026, 03:35)

**Adım 2–3:** Yedi dosyanın özetleri KOD_LISTESI.md ile aynı. Ekran kartında test_o6_e.py 62/62, test_o6_bilgi.py 13/13 (dE farkı 3,2·10⁻⁸; alan farkları 0).

**Adım 4, hız (GTX 1650):**

| İş | Toplu | Koşu başına ms/adım | Tahmin |
|---|---|---|---|
| 1b evrimli koşu (128×128×8) | 1 / 4 / 8 / 16 / 32 | 2,40 / 1,00 / 0,67 / 0,59 / 0,56 | 50 koşu × 1 milyon adım ≈ 8 saat; 100 koşu ≈ 16 saat |
| ES değerlendirmesi (100 klon, üremesiz) | 8 / 16 / 32 / 64 | 0,44 / 0,39 / 0,37 / 0,36 | Aday başına ~1,1 s (3000 adım); 64 aday × 100 kuşak ≈ 2 saat (bir ortam, bir aile) |
| K1-R gölet (128×128×32) | 1 / 10 | 2,71 / 1,49 | 90 koşu × 1 milyon adım ≈ 37 saat |

Çıkarım: 1b ana koşusu dizüstüne sığar (toplu 16). ES en ağır kalem: 5 ortam × 2 aile ≈ 20 saat, yeniden başlatmalar ve 3 test tohumuyla birkaç katı. Önlemler aşama C tasarımında: kısa testle eleme (F-3), aday/kuşak sayısı, bulut. K1-R'nin 1b'ye göre sırası hesap yüküyle birlikte yeniden değerlendirilecek.

**Adım 5, Kademe 1 ham bellek verisi ve güç (yayımlanmış veri):** M_bellek (90 koşu): 0'da ortanca 0,0060, ortalama 0,0221, SD 0,0722; İ'de −0,0150 / −0,0659 / 0,1720; S'de 0,0128 / 0,0299 / 0,1226. 0 koşulunun artıkları yeniden örneklenerek Jonckheere–Terpstra gücü (tek yönlü, α = 0,05, 4000 tekrar):

| Biçim | n | δ = 0,01 | 0,02 | 0,03 | 0,04 | 0,06 | 0,08 |
|---|---|---|---|---|---|---|---|
| Basamak | 10 | 0,21 | 0,33 | 0,49 | 0,71 | 0,90 | 0,99 |
| Basamak | 15 | 0,27 | 0,45 | 0,66 | 0,86 | 0,98 | 1,00 |
| Basamak | 20 | 0,33 | 0,54 | 0,76 | 0,93 | 0,99 | 1,00 |
| Basamak | 30 | 0,43 | 0,67 | 0,89 | 0,99 | 1,00 | 1,00 |
| Doğrusal | 10 | 0,68 | 0,98 | 1,00 | 1,00 | 1,00 | 1,00 |

- Güç §24.15'teki kaba tahminden çok yüksek: gerçek SD daha küçük (0,072 ve 0,13) ve dağılım ağır kuyruklu; sıra testi bundan yararlanıyor.
- Basamak biçiminde %80 güç: δ ≥ 0,06 → n = 10; δ = 0,04 → n = 15; δ = 0,03 → n ≈ 25.
- Sınırlılık: dağılım belleğin işe yaramadığı Kademe 1 ortamından; 1b'de değişkenlik artabilir (İ'de SD 0,172). Kesin n, §24.15 kuralıyla aşama C'den sonra belirlenir.

**Colab, NVIDIA L4 (28 Kasım 2026, 05:07; 22,5 GB; 2,33 işlem birimi/saat; hesapta ~600 birim):**

| İş | GTX 1650 (en iyi) | L4 (en iyi) | Hızlanma | L4 süre / birim |
|---|---|---|---|---|
| 1b evrimli koşu | 0,56 ms/adım (toplu 32) | 0,152 ms/adım (toplu 8) | ~3,8× | 50 koşu ≈ 2,1 saat (~5 birim); 100 koşu ≈ 4,2 saat (~10) |
| ES değerlendirmesi | 0,36 (toplu 64) | 0,084 (toplu 8) | ~4,3× | bir ortam × bir aile ≈ 0,4 saat; 5 × 2 ≈ 4 saat (~10); 9 kat büyütülse ~85 birim |
| K1-R gölet (32 katman) | 1,49 (toplu 10) | 0,51 (toplu 1) | ~2,9× | 90 koşu ≈ 13 saat (~30) |

L4'te küçük toplular (4–8) en hızlı; büyük toplularda koşu başına süre artıyor (tek ölçüm; asıl betiklerde yeniden ölçülecek). Karar: ağır işler (ES, K1-R, 1b ana koşusu) Colab'da, kayıt noktalı defterlerle; dizüstü yedek. Drive düzeni: 04_DRIVE_DUZENI.md.

---

### 24.20 Aşama A ve B sonuçları; RT-8 doğrulandı (28 Kasım 2026, 04:15)

Bulut çalışma alanında (işlemci) çalıştırıldı. Kod: o6_bilgi.py `7832c370a8a24cc4`, o6_jax_e.py `598c8d4246c87479`. Bu ölçümler yalnızca ortamın fiziğine dair; evrim, bellek ya da uyum ölçüsü yok. Dosyalar: bilgi_A.json, bilgi_B.json, bilgi_B_sicrama.json.

**Aşama A (E0, 6 tohum; ΔI bit/örnek, birincil T = 32):**

| c_decay | src_R | ΔI (T=32) [%95 GA] | ΔI (T=1) | ΔI (T=4) | C < 0,01 uzaklığı | Gerçek giriş | Uzaklığa göre ΔI (0–10 / 10–20 / 20–40 / 40+; tohum 101) |
|---|---|---|---|---|---|---|---|
| 0,002 | 6 | 0,056 [0,046; 0,067] | 0,002 | 0,053 | 34 | 5,48 | 0,26 / 0,34 / 0,16 / 0,00 |
| 0,001 | 6 | 0,067 [0,047; 0,086] | 0,001 | 0,060 | 46 | 4,56 | 0,27 / 0,30 / 0,27 / 0,01 |
| 0,0005 | 6 | 0,099 [0,069; 0,128] | 0,001 | 0,086 | 69 | 3,85 | 0,26 / 0,26 / 0,33 / 0,05 |
| 0,00025 | 6 | 0,147 [0,110; 0,184] | 0,001 | 0,123 | > 90 | 3,30 | 0,24 / 0,28 / 0,32 / 0,11 |
| 0,002 | 10 | 0,071 [0,054; 0,087] | 0,001 | 0,066 | 40 | 9,80 | 0,21 / 0,32 / 0,24 / 0,00 |
| 0,001 | 10 | 0,084 [0,056; 0,111] | 0,001 | 0,076 | 53 | 7,63 | 0,18 / 0,30 / 0,31 / 0,02 |
| 0,0005 | 10 | 0,120 [0,084; 0,156] | 0,001 | 0,106 | 84 | 6,06 | 0,15 / 0,31 / 0,31 / 0,07 |
| 0,00025 | 10 | 0,172 [0,131; 0,213] | 0,000 | 0,145 | > 90 | 4,89 | 0,14 / 0,32 / 0,30 / 0,14 |

- **Seçilen ayar (§24.10 kuralı, sıradaki ilk geçen): c_decay = 0,002, src_R = 6.** Bütün adaylar ölçütü geçti.
- Ortalama ΔI düşük (0,06 bit), çünkü düzgün dağılmış izleyicilerin çoğu eğimin olmadığı uzak bölgede (RT-3). Kaynağa 20 hücre içinde ΔI 0,26–0,34 bit: geçmiş, yön sorusunun belirsizliğinin (1 bit) yaklaşık üçte birini gideriyor.
- **RT-1 kaygısı yersiz çıktı:** ΔI(T = 1), yani yalnızca enerji değişimi girdisi, ≈ 0,002 bit. Bilginin neredeyse tamamı birkaç adımlık geçmişte (T = 4: 0,053). Tek adımlık karşılaştırma zayıf; çok adımlı bütünleme gerekiyor (Berg ve Purcell ile uyumlu).
- Eşitlik oranı ~%50, duvara dönük örnek oranı ~%33; geçerli örnek oranı %44–60.

**Aşama B (c_decay 0,002, src_R 6):**

| Kaynak | ΔI (T=32) [%95 GA] |
|---|---|
| N (homojen; 2 tohum) | Tanımsız: eğim yok (eşitlik oranı 0,93, duvarlarla birlikte geçerli örnek kalmıyor) |
| E0 (durağan) | 0,056 [0,046; 0,067] |
| Hız 0,001 / 0,002 / 0,005 / 0,01 / 0,02 | 0,055 / 0,055 / 0,055 / 0,055 / 0,055 |
| Hız 0,05 / 0,1 / 0,2 | 0,048 / 0,054 / 0,055 |
| Hız 0,5 / 1,0 | 0,072 / 0,086 |
| Sıçrama 10⁻⁴ / 3·10⁻⁴ / 10⁻³ / 3·10⁻³ | 0,056 / 0,050 / 0,050 / 0,054 |
| Sıçrama 10⁻² / 3·10⁻² | 0,071 / 0,083 |

- **RT-8 doğrulandı.** Ne hız ne sıçrama ΔI'yi düşürüyor. 0–0,2 hücre/adım aralığında ΔI düz (~0,055); çok hızlı hareket ve sık sıçramada artıyor. E3 bu ortam ailesinde kurulamıyor. §24.7 kuralıyla E3 seçilemedi; E3'e bağlı olan E1/E2 kuralı da uygulanamadı.
- **Daha önemli sonuç: hız ekseni bilgi değerini değiştirmiyor.** E0, E1 ve E2'nin bilgi değerleri aynı olacak. Ö17 bir sıralama öngörüsü olduğu için, ΔF de hızla değişmezse koşullar arasında sıralanacak bir şey kalmaz; bu, yorum ağacındaki (c) durumuna (Ö17 sınanamadı) yaklaşmak demektir. ΔI belleğin uyum değerinin yalnızca üst sınırı olduğu için ΔF'nin hızla değişip değişmeyeceğini bu ölçüm kesin söylemiyor. Ama tasarımın dayandığı varsayım ("kaynak hızı geçmişin değerini düşürür") ortamın fiziğinde tutmuyor.
- **Bilgi değerini gerçekten değiştiren eksenler (A'dan):** kimyasal menzili (c_decay; 0,056 → 0,147) ve kaynak yarıçapı. Bunlar besin stokunu da değiştiriyor (karıştırıcı).

**Karar gerekiyor (ön kayıttan önce, aşama C'den önce):** 1b'nin bağımsız değişkeni yeniden tanımlanmalı. Adaylar red team'den geçirilecek:
1. **İki koşullu sadeleştirme:** N (eğim yok) ve E0 (eğim var). Ö17 sıralama yerine iki koşullu karşılaştırmaya iner (M_zaman(E0) > M_zaman(N)). Basit ama zayıf; "eğim varsa bellek evrimleşir" sorusunu yanıtlar.
2. **Kimyasal menzili ekseni:** c_decay ile derecelendirilmiş ΔI (A'da tekdüze artış). Karıştırıcı: menzil arttıkça besin stoku ve kaynağın gerçek girişi değişiyor; N'deki gibi nüfus eşlemesiyle ya da toplam girişi sabitleyerek denetlenebilir.
3. **Duyu gürültüsü ekseni:** sensor_sd ile geçmişin şimdiki girdiye göre değeri değişir; besin ekolojisine dokunmaz. ΔI'nin gürültüyle nasıl değiştiği önce ölçülmeli (tekdüze olmayabilir).
4. **Zamanda titreşen alan (RT-8 iii):** yeni bir ortam yapısı; tutumluluk kuralı gereği gerekçe ve öngörüyle kayda geçmeden eklenmez.

---

### 24.21 Aday eksen ölçümü: duyu gürültüsü (28 Kasım 2026, 05:12; ızgara çalıştırmadan önce yazıldı)

Ayar: c_decay 0,002, src_R 6, E0, o6_bilgi.py §24.18 ayarlarıyla, 6 tohum. Izgara: sensor_sd ∈ {0,025; 0,05; 0,1 (şu anki); 0,2; 0,4} (sıcaklık gürültüsü her zaman 2 × sensor_sd). Betik: o6_bilgi_eksen.py (o6_bilgi.py'nin işlevlerini çağırır; ölçüm aynı). Kimyasal menzili ekseni aşama A'da ölçüldü (§24.20).

**Sonuç (05:20):**

| sensor_sd | 0,025 | 0,05 | 0,1 | 0,2 | 0,4 |
|---|---|---|---|---|---|
| ΔI (T=32) [%95 GA] | 0,057 [0,047; 0,066] | 0,056 [0,046; 0,066] | 0,056 [0,046; 0,067] | 0,057 [0,046; 0,067] | 0,057 [0,046; 0,067] |

ΔI duyu gürültüsünden bağımsız. **Tanı** (tani_dEin.py; 2 tohum, sd 0,1 ve 0,4): geçmiş özniteliklerinden enerji değişimi girdisi (dEin) çıkarılınca ΔI(T=32) 0,057'den 0,006–0,015'e, ΔI(T=4) 0,054'ten 0,001–0,004'e düşüyor.

**Düzeltme (§24.20'deki "RT-1 kaygısı yersiz çıktı" yargısı yanlıştı; eski metin korunuyor):** O yargı yalnızca ΔI(T = 1)'e, yani tek bir dEin değerine bakıyordu. Tek değer yön bilgisi taşımaz, ama dEin'in **geçmişi** taşır. dEin, gürültüsüz kimyasal derişimiyle orantılı kazançtan geliyor; ardışık iki değerinin farkı, yol boyunca gürültüsüz bir eğim ölçümüdür. Gözlenen bilginin neredeyse tamamı bu kanaldan geliyor. Gürültülü kimyasal duyusunun katkısı küçük (sd 0,1'de ~0,015 bit). RT-1 özünde doğruydu.

**Sonuçları:**
1. **Duyu gürültüsü ekseni bu hâliyle işe yaramaz:** gürültü, bilgiyi taşıyan kanala dokunmuyor.
2. **Gerçekçilik sorunu:** Canlının kendi enerji kazancını gürültüsüz algılaması biyolojik değil. Metabolik akışı duyu olarak kullanan "enerji taksisi" bakterilerde var (Taylor ve Zhulin; künye doğrulanacak), ama gürültüsüz olamaz. Aynı kanal Kademe 1'de de gürültüsüzdü (sınırlılık olarak yazılacak).
3. **Bellek ölçüsüne etkisi:** M_zaman zaten dEin'i de sıfırladığı için ölçü tutarlı. Ancak 1b'de belleğin değeri büyük ölçüde "gürültüsüz bir iç sensörün geçmişini tutmak" olacak; bu, Berg–Purcell türü gürültü ortalamasından farklı bir bellek işlevi.

**Karar seçenekleri (kullanıcıyla; veriden önce, red team'den geçirilerek):**
- (a) dEin girdisine gürültü eklemek (yeni parametre, ör. dE_noise_sd) ve gürültü eksenini her iki kanala birlikte uygulamak. Bilgi değerini Berg–Purcell mantığıyla derecelendirebilecek tek ekolojik olmayan eksen. Motoru değiştirir (o6_jax_e.py henüz kilitli değil); K1-R'yi de etkiler.
- (b) dEin'i olduğu gibi bırakıp kimyasal menzili eksenini kullanmak (ΔI 0,056 → 0,147; artış büyük ölçüde uzak bölgeden, kaynağa yakın bölgede değişmiyor; besin stoku karıştırıcı).
- (c) İki koşullu sadeleştirme (N ve E0).

---

### 24.22 Temellere dönüş: kısa süreli belleğin değeri neye bağlı, enerji kanalının gerçekçiliği ve düzeltme tasarımı (28 Kasım 2026, 05:30; veriden önce)

**Durum tespiti:** Ö17 çürümedi; sınanmadı. Yanlış çıkan, tasarımın bir varsayımıydı: "kaynak hızlandıkça geçmişin değeri düşer" (§24.20). Ö17'nin mantığı (bellek kullanımı belleğin değeriyle artar) korunuyor; değişmesi gereken, belleğin değerini değiştiren etkenin seçimi.

**Canlılıktaki karşılığı:** Uzamsal yön algısı olmayan küçük bir canlı eğimi yalnızca zamanda karşılaştırarak izleyebilir. Eğim olduğu sürece kısa süreli bellek değerlidir ve kaynağın hareketi bunu değiştirmez; yayılma her zaman eğim üretir. Kemotaksisin hareketli bakterilerde yaygın olması bununla uyumlu (Wadhams ve Armitage 2004; doğrulanacak). Hata iki belleği tek eksene bağlamaktı:
- Stephens'ın öngörülebilirlik çerçevesi (Stephens 1991; Dunlap ve Stephens 2009) yaşam boyu öğrenmeye (plastisite) aittir (§20.1).
- Kemotaksisteki kısa süreli bellek bir duyu işlemidir. Değerini (1) sinyal–gürültü oranı (Berg ve Purcell 1977), (2) eğimin varlığı, (3) hareketin kazancı ile bedeli, (4) işaretin besini haber verme güvenilirliği belirler.

**Enerji kanalının gerçekçiliği:** Kendi enerji durumunu algılayarak yön bulma ("enerji taksisi") gerçektir (E. coli'de Aer reseptörü; Azospirillum'da başlıca yol; Taylor, Zhulin ve Johnson 1999; Alexandre ve ark.; künyeler doğrulanacak). Modeldeki hâli üç açıdan idealleştirilmiş: gürültüsüz, gecikmesiz, doğrusal (doyma yok). Gürültüsüzlük §24.21'deki bulgunun nedeni. Gecikme ve doyma tutumluluk gereği şimdilik eklenmez.

**Düzeltme tasarımı (öneri; red team aşağıda):**
- *İlke:* Gürültü bir algı düğmesi olarak değil, alımın kendisinde, fiziksel kaynağından eklenir. Hücre molekülleri tek tek yakalar; yakalanan sayı Poisson dağılımlıdır. Hücre başına alım: n ~ Poisson(κ · take), gerçek alım = n / κ. Ortamdan aynı miktar düşülür (korunum). Canlının enerjisi bu gerçek, gürültülü alımı yansıtır; dEin onu olduğu gibi okur. Gürültü dünyada; canlının iç sensörü dürüst.
- *κ (sayım ölçeği) için kalibrasyon kuralı (sonuca bakılmadan sabitlenir):* Kaynakta (C = 1) tek başına bir kimyasal üreticinin alımının göreli gürültüsü, dış kimyasal duyusunun göreli gürültüsüne eşit olsun: √(κ · take_ref) = 1 / sensor_sd → κ = 1 / (sensor_sd² · take_ref), take_ref = chem_rate · 1 · ch_c ≈ 0,386 → κ ≈ 259. Seyreltik bölgede alım gürültüsü göreli olarak büyür (Poisson). Duyarlılık: κ / 4 ve 4κ.
- *Dış kimyasal duyusu:* Şimdilik değişmez (sabit sensor_sd = 0,1; reseptör gürültüsü). Tutarlılık için onun da sayım gürültüsüne bağlanması red team'de tartışılıyor.
- *Kapsam:* o6_jax_e.py'ye isteğe bağlı parametre (uptake_kappa; None = kapalı, eski davranış ve eski sınamalar aynen). 1b ve K1-R'de açık. Kademe 1 raporuna "enerji kanalı gürültüsüz" sınırlılığı eklenir.

**Red team 6 (düzeltme tasarımı):**

| No | Bulgu | Önem | Öneri |
|---|---|---|---|
| R6-1 | **Sıcaklık bedeli üzerinden ikinci bir gürültüsüz kanal.** dE = kazanç − bedel; bedel temp_cost · sıcaklık² içeriyor ve sıcaklık kaynak sıvısından gürültüsüz geliyor (V, kimyasalla r = 0,99 ilişkili). Alım gürültülü olsa bile dEin'in geçmişi gürültüsüz bir eğim işareti taşıyabilir. | Kritik | Tanı ölçümüyle büyüklüğü ölçülsün (aşağıda). Büyükse: ısıl stres de algıdan geçmeli ya da sıcaklık bedeli kaynakta düzgün olmalı; karar ölçümden sonra. |
| R6-2 | Gürültü gerçek enerjiyi değiştiriyor; ortalama korunur ama varyans hayatta kalmayı etkileyebilir. | Önemli | Yaşanabilirlik pilotu (aşama D) zaten nüfusu denetliyor. |
| R6-3 | Az sayımda Gauss yaklaşımı bozulur. | Önemli | Gerçek Poisson örneklemesi (jax.random.poisson); alım hücredeki kimyasalla sınırlandırılır. |
| R6-4 | Rastgele sayı akışı: yeni bir anahtar bölmek bütün akışları kaydırır. | Küçük | Ek anahtar fold_in ile türetilir; uptake_kappa = None iken akışlar birebir aynı kalır (sınanacak). |
| R6-5 | κ yeni bir parametre. | Önemli | Kalibrasyon kuralı veriden önce sabit; değeri sonuca göre ayarlanmaz; κ/4 ve 4κ duyarlılığı raporlanır. |
| R6-6 | Dış duyu sabit gürültülü, alım Poisson gürültülü: iki kanal farklı fizikle. | Küçük | Tutumluluk: dış duyu zaten gürültülü; değişiklik yalnızca gürültüsüz olan kanala. Raporda yazılır. |
| R6-7 | Aynı hücredeki canlılar ortak gürültülü alımı paylaşır (ilişkili gürültü). | Bilgi | Fiziksel olarak doğru (aynı molekül havuzu). |
| R6-8 | o6_bilgi.py izleyicileri aynı alım gürültüsünü taşımalı. | Önemli | İzleyicinin kazancı aynı Poisson kuralıyla; alanı tüketmez. |
| R6-9 | Tutumluluk kuralı. | Bilgi | Bu, modele (zeka_modeli.md) yeni bir yapı değil; simülasyondaki var olan bir kanalın idealleştirmesinin düzeltilmesi. Yine de gerekçesiyle veriden önce kayda geçti. |

**Tanı ölçümü (red team testi; motora dokunmadan, izleyici simülasyonunda):** E0, c_decay 0,002, src_R 6, 3 tohum, §24.18 ayarları. Yapılandırmalar: (A) şimdiki (gürültüsüz alım); (B) Poisson alım, κ = 259; (C) B + sıcaklık bedeli dE'den çıkarılmış (R6-1 sızıntısının büyüklüğü); (D) κ/4; (E) 4κ. Her biri dEin'li ve dEin'siz geçmişle. Betik: tani_alim.py.

**Tanı sonucu (05:40; 3 tohum, ΔI(T=32) bit):**

| Yapılandırma | dEin'li geçmiş | dEin'siz geçmiş |
|---|---|---|
| A şimdiki (gürültüsüz alım) | 0,060 (0,057–0,063) | 0,016 |
| B Poisson alım, κ = 259 | 0,037 (0,036–0,039) | 0,016 |
| C B + sıcaklık bedeli dE'den çıkarılmış | 0,037 (0,036–0,039) | 0,016 |
| D κ/4 = 65 | 0,029 (0,027–0,031) | 0,016 |
| E 4κ = 1037 | 0,048 (0,046–0,050) | 0,016 |

- **Düzeltme işe yarıyor ama kanalı kapatmıyor:** Poisson alım gürültüsüyle dEin'in geçmişi hâlâ dış duyunun ötesinde bilgi taşıyor (0,037 − 0,016 ≈ 0,021 bit), ama artık gürültülü. Bu gerçekçi: enerji taksisi gerçek bir kanal.
- **R6-1 (sıcaklık bedeli sızıntısı) önemsiz:** B ile C arasındaki fark 4·10⁻⁵ bit (tek tohumda dEin farkı en çok 0,011, ortalama 9·10⁻⁵). Isıl stres bedeli için ek önlem gerekmiyor.
- **Yeni ve önemli: κ bilgi değerini derecelendiriyor** (κ/4: 0,029 → κ: 0,037 → 4κ: 0,048 → ∞: 0,060). κ yalnızca gürültüyü değiştirir, ortalama alımı değiştirmez; yani besin karıştırıcısı yoktur. Biyolojik karşılığı molekül sayım ölçeği (Berg–Purcell: hücre boyutu, taşıyıcı sayısı, mutlak derişim). Bu, 1b için aday bir eksen: **"sayım ölçeği" ekseni.** İki kanalın birlikte ölçeklenmesi tutarlılık için gerekir (dış duyunun gürültüsü de sensor_sd · √(κ_ref/κ)); dEin'siz geçmişin bugün sabit 0,016'da kalması, dış duyunun gürültüsünün şimdi κ'dan bağımsız olmasından.
- **Sıradaki:** (1) Kullanıcı onayıyla o6_jax_e.py'ye uptake_kappa (sürüm 6; None = eski davranış) ve sınamalar; o6_bilgi.py izleyicilerine aynı kural. (2) Sayım ölçeği ekseni için ızgara (ör. κ_ref × {1/16, 1/4, 1, 4, 16}, iki kanal birlikte) veriden önce sabitlenir; ΔI ölçülür. (3) Ö17'nin bu eksenle yeniden yazımı; red team 7.

---

### 24.23 Red team 7: Gemini'nin bağımsız incelemesi ve değerlendirmesi (28 Kasım 2026, 06:00; veriden önce)

**Kapsam:** Gemini'ye GEMINI_INCELEME.md ile dört metin belgesi verildi (02_GUNCEL_DURUM.md, zeka_modeli_deney_ozeti.md, o6_deney_tasarimi.md, istem). Kod dosyaları pakete eklenmediği için kod–belge tutarlılığı incelenmedi; bu eksik ayrıca giderilecek. Yanıt 15 sorunun hepsini kapsıyor. Aşağıda her bulgu, Claude'un değerlendirmesi ve önerilen karar. Kararlar kullanıcı onayı bekliyor.

| No | Gemini'nin bulgusu | Değerlendirme | Önerilen karar |
|---|---|---|---|
| G-1 | **Yorum ağacı yanlışlanabilirliği aşındırıyor** (§24.16 F-2): ΔF > 0 iken M_zaman ≈ 0 sonucunu "erişilebilirlik sınırı" saymak Ö17'nin çürütülmesini neredeyse imkânsız kılıyor. Ayrıca tek başına (üremesiz) ölçülen ΔF, Kademe 1 rekabet testinin kendi bulgusuna göre (§13.3) rekabetçi uyumu yansıtmayabilir. | **Katılıyorum.** Bir düzeltme: (c) dalı (her yerde ΔF ≈ 0) bir kaçış yolu değil; ΔF evrimden önce ölçüldüğü için bu durumda evrim hiç çalıştırılmaz (manipülasyon denetimi). Asıl sorun (b) dalı. | (b) dalı **"Ö17 bu düzenekte desteklenmedi"** olarak raporlanır. ES genomlarıyla kararlılık testi, ayrı ve sonradan gelen bir mekanizma testi olarak kalır. Aşama C'ye ek: en az bir koşulda bellekli ve belleksiz ES genomları §13.3 düzeninde **rekabet testine** girer; ΔF'nin rekabetçi uyumla aynı yönde olduğu doğrulanır. |
| G-2 | §24.22'deki "öngörülebilirlik yalnızca öğrenmeye aittir" ifadesi fazla keskin. Kısa süreli belleğin değeri de alanın zamansal–uzamsal özilinti süresine bağlı (Celani ve Vergassola 2010; Becker ve ark. 2015). Hız ekseninin çökmesinin nedeni, yayılmanın her zaman yüksek özilintili bir alan üretmesi. | **Katılıyorum.** | İfade daraltılır: "Yayılmanın baskın olduğu bu mağara fiziğinde yerel eğimin zamansal sürekliliği kaynak hızıyla bozulmadığı için, kısa süreli belleğin değerini sinyal–gürültü oranı belirler." |
| G-3 | **Enerji düzeyi girdisi (E/e_rep) gizli bir yavaş bellek kanalı.** M_zaman bunu kapatmıyor. | **Katılıyorum.** Kanal biliniyordu (§24.2 Ö-5; §24.9 tablosu) ama ölçülmüyordu. Yalnızca h sıfırken bu girdi bir zaman farkı hesaplayamaz; ama "son zamanlarda iyi beslendim, burada kal" türü bedensel bir bellek stratejisi taşıyabilir. | Standart teste ikincil tanı kipi: **M_zaman+E** (h, dEin ve enerji düzeyi girdisi birlikte sıfır; gerçek enerji dinamiği değişmez). Birincil ölçü M_zaman olarak kalır. |
| G-4 | **κ ekseninde enerji varyansı karıştırıcısı:** Gerçek alımın Poisson gürültüsü düşük κ'da enerji varyansını artırır; ölüm soğurucu sınır olduğu için açlık ölümleri artar, ömür kısalır, etkin nüfus küçülür (L-3, Ö-4). Düşük κ'da M_zaman'daki düşüş bellekten değil ömür ve sürüklenmeden gelebilir. Öneri: alım gürültüsünü κ_ref'te sabit tutmak, ekseni yalnızca algısal sayım gürültüsüne (iki kanalın ölçüm gürültüsü) bağlamak. | **Katılıyorum; en önemli bulgu.** Öneri, G-7 ile birlikte tutarlı bir tasarım veriyor. Gerçek alımın sayım gürültüsü bir gerçekçilik düzeltmesi olarak sabit kalır; değişen yalnızca canlının ölçüm aygıtının hassasiyeti olur (Berg–Purcell'deki reseptör sayısı ve hücre boyutu; Mattingly ve ark.'ın gösterdiği hücre içi sinyal işleme gürültüsü). Böylece besin, enerji varyansı, ömür ve nüfus koşullar arasında aynı kalır. | **Eksen yeniden tanımlanır (öneri): "algısal sayım ölçeği" κ_alg.** Gerçek alım: Poisson, κ_ref'te sabit (bütün koşullarda). Değişen: dış kimyasal duyusunun ve enerji değişimi algısının ölçüm gürültüsü, ikisi aynı ölçekte. Ayrıntılı biçim ve kalibrasyon kuralı kod aşamasından önce, veriden önce yazılır. Yaşanabilirlik pilotunda (aşama D) ömür ve açlık ölümleri de raporlanır (pilot_summary bunları zaten içeriyor). |
| G-5 | Aday eksenlerin karşılaştırması: c_decay'in ekolojik karıştırıcısı ağır; iki koşul sıralı artışı sınayamaz; işaret güvenilirliği yeni bir işaret alanı gerektirir (tutumluluk). Sayım ölçeği en güçlü aday. | **Katılıyorum.** | G-4'teki biçimiyle algısal sayım ölçeği. |
| G-6 | N tek başına yeterli değil (ekolojisi farklı, §24.13). Algısal eksende yüksek gürültü ucu aynı ekolojiyle ΔF ≈ 0 olan gerçek bir E3 verebilir. | **Katılıyorum.** Bu, RT-8'in açık bıraktığı E3 sorununu da çözüyor. | N (teorik sıfır, farklı ekoloji) ve algısal eksenin yüksek gürültü ucu (E3, aynı ekoloji) birlikte tutulur. E3'ün düzeyi aşama C'de ΔF ile seçilir (ΔF eşdeğerlik sınırı içinde). |
| G-7 | Poisson alımı Aer'in birebir modeli değil. Aer, tek tek molekülleri değil redoks durumunu ya da proton itici kuvvetini algılar; metabolik havuz varış gürültüsünü tamponlar, asıl gürültü hücre içi sinyal işlemeden gelir. | **Katılıyorum.** G-4'teki tasarımı da destekliyor: algı gürültüsü, sinyal işleme gürültüsü olarak gerekçelenir. | Raporda gerekçe: Poisson alımı, alımın stokastik doğasını temsil eden bir yaklaşıklamadır; algısal gürültü sinyal işleme gürültüsünü temsil eder. |
| G-8 | κ kalibrasyonunda ölçek asimetrisi: dış duyu sabit gürültülü, alım Poisson; seyreltik bölgede dış duyunun göreli gürültüsü çok daha hızlı büyüyor. Enerji kanalının baskın kalmasının nedeni kısmen bu. | **Katılıyorum.** | Raporda yazılır; G-9 ile giderilir. |
| G-9 | Dış kimyasal duyusu da aynı ölçekte sayım gürültüsüne (∝ √(C/κ)) bağlanmalı; gecikme ve doyma dışarıda kalabilir. | **Katılıyorum.** Ayrıntı: C → 0'da gürültü sıfıra iner; küçük bir taban gürültüsü gerekip gerekmediği kod aşamasında, veriden önce kararlaştırılır. | G-4'teki eksen tanımına dahil. |
| G-10 | Bilgi ölçümünün kör noktaları: (1) düzgün dağılım ortalamayı seyreltiyor; (2) sınıflandırıcı yuvarlanmaları bilmiyor; (3) p = 0,1 ile T = 32 uyumsuz, bilginin neredeyse tamamı T = 4'te. | (1) ve (3) **katılıyorum**. (2) **kısmen:** modelde ağ kendi yuvarlanmasını gözlemlemez (yuvarlanma rastgele örneklenir), ama dEin hareket bedeli üzerinden bunu dolaylı taşıyor (RT-2). Açık yuvarlanma bilgisi eklemek bilgiyi abartır; ancak üst sınır olarak raporlanabilir. Birincil T'yi veriyi gördükten sonra değiştirmek çatallanma olur; T = 32 birincil kalır. | Kaynağa 0–30 hücredeki ΔI ana betimsel ölçü olarak raporlanır; T = 4 ve 8 paralel raporlanır; yuvarlanma bilgili kestirim ayrıca üst sınır olarak verilir. |
| G-11 | Gürültülü koşullarda ES doğru zaman sabitini bulamayabilir. Elle yazılmış bellekli strateji tek adımlık karşılaştırma olarak tanımlı; zayıf bir alt sınır. | **Katılıyorum.** | Elle yazılmış bellekli strateji: **iki zaman sabitli üstel ortalama filtresi** (E. coli uyarlaması gibi hızlı ve yavaş ortalamanın farkı), zaman sabitleri taranır. ES'in bu alt sınıra ulaşamadığı koşul raporlanır (§24.16 F-1). |
| G-12 | Güç hesabı iyimser: SD belleğin evrimleşmediği Kademe 1'den; 1b'de iki tepeli dağılım (bazı tohumlar bellekli, bazıları kinezisli) SD'yi 0,15–0,25'e çıkarabilir. Bütçe darboğaz değil; doğrudan koşul başına 20 tohum. | **Katılıyorum.** | Koşul başına **en az 20 tohum** (L4'te 100 koşu ≈ 4,2 saat, ~10 birim). Güç, iki tepeli bir karışım varsayımıyla yeniden hesaplanır; 20 yetmiyorsa artırılır. |
| G-13 | Çatallanan yollar: değişiklikler evrim verisinden önce, manipülasyon denetimi sonucunda yapıldı; ön kaydın değerini zedelemez, yeter ki şeffaf yazılsın. | **Katılıyorum.** | Raporda "Ön kayıt öncesi manipülasyon doğrulaması" alt başlığıyla kronolojik anlatım; OSF ön kaydı bu adımlardan sonra, evrimden önce. |
| G-14 | 1b, Ö17'yi ve Ö6'nın 2. aşama önkoşulunu sınıyor, ama B'yi (Ö6'nın çekirdeği) değil. | **Katılıyorum.** Tasarım değişmez (İ koşulu zaman bilgisi sızdırıyor, §24.11). | Makalede çerçeve: B'nin asıl sınaması 1b-öğrenme ve Kademe 2. |
| G-15 | Eklenecek literatür: Beer (2003) minimal biliş; Izquierdo ve Bührmann (2008) yürüme ve kemotaksis için evrimleşmiş CTRNN; Strong ve ark. (1998) E. coli'de uyarlama ve en iyi kemotaksi stratejisi. | **Katılıyorum.** Künyeler doğrulanacak. | §24.14 tablosuna eklenecek; Strong ve ark. (1998), G-11'deki elle yazılmış filtrenin kuramsal dayanağı. |

**Gemini'nin göremediği ve açık kalan:**
- Kod incelenmedi. Kodla ilgili iddialar ("dEin gürültüsüz", enerji düzeyi girdisi) belgelerden çıkarıldı; doğruydular, ama yeni eksenin kodu yazıldıktan sonra kodu da içeren ikinci bir inceleme yararlı olur.
- G-4'ün çözümü algıya gürültü eklemeyi yeniden getiriyor. Daha önce (§24.22) "algıda keyfî bir düğme" diye bundan kaçınmıştık. Fark gerekçede: artık algı gürültüsü, ölçüm aygıtının fiziksel hassasiyeti olarak tanımlanıyor (Berg–Purcell; Mattingly ve ark.) ve iki kanala aynı ölçekte uygulanıyor; gerçek alımın gürültüsü ise ayrı ve sabit. Kalibrasyon kuralı yine veriden önce yazılacak.

**Sıra (onaydan sonra):** (1) Algısal sayım ölçeği ekseninin ayrıntılı tanımı ve kalibrasyon kuralı (kayda). (2) o6_jax_e.py sürüm 6: Poisson alım (uptake_kappa) ve algısal sayım gürültüsü (perc_kappa); ikisi de None iken eski davranış birebir; sınamalar. (3) o6_bilgi.py: aynı kurallar; ΔI ızgarası. (4) Ö17'nin yeniden yazımı ve yorum ağacının G-1'e göre düzeltilmesi. (5) Aşama C (EMA filtresi, ES, rekabet doğrulaması).

---

### 24.24 Algısal sayım ölçeği ekseninin tanımı ve kalibrasyon kuralları (28 Kasım 2026, 06:05; kod ve veriden önce; kullanıcı §24.23 kararlarını 05:53'te onayladı)

**Onaylanan kararlar (§24.23):** eksen G-4'teki biçimiyle; yorum ağacı G-1'e göre; aşama C'ye rekabet doğrulaması ve EMA filtresi (G-1, G-11); ikincil tanı kipi M_zaman+E (G-3); koşul başına en az 20 tohum (G-12); raporlama ve literatür ekleri (G-10, G-13–G-15).

**1. Gerçek alım (bütün koşullarda aynı; gerçekçilik düzeltmesi):** Hücre başına kimyasal alımı take_ch, Poisson sayımıyla gerçekleşir: n ~ Poisson(κ_u · take_ch), gerçek alım = min(n / κ_u, C_hücre). Ortamdan bu miktar düşülür; kazanç paylaşımı ve tuz sınırı eskisi gibi bu gerçek alım üzerinden işler. **κ_u = 1 / (sensor_sd² · take_ref) ≈ 259** (§24.22 kuralı; take_ref = chem_rate · 1 · ch_c ≈ 0,386). Parametre: uptake_kappa.

**2. Algı (eksen):** Tek bir boyutsuz parametre λ (perc_scale), canlının ölçüm aygıtının hassasiyetini belirler. λ büyüdükçe algı gürültüsü azalır; λ = 1 başvuru düzeyidir. Üç kanal aynı ölçekte:
- *Dış kimyasal duyusu (sayım gürültüsü):* algılanan = C + z · √(C / κ_c), κ_c = λ / sensor_sd². λ = 1'de kaynakta (C = 1) gürültü sensor_sd = 0,1'e eşittir; seyreltik bölgede göreli gürültü Poisson gibi büyür. Taban gürültüsü yok (C = 0'da sayım sıfırdır; fiziksel olarak tutarlı).
- *Enerji değişimi algısı (hücre içi sinyal işleme; G-7):* algılanan dE = dE + z · √(kazanç_önceki / κ_E), κ_E = λ / (sensor_sd² · take_ref). λ = 1'de kaynakta göreli gürültü dış duyununkine eşittir. Bedel kısmı (hareket, sıcaklık stresi) gürültüsüz kalır; tanı ölçümünde sıcaklık bedelinin sızıntısı önemsizdi (§24.22, R6-1).
- *Sıcaklık duyusu:* gürültü 2 · sensor_sd / √λ. **Gerekçe (yeni, veriden önce):** Sıcaklık kimyasalla aynı karışım doğrusunu izliyor (r = 0,99, §24.9); eksen yalnızca kimyasal ve enerji kanalına uygulanırsa sıcaklık, yüksek gürültü ucunda bile sabit bir bilgi tabanı bırakır ve E3 sıfıra inemez. Isıl algının fiziği sayım değil, ama "ölçüm aygıtının hassasiyeti" bütün çevre duyularına aynı çarpanla uygulanır. Bu bir tasarım seçimidir; raporda yazılır.
- Uyurken bütün algı gürültüleri sleep_noise_mult ile çarpılır (eski kural).
- Ölçek dönüşümü: λ'yı değiştirmek dış duyu ve sıcaklık gürültüsünün standart sapmasını 1/√λ, enerji algısınınkini de 1/√λ ile çarpar; üç kanal birlikte ölçeklenir.

**3. Değişmeyenler:** Besin, alımın ortalaması ve varyansı (κ_u sabit), enerji dinamiği, ekoloji. Koşullar yalnızca algı hassasiyetinde ayrışır. Bu, G-4'teki ömür ve nüfus karıştırıcısını tasarımla dışlar; yine de yaşanabilirlik pilotu ömür ve açlık ölümlerini her koşulda raporlar (davranış farkı nüfusu dolaylı etkileyebilir; bu etki ortamdan değil algıdan gelir ve Ö17'nin bir parçasıdır).

**4. Bellek ölçüleri:** Birincil M_zaman (h ve algılanan dE sıfır; eski tanım). İkincil tanı: **M_zamanE** (ek olarak enerji düzeyi girdisi E/e_rep sıfır; gerçek enerji dinamiği değişmez; G-3).

**5. Rastgele sayılar:** Yeni gürültüler mevcut anahtarlardan fold_in ile türetilir; uptake_kappa ve perc_scale None iken bütün akışlar ve sonuçlar sürüm 5 ile birebir aynıdır (sınanacak).

**6. ΔI ızgarası (veriden önce sabit):** λ ∈ {1/256, 1/64, 1/16, 1/4, 1, 4}; κ_u = 259 her noktada; E0 (c_decay 0,002, src_R 6); §24.18 ayarları; 6 tohum. Ayrıca λ = None ve uptake_kappa = None (sürüm 5 davranışı) başvuru olarak. Raporlanan: birincil ΔI(T=32), T = 4 ve 8, 0–30 hücre bandı (G-10). Bu ızgara yalnızca eksenin bilgi değerini derecelendirip derecelendirmediğini gösterir; koşul düzeyleri ve E3 aşama C'de ΔF ile seçilir (§24.15, G-6).

**7. Kademe 1-R:** Aynı iki düzeltme (Poisson alım, κ_u) K1-R'ye de girer; λ = 1. K1-R'nin ön kaydında yazılır.

---

### 24.25 Sürüm 6 kodu ve algısal sayım ölçeği ekseninde bilgi değeri (28 Kasım 2026, 06:45)

**Kod:** o6_jax_e.py sürüm 6 (§24.24'ün uygulaması: uptake_kappa, perc_scale, ablate='zamanE', yeni durum 'gp'; take_ref ve kappa_ref yardımcıları). Sürüm 5, o6_jax_e_v5.py olarak saklandı. Sınamalar: test_o6_e.py 62/62 (sürüm 6 üzerinde), yeni test_o6_e6.py 22/22. Bunların arasında: iki parametre kapalıyken bütün durum alanlarında sürüm 5 ile birebir aynı sonuç (fark 0); standart test kipleri aynı; Poisson alımda ortalama oranı 1,001, varyans oranı 1,011 (2000 örnek); tuz kayması 3,8·10⁻⁷; algı gürültüleri tanımlarına uygun (oranlar 1,00–1,14); 'zamanE' doğru girdileri kapatıyor; Poisson alım kaynağın yolunu değiştirmiyor. o6_bilgi.py sürüm 2 (izleyiciler aynı kuralları taşır; parametreler kapalıyken sürüm 1 ile birebir); test_o6_bilgi.py 16/16. İlk denemede 300 örnekli varyans sınaması 1,27 oranla kaldı; 2000 örnekte 1,009 çıktı (rastlantı), sınama 2000 örnekle yeniden yazıldı.

**ΔI ızgarası (§24.24 madde 6; E0, c_decay 0,002, src_R 6, κ_u = 259, 6 tohum; o6_bilgi_lambda.py):**

| Yapılandırma | ΔI (T=32) [%95 GA] | T=4 | T=8 | Kaynağa 0–20 hücre (T=32) |
|---|---|---|---|---|
| Başvuru (sürüm 5: gürültüsüz alım ve enerji algısı) | 0,056 [0,046; 0,067] | 0,053 | 0,056 | 0,309 |
| λ = 1/256 | 0,017 [0,014; 0,020] | 0,003 | 0,006 | 0,038 |
| λ = 1/64 | 0,019 [0,016; 0,022] | 0,004 | 0,009 | 0,060 |
| λ = 1/16 | 0,023 [0,020; 0,026] | 0,006 | 0,016 | 0,094 |
| λ = 1/4 | 0,031 [0,027; 0,034] | 0,013 | 0,027 | 0,147 |
| λ = 1 | 0,040 [0,036; 0,045] | 0,025 | 0,039 | 0,205 |
| λ = 4 | 0,052 [0,045; 0,059] | 0,043 | 0,051 | 0,261 |

(0–20 hücre bandı, betiğin sabit uzaklık katmanlarından 0–10 ve 10–20'nin birleşimi; G-10'daki 0–30 önerisine en yakın sabit bant.)

**Okuma:**
1. **Eksen işliyor.** ΔI λ ile tekdüze artıyor; kaynağa yakın bantta 0,04'ten 0,26'ya (yaklaşık 7 kat). Hız ekseninin (§24.20) ve duyu gürültüsünün (§24.21) yapamadığını, besine dokunmadan yapıyor.
2. **Berg–Purcell imzası:** Gürültü arttıkça bilgi kısa geçmişten uzun geçmişe kayıyor. λ = 4'te bilginin %83'ü T = 4'te; λ = 1/256'da %17'si. Gürültülü ortamda daha uzun bütünleme gerekiyor; bu, belleğin zaman ölçeğinin de ortama göre değişmesi gerektiği anlamına geliyor (Becker ve ark. 2015 ile uyumlu).
3. **E3 henüz sıfır değil:** En gürültülü uçta ΔI(T=32) 0,017; en yüksek değerin (0,052) üçte biri. Bilgi uzun geçmişte saklı kalıyor. 4 gizli birimli bir ağın bu kadar uzun bütünleme yapıp yapamayacağı ΔF ile görülecek. E3'ün düzeyi §24.24'te kararlaştırıldığı gibi aşama C'de ΔF ile seçilir; gerekirse ızgara daha düşük λ'ya uzatılır (önceden yazılan kural: ΔF eşdeğerlik sınırının içine giren en yüksek λ).
4. **Uyarı:** ΔI, doğrusal bir sınıflandırıcıyla ölçülen bir alt sınır ve belleğin uyum değerinin yalnızca üst sınırı. Koşulların sıralaması ΔF'ye dayanacak.

**Sıradaki:** Ö17'nin bu eksenle yeniden yazımı (veriden önce, eski hâli korunarak) ve yorum ağacının G-1'e göre düzeltilmesi; ardından aşama C betiği (EMA filtresi, ES, rekabet doğrulaması) ve kayıt noktalı Colab defteri. Kod yazıldıktan sonra kodu da içeren ikinci Gemini incelemesi.

---

### 24.26 Ö17'nin üçüncü yazımı, koşul seçim kuralı ve düzeltilmiş yorum ağacı (28 Kasım 2026, 10:50; veriden önce)

**Ö17 (üçüncü yazım; önceki iki hâli §24.7 ve §24.15'te korunuyor):** *(Ölçü birimi notu, §24.31 R12-1: M_zaman ve ΔF'nin dayandığı standart test değeri G, brüt kazançtan net üretime çevrildi; öngörünün metni değişmedi.)* *Algısal sayım ölçeği (λ) ekseninde, evrimleşen bellek kullanımı (M_zaman), evrimden önce aynı koşulda ölçülen belleğin uyum değeriyle (ΔF) sıralı olarak artar. Belleğin değeri olmayan koşullarda (N ve E3) M_zaman eşdeğerlik sınırı içinde sıfırdır.*
- *Gerekçe (değişiklik nedeni):* Kaynak hızı ekseni belleğin değerini değiştirmedi (§24.20); algısal sayım ölçeği değiştiriyor (§24.25). Öngörünün mantığı (bellek kullanımı belleğin değeriyle artar) aynı; değişen yalnızca koşulları ayıran etken.
- Bütün koşullarda ortam aynı: mağara, durağan nokta kaynak (E0), c_decay 0,002, src_R 6, Poisson alım κ_u ≈ 259. N'de kaynak homojen (nüfusu eşlenir; §24.13) ve λ = 1.

**Koşulların seçimi (aşama C'den sonra, ön kayıttan önce; kural şimdi sabit):**
1. Aşama C'de ΔF şu ızgarada ölçülür: λ ∈ {1/1024, 1/256, 1/64, 1/16, 1/4, 1, 4}.
2. **E3** = ızgarada ΔF'nin %90 güven aralığının üst sınırı, ölçülen en yüksek ΔF'nin %10'unun altında kalan **en yüksek** λ. *(Değişti, §24.29 R10-2: üst sınır ΔF_özgün'ün güven aralığından alınır.)* Hiçbir λ bu koşulu sağlamazsa E3 kurulamaz; düşük uç yalnızca N olur ve bu, ön kayıtta yazılır.
3. **L3** = λ = 4 (ΔF'nin en yüksek olması beklenen uç).
4. **L1, L2** = E3 ile L3 arasındaki ızgara noktalarından, ΔF'si sırasıyla en yüksek ΔF'nin 1/3'üne ve 2/3'üne en yakın olanlar. İkisi aynı noktaya düşerse L1 bir alttaki noktayı alır.
5. Koşullar: **N, E3, L1, L2, L3**; her biri en az **20 tohum** (§24.23 G-12; güç iki tepeli karışımla yeniden hesaplanır). Sıralama değişkeni ΔF'dir. N ve E3 bağlı (aynı sırada) sayılır; güven aralıkları çakışan L koşulları da bağlı sayılır.

**Yorum ağacı (düzeltilmiş; §24.16 F-2'nin yerini alır, G-1):**
- **(a)** ΔF koşullar arasında değişiyor ve M_zaman ΔF sırasıyla artıyor (Jonckheere–Terpstra, tek yönlü, α = 0,05) → **Ö17 tuttu.**
- **(b)** ΔF > 0 olan koşullar var, ama M_zaman ΔF ile artmıyor → **Ö17 bu düzenekte desteklenmedi.** Ardından, ayrı ve sonradan bir mekanizma testi: ES ile bulunmuş bellekli genomlarla başlatılan nüfuslarda bellek korunuyor mu (kararlılık mı, erişilebilirlik mi). Bu test Ö17'nin sonucunu değiştirmez.
- **(c)** ΔF koşullar arasında değişmiyor → manipülasyon başarısız; **evrim çalıştırılmaz**, Ö17 bu düzenekle sınanamaz. ΔF evrimden önce ölçüldüğü için bu dal sonradan bir kaçış yolu değildir.
- **(d)** N ya da E3'te M_zaman eşdeğerlik sınırını aşıyor (ΔF ≈ 0 iken bellek kullanımı var) → **çürütücü** (bellek yan ürün ya da sürüklenme).
- **Rekabet doğrulaması (G-1):** L3'te ES bellekli ve belleksiz genomları yarıştırılır (§24.27). Belleksiz genom kazanırsa, ΔF'nin rekabetçi uyumu yansıtmadığı raporlanır ve (a)/(b) yorumu bu sınırlılıkla birlikte verilir. Ana test ve karar kuralı değişmez.

**İkincil (önceden yazılı, düzeltmesiz ya da Holm):** M_zamanE, M_h, M_dış, M_plast için aynı eğilim testi (Holm); ömür ortak değişkenli model (L-3); 4 kontrol noktasında M_zaman (L-4); ΔI ile sıralamaya göre duyarlılık (F-7).

---

### 24.27 Aşama C tasarımı: belleğin uyum değeri ΔF(λ) (28 Kasım 2026, 10:55; kod ve veriden önce)

**Tanım:** ΔF(λ) = (G_bellekli − G_belleksiz) / G_bellekli (§24.16 F-6; goreli_kayip). G, standart testte (100 klon, üreme yok, 3000 adım, test tohumları 777–779) birey-adım başına ortalama kazanç. G_bellekli ve G_belleksiz, her ailenin bulunan en iyi genomununki.

**Belleksiz ailenin tanımı (yeni karar):** Belleksiz genom **yapısal** olarak belleksizdir: iç durumdan çıkışa giden ağırlıklar (W_out'un h sütunları), iç durumun kendine ve girdilere bağlantıları ve enerji değişimi girdisinin ağırlıkları maskeyle sıfırdır. Böylece belleksiz genom her motorda (ablasyonsuz) belleksiz davranır ve bellekli genomla aynı motorda yarıştırılabilir. Önceki tasarım (§24.15: 'zaman' sıfırlaması baştan açık) rekabet testinde uygulanamazdı. Belleksiz aile kinezisi bulabilir: yuvarlanma ve uyku çıkışları şu anki girdilere (kimyasal, sıcaklık, enerji düzeyi, atık) bağlanabilir.

**Elle yazılmış stratejiler (eniyileyiciden bağımsız alt sınırlar; genom olarak kurulur, aynı motorda çalışır):**
- *Belleksiz kinezis:* yuvarlanma çıkışı = b + w · (şu anki kimyasal girdisi); w ve b ızgarada taranır.
- *Bellekli EMA filtresi (G-11; Strong ve ark. 1998, doğrulanacak):* iki iç birim kimyasal girdisini farklı zaman sabitleriyle bütünler (τ_hızlı, τ_yavaş); yuvarlanma çıkışı = b − w · (h_hızlı − h_yavaş), yani derişim artıyorsa yuvarlanma azalır. τ_hızlı ∈ {0,5; 0,2}, τ_yavaş ∈ {0,05; 0,02; 0,01; 0,005}, w ve b ızgarada; girdi olarak kimyasal ve enerji değişimi ayrı ayrı denenir.
- İki stratejide de uyku isteği çok düşük (uyumaz), kaldırma kuvveti sıfır, plastisite sıfır, beslenme özellikleri başlangıç değerinde.

**Evrim stratejisi (ES):** Ters işaretli (antithetic) Gauss örneklemeli basit ES (OpenAI-ES türü): nüfus 64, σ = 0,1, öğrenme hızı 0,05, sıra dönüşümlü uygunluk, 100 kuşak. Uygunluk: kısa testte (1000 adım, tek test tohumu; F-3) kazanç; her 10 kuşakta en iyi aday tam testle (3000 adım × 3 tohum) yeniden değerlendirilir. Her aile ve her λ için **3 yeniden başlatma**: biri rastgele başlangıçtan, biri o λ'daki en iyi elle yazılmış stratejiden, biri Kademe 1 başlangıç dağılımından. Rapor: her ailenin en iyisi; ES'in elle yazılmış alt sınıra ulaşamadığı koşul ayrıca yazılır (F-1).

**Belirsizlik:** ΔF'nin güven aralığı 3 test tohumu üzerinden değil, her aday için 6 ek bağımsız test tohumuyla (780–785) yeniden ölçülerek bootstrap ile verilir (seçim tohumlarından bağımsız; seçim yanlılığını önler).

**Rekabet doğrulaması (G-1):** L3'te (λ = 4) en iyi bellekli ve belleksiz genomdan 100'er klon, §13.3 düzeninde: üreme açık, mutasyon kapalı, 20 000 adım, 3 test göleti; Lenski seçilim hızı r. Ön kayıtlı karar kuralı yok (doğrulama; §24.26).

**Ek ölçüler:** Bulunan en iyi bellekli genomun M_zaman ve M_zamanE değerleri (eşdeğerlik sınırı = en yüksek M_zaman'ın %10'u; beklenen etki δ_b = E koşullarındaki M_zaman'ın yarısı; §24.15).

**Hesap:** L4'te aday başına ~0,1 s (1000 adım); 64 × 100 × 3 yeniden başlatma × 2 aile × 7 λ ≈ 6–8 saat (~15–20 birim). Colab defteri kayıt noktalıdır (her λ–aile–başlatma bitince sonuç Drive'a yazılır; kopma sonrası kaldığı yerden).

**Red team 8 (aşama C tasarımı):**

| No | Bulgu | Önem | Karar |
|---|---|---|---|
| R8-1 | Kısa testle (1000 adım) seçim, uzun vadeli stratejileri (gürültülü uçta uzun bütünleme) cezalandırabilir. | Önemli | Her 10 kuşakta tam test; son seçim yalnızca tam teste ve bağımsız tohumlara göre. Gürültülü uçta kısa test yanlılığı raporlanır. |
| R8-2 | Seçimde kullanılan tohumlarla ΔF ölçmek iyimser yanlılık yaratır. | Önemli | ΔF bağımsız tohumlarla (780–785) ölçülür. |
| R8-3 | ES bellekli aileyi elle yazılmış filtreden başlatmak, bulunan çözümü filtreye bağlayabilir. | Küçük | Üç farklı başlangıç; en iyisi alınır, hangi başlangıçtan geldiği raporlanır. |
| R8-4 | Standart testte bütün canlılar aynı genomun klonu; kalabalık ve yerel tükenme evrimdeki koşullardan farklı (G-1). | Önemli | Rekabet doğrulaması; sınırlılık raporlanır. |
| R8-5 | Belleksiz maske enerji düzeyi girdisini serbest bırakıyor; bu yavaş bir bedensel kanal (G-3). | Bilgi | Bilinçli: belleksiz aile kinezisi ve bedensel durumu kullanabilir; ΔF "hızlı iç belleğin" katkısını ölçer, M_zaman ile aynı kapsam. |
| R8-6 | Uyku ve kaldırma kuvveti ES'te serbest; uyku kazancı bellekten bağımsız değiştirebilir. | Küçük | İki ailede de aynı serbestlik; fark yalnızca bellek kanalında. |


### 24.28 Aşama C kodu: o6_degerC.py sürüm 1 ve red team 9 (28 Kasım 2026; veriden önce)

**Kod:** o6_degerC.py (sürüm 1; özet KOD_LISTESI.md), sınamalar test_o6_degerC.py (18/18, işlemcide, küçük gölet), Colab defteri o6_colab_C.ipynb (L4; çıktılar YZDeney/sonuclar/es). §24.27'yi uygular. Motor: o6_jax_e.py sürüm 6; ayar params_1b('E0', c_decay 0,002, src_R 6), uptake_kappa = kappa_ref (≈ 259), perc_scale = λ. Değerlendirme ortak rastgele sayılarla (bütün adaylar aynı tohumlu gölette) ve toplu (vmap) yapılır; standart testle birebir aynı sonucu verdiği sınandı. Her iş (λ × aşama × aile × başlatma) bitince ayrı bir JSON'a yazılır; yeniden çalıştırmada biten işler atlanır (sınandı).

**Sınamalar:** maske (belleksiz ailede W_in, W_h, W_out'un h sütunları ve dEin ağırlığı yok; şu anki girdiler serbest; plastisite, nötr gen ve beslenme hiçbir ailede serbest değil); yapısal belleksizlik (rastgele belleksiz genomun kazancı 'zaman' ve 'h' sıfırlamasıyla birebir aynı); rastgele bellekli genomun kazancı sıfırlamayla değişiyor; toplu değerlendirme = standard_pond_test; dolgu ve toplu boyutu sonucu değiştirmiyor; tohum listesi; EMA genomunun yazımı (τ, W_in, çıkış ağırlıkları); EMA genomu λ = 4'te belleğe dayanıyor (sıfırlama kazancı düşürüyor); ES çalışıyor ve aynı tohumla belirlenimci; R9-1 seçim kuralı.

**Küçük gölette uçtan uca deneme** (32 × 32 × 8, 60/120 adımlık testler, nüfus 8, 4 kuşak; yalnızca akışın sınaması, sayıları veri değildir ve hiçbir karara girmez): bütün aşamalar çalıştı, kayıt noktaları işledi. Bu deneme R9-1 ve R9-2'yi ortaya çıkardı.

**Red team 9 (kod):**

| No | Bulgu | Önem | Karar |
|---|---|---|---|
| R9-1 | Bellekli aile belleksiz aileyi kapsar (maske kaldırılmış hâli). İki aile ayrı aranırsa ES'in bellekli uzayda daha kötü bir çözüm bulması ΔF'yi negatif yapar; bu belleğin değerini değil eniyileyicinin başarısızlığını ölçer (küçük denemede ΔF < 0 çıktı). | Önemli | Bellekli ailenin en iyisi seçilirken belleksiz adaylar da aday sayılır. Seçim tohumlarında ΔF ≥ 0 olur; bağımsız tohumlarda küçük negatif değerler gürültüdür. Belleksiz çözüm seçilirse bu raporlanır (kaynak alanı) ve ΔF ≈ 0'dır. §24.27'deki tanım değişmiyor; "en iyi bellekli genom" ifadesi "bellekli ailenin (belleksizi kapsayan) en iyisi" olarak okunur. |
| R9-2 | R9-1'den sonra en iyi bellekli genom belleksiz genomun kendisi olabilir; o zaman rekabet doğrulaması bir genomu kendisiyle yarıştırır ve M_zaman = 0 çıkar (etki büyüklüğü δ_b için bilgi vermez). | Önemli | Rekabet doğrulaması ve ek bellek ölçüleri için ayrıca **özgün bellekli** genom (yalnızca bellekli ailenin kendi adayları arasında en iyisi) kaydedilir; rekabet onunla yapılır, M_zaman ve M_zamanE ikisi için de raporlanır. |
| R9-3 | ES'te kısa test tek tohumla (777) yapılır ve 777 tam testte de vardır; seçim o tohumun gürültüsüne uyabilir. | Bilgi | ΔF zaten bağımsız tohumlarla (780–785) ölçülüyor (R8-2). |
| R9-4 | ΔF'nin güven aralığı 6 tohumun bootstrap'ı; kaba ve yüzdelikler kesikli. E3 kuralı (üst sınır < en yüksek ΔF'nin %10'u) geniş aralıkta hiçbir λ'yı seçemeyebilir. | Önemli | Izgaranın alt ucunda (λ = 1/1024) kural sağlanmazsa, ön kayıttan önce ızgara aşağı uzatılır (1/4096, 1/16 384) ve bu belgelenir. Yine sağlanmazsa bağımsız tohumlar 12ye çıkarılır (786–791 eklenir; 780–791). Karar verisiz yazıldı. |
| R9-5 | Belleksiz aile enerji düzeyini (Ein) kullanabiliyor; küçük denemede belleksiz genomun M_zamanE değeri sıfırdan büyük. | Bilgi | Bilinçli (R8-5): ΔF ve M_zaman aynı kapsamda (hızlı iç bellek: h ve dEin). M_zamanE ayrı raporlanır. |
| R9-6 | "Rastgele" ve "Kademe 1 dağılımı" başlangıçları yalnızca ölçekte farklı (sd 1,0 ve 0,5). | Küçük | Kabul; iki farklı ölçek, eniyileyicinin başlangıca duyarlılığını görmeye yeter. Elle yazılmış başlangıç üçüncü, yapısal olarak farklı nokta. |
| R9-7 | Rekabet doğrulamasında aynı genomlar bile sürüklenmeyle r ≠ 0 verebilir (küçük denemede 400 adımda belirgin). | Bilgi | Rekabet doğrulaması betimseldir (§24.26); 20 000 adım ve 3 gölet; sürüklenme ölçeğini göstermek için raporda bir genomun kendisiyle yarışı da verilebilir (keşif). |
| R9-8 | Bellek ölçüleri hızlı olsun diye nmax = 128 ile ölçülüyor (evrimleşmiş genomlarda nmax farklı olabilir). | Küçük | nmax yalnızca dizi boyutunu ve rastgele sayı akışının biçimini değiştirir; tanım aynı. Belgelendi. |

**Hesap:** L4'te --hiz seçeneğiyle ölçülecek; §24.27 tahmini 6–8 saat (~15–20 birim). Toplu boyut 32 (bellek yetmezse --toplu ile küçültülür; sonuç değişmez, sınandı).

**Sıradaki:** kodu da içeren ikinci Gemini incelemesi (sürüm 6, o6_bilgi.py sürüm 2, o6_degerC.py); ardından Colab'da aşama C.


### 24.29 Red team 10: Gemini'nin kod incelemesi, hız sorunu ve düzeltmeler (28 Kasım 2026, 12:15–13:00; veriden önce)

**Kapsam:** Gemini'ye GEMINI_INCELEME_2.md ile kod da verildi: o6_jax_e.py sürüm 6, o6_kademe1.py, o6_bilgi.py, o6_bilgi_lambda.py, o6_degerC.py, sınamalar, bu belge ve model özeti. Bulguların her biri kodla karşılaştırılarak doğrulandı. Ayrıca Colab'daki hız ölçümü (aday başına 0,68 s; tahmin 0,1 s; ana koşu ~52 saat) bir performans hatası ortaya çıkardı (R10-8).

| No | Bulgu | Doğrulama | Önem | Karar |
|---|---|---|---|---|
| R10-1 | **λ, organik madde ve atık gürültüsünü ölçeklemiyor** (Gemini 1, 7). Atık girdisinin gürültüsü sabit 0,1 kalıyordu. Düşük λ'da canlılar, kaynağın çevresinde biriken atık izini görece temiz bir vekil işaret olarak kullanıp ekseni dolanabilirdi. | **Doğru** (perceive: noise[:, 0] ve [:, 4] ölçeklenmiyordu). | Kritik | **Düzeltildi (sürüm 7):** λ verildiğinde organik madde, ışık, atık ve ışık yönü gürültüleri de 1/√λ ile ölçekleniyor. Bu, §24.24'teki ilkenin (ölçüm aygıtının hassasiyeti bütün dış duyulara aynı çarpanla) eksik uygulanmasıydı. λ = 1'de ve λ verilmediğinde sürüm 6 ile birebir aynı (sınandı). ΔI ölçümü (§24.25) etkilenmiyor, çünkü izleyicilerin öznitelikleri bu kanalları içermiyor (mağarada izleyici için organik ve atık yok). |
| R10-2 | **R9-1 ile E3 kuralının etkileşimi** (Gemini 5, 8). En iyi bellekli genom belleksiz bir aday olduğunda, bağımsız tohumlarda iki kazanç özdeş çıkar. Bu durumda ΔF'nin güven aralığı [0; 0] olur ve E3 kuralı belirsizlik olmadan kendiliğinden sağlanır. | **Doğru.** | Önemli | ΔF (R9-1 tanımı) korunuyor ve L koşullarının seçimini belirliyor. Ek olarak **ΔF_özgün** (bellekli ailenin yalnızca kendi adaylarıyla) ve güven aralığı hesaplanıyor; bu aralık hiçbir zaman yozlaşmıyor. **§24.26 E3 kuralının değişikliği (veriden önce):** E3, ΔF_özgün'ün %90 güven aralığının üst sınırı en yüksek ΔF'nin %10'unun altında kalan en yüksek λ'dır. Belleksiz adayın seçildiği λ'lar ayrıca işaretlenir (bellekli_belleksizden). Sınır: ΔF_özgün eniyileyicinin bulduğu bellekli çözüme bağlı. Bu istatistiksel değil, arama kaynaklı bir belirsizlik; elle yazılmış alt sınır ve üç başlangıç bunu sınırlar (F-1). |
| R10-3 | Ölü ve bilgisiz parametreler (Gemini 7): belleksiz ailede tau ve b_h; iki ailede değer çıkışı (W_out[2], b_out[2]; eta = 0 iken etkisiz). | Doğru. Ek olarak mağarada ışık girdisi sıfır, ışık yönü girdisi saf gürültü. | Küçük | Bunlar aranan kümeden çıkarıldı; ışık girdileri (3 ve 7) iki ailede de çıkarıldı. Arama boyutu küçüldü; davranış değişmedi. |
| R10-4 | **Evrim stratejisinin ayrıntıları** (Gemini 5, 9): (a) Rastgele başlangıçlar uyku isteğinin −10 ayarını eziyordu. (b) σ = 0,1 ve lr = 0,05 ile düz gradyan adımı kuşak başına ~0,01. 100 kuşakta zaman sabitlerinin logit'i 0'dan −5'e (τ ≈ 0,005) ulaşamaz. (c) Hep aynı tohumda seçim. | Doğru; (b) hesapla doğrulandı. | Önemli | (a) Rastgele başlangıçlar taban genomun üstüne ekleniyor. (b) **Adam** (OpenAI-ES'in özgün kullanımı; β1 0,9, β2 0,999, lr 0,05; adım boyu kuşak başına ~lr, 100 kuşakta ~5). Ayrıca geniş başlangıçta zaman sabitleri log-düzgün [0,003; 0,5] aralığından çekiliyor. (c) Kısa testin tohumu kuşaktan kuşağa 777, 778, 779 arasında dönüyor; kuşak içinde ortak rastgele sayılar korunuyor. §24.27'deki ES tanımının değişikliği, veriden önce. |
| R10-5 | **Elle yazılmış EMA filtresi gürültülü uçta doyuyor** (Gemini 3, 10). W_in = 1 iken kimyasal gürültüsü λ = 1/1024'te sd ≈ 3,2; tanh doyar ve doğrusal ortalama bozulur. Ek olarak dEin kanalında iki zaman sabitli fark ikinci türev hesaplıyordu. | Doğru. | Önemli | Giriş kazancı g ∈ {1; 0,2; 0,04} taranıyor, çıkış ağırlığı w/g. dEin kanalında tek yavaş ortalama: yuvarlanma = b − (w/g)·h_yavaş, τ ∈ {0,5 … 0,005}. Belleksiz kinezis üç kanalda taranıyor: kimyasal, sıcaklık, enerji düzeyi. |
| R10-6 | **Bellek ölçüleri seçim tohumlarında ölçülüyordu** ve küçük denemede adım sayısı yok sayılıyordu (Gemini 4, 13). Ayrıca 6 bağımsız tohum az (Gemini 11). | Doğru (bellek_olculeri çağrısında steps ve seeds yoktu). | Önemli | M_zaman ve M_zamanE bağımsız tohumlarda ve tam test uzunluğunda ölçülüyor (sınandı: kazanç bağımsız tohumların ortalamasıyla aynı). **Bağımsız tohumlar baştan 12 (780–791).** R9-4'teki 12 tohum yedeği gereksizleşti; ızgarayı aşağı uzatma yedeği kalıyor. |
| R10-7 | Rekabet doğrulaması (Gemini 12, 14): tükenme tavan etkisi (§13.3); sürüklenme denetimi yok; yalnızca L3'te yapılıyor. | Doğru. | Önemli | Rekabet **her λ'da** yapılıyor: özgün bellekli – belleksiz, artı özgün bellekli genomun kendisiyle yarışı (sürüklenme ölçeği). r'ye ek olarak tükenme öncesi r (iki grubun da en az 10 canlısı olduğu son gözlem) ve tükenme bilgisi kaydediliyor. Böylece L1, L2 ve L3'ün hepsinde doğrulama oluyor. Ek süre: λ başına ~6 × 20 000 adım. |
| R10-8 | **Performans hatası (Colab hız ölçümünden).** Poisson alımı her adımda bütün ızgarada (131 bin hücre) örnekleniyordu. Ölçüm (bulut işlemcisi, aday başına adım süresi): κ_u kapalı 7,4 ms, açık 50 ms. | Doğrulandı. | Kritik (bütçe) | **Düzeltildi (sürüm 7):** Sayım yalnızca canlı bulunan hücrelerde ve hücre başına bir kez yapılıyor (temsilci: hücredeki en küçük dizinli canlı). Alım yalnızca canlı bulunan hücrelerde sıfırdan büyük olduğu için dağılım aynı (sınandı: aynı hücredeki iki canlı aynı payı alıyor; hücre toplamında ortalama ve varyans oranları beklenenle uyumlu; tuz korunumu). Rastgele sayı akışı sürüm 6'dan farklı. Bu fark yalnızca κ_u açıkken ortaya çıkıyor; bunun da şimdiye kadarki tek kullanımı sınamalardı (ΔI izleyicileri kendi sayımlarını yapıyor). Düzeltmeden sonra 7,6 ms. Hız ölçümü dört toplu boyutunu deneyip en hızlısını öneriyor; varsayılan toplu boyutu 8. |
| R10-9 | Sınama kapsamı açığı (Gemini 16): el yazımı, ΔF ve rekabet aşamaları sınanmıyordu. | Doğru. | Önemli | test_o6_degerC.py sürüm 2: 30 sınama. Bunlara üç aşamanın küçük uçtan uca sınaması, R10-2…R10-6'nın sınamaları ve maskeler dahil. |
| R10-10 | **Rekabet doğrulamasının ağırlığı** (Gemini 15): L3'te bellekli genom rekabette kazanamıyorsa, evrim deneyinin Ö17'yi sınama gücü baştan zayıflar. | Katılıyorum. | Önemli | **Ön koşul (veriden önce):** L3'te özgün bellekli – belleksiz rekabetinin tükenme öncesi r'si, üç gölette de kendisiyle yarışın r aralığının üstünde değilse evrime geçilmez. *Kesin tanım (13:55 eklendi; aşama C'den önce):* sınanan, bellekli – belleksiz yarışının üç göletteki tükenme öncesi r değerlerinin **her birinin**, özgün bellekli genomun kendisiyle yarışındaki üç |r| değerinin en büyüğünden büyük olmasıdır. Sağlanmazsa evrime geçilmez. Durum incelenir ve karar yeni bir kayıtla verilir. Ölçütün gerekçesi: r ≤ 0 ya da sürüklenmeden ayırt edilemiyor olması. Bu ve aşama C'nin geri kalanı evrim verisinden önce olduğu için sonradan bir kaçış yolu değildir; sonuç ne olursa olsun raporlanır. |
| R10-11 | Enerji algısında tanh doyması (Gemini 2): düşük λ'da tanh(10·dE) neredeyse işaret dedektörüne dönüşür. Gürültü sıfır olmayan ortalama değişimleri sıfıra doğru büzer. | Doğru (λ = 1/256'da 10·sd ≈ 5, 1/1024'te ≈ 11). | Bilgi | **Korunur.** Doyma Kademe 1'den beri var ve gerçek reseptör doymasına karşılık geliyor. Bilgi kaybı aynı eksen yönünde (λ düştükçe azalan bilgi). ΔI izleyicileri aynı dönüşümü kullandığı için ölçümle tutarlı. Raporda yazılır: dış kimyasal ve sıcaklık kanalları doymasız, enerji kanalı doymalı. |
| R10-12 | Sıfırlanmayan durum kanalları (Gemini 4): uyku durumu (uyanma süresi 20 adım) ve kaldırma durumu (bst). | Doğru; biliniyordu (§24.8 D-2, §24.27 R8-6). | Küçük | Sınırlılık olarak korunur. bst ağa girdi olarak dönmüyor; uyku beslenmeyi kestiği için bellek stratejisi olarak pahalı. |
| R10-13 | Kayıt ayrıntıları: `gp` avlanma kazancından önce yazılıyor; dosyalar `with` olmadan açılıyor. | Doğru. | Küçük | 1b'de avlanma etkisiz; K1-R ön kaydında not edilecek. Dosya işlemleri `with` ile yazıldı. |
| R10-14 | Poisson, rastgele sayılar, ΔI ölçümü ve izleyici–motor uyumu (Gemini 1, 3, 5, 6): hata bulunmadı. | — | — | Değişiklik yok. |

**Kod sürümleri:**
- o6_jax_e.py sürüm 7. Sürüm 6, o6_jax_e_v6.py adıyla saklandı.
- test_o6_e7.py (yeni).
- o6_degerC.py sürüm 2. Sürüm 1, o6_degerC_v1.py adıyla saklandı.
- test_o6_degerC.py: 30/30.
- Özetler: KOD_LISTESI.md.

**Değişen kararların özeti (hepsi veriden önce):**
- E3 kuralı ΔF_özgün'e dayanıyor (R10-2).
- ES Adam kullanıyor ve seçim tohumu dönüyor (R10-4).
- Bağımsız tohumlar 12 (R10-6).
- Rekabet her λ'da, sürüklenme denetimiyle (R10-7).
- Evrimden önce L3 rekabet ön koşulu var (R10-10).

**Değişikliklerden sonraki kendi denetimim (13:55):** Sürüm 7 ve aşama C sürüm 2'deki farklar yeniden tarandı.
- Poisson temsilci seçimi yalnızca canlıları sayıyor.
- Adam, bilgisiz yönde kuşak başına ~0,05 rastgele yürüyüş üretiyor; 100 kuşakta ±0,5 sürüklenme, kabul edilebilir.
- Rekabet her λ'da yaklaşık 15 dakika ek süre getiriyor.
- Bellek ölçüleri 12 tohumla λ başına yaklaşık 10 dakika ek süre getiriyor.
- Tek bulgu R10-10'un belirsiz tanımıydı; yukarıda kesinleştirildi.

Üçüncü bir dış inceleme aşama C'den önce gerekmiyor. Sürüm 2 kodu ve ΔF sonuçları ön kayıttan önceki bağımsız incelemeye (aşama F) girecek.

**Sıradaki:** Sınamaları Colab'da yeniden çalıştırmak; hız ölçümü (beklenen: aday başına ~0,1 s ya da daha az); ardından ana koşu.


### 24.30 Red team 11: standart testte enerji deposu gerçekçi değildi; aşama C'nin ilk koşusu durduruldu (28 Kasım 2026, 18:10; evrim verisinden önce)

**İlk koşu** (Colab L4, 15:00–18:10; kod o6_degerC.py `2c571b3953b16e24`, o6_jax_e.py `0744fab0d15beb7b`; çıktılar YZDeney/sonuclar/es; keşif olarak saklanıyor, karar verisi değil). λ = 1/1024 tamamlandı, λ = 1/256 yarıda kesildi. λ = 1/1024'te tam test kazançları:

| Aile, başlangıç | Kazanç |
|---|---|
| Bellekli, rastgele | 0,0997 |
| Bellekli, elle yazılmış | 0,136 |
| Bellekli, Kademe 1 | 0,103 |
| Belleksiz, rastgele | 0,105 |
| Belleksiz, elle yazılmış | 0,165–0,171 |
| Belleksiz, Kademe 1 | 0,101 |

Sonuç: ΔF = 0, çünkü bellekli ailenin en iyisi belleksiz adaydan geldi. ΔF_özgün = −0,29 [−0,35; −0,23]. Seçilen belleksiz genomda M_zaman = 0, **M_zamanE = 0,77**. Rekabette özgün bellekli genom belleksizi yendi (r = +0,33); belleksiz grup ilk 1000 adımda 10 canlının altına düştüğü için tükenme öncesi r hesaplanamadı. Kendisiyle yarış r = −0,03.

| No | Bulgu | Önem | Karar |
|---|---|---|---|
| R11-1 | **Standart testte enerji deposu gerçekçi değil.** Üreme kapalı olduğu için canlının enerjisi bölünmeyle sıfırlanmıyor ve sınırsız birikiyor (sınama: 2000 adımda en yüksek enerji 40,9; e_rep = 10). Enerji düzeyi girdisi böylece o ana kadarki alımın gürültüsüz bir toplamına, yani kusursuz bir yavaş belleğe dönüşüyor; algı ekseni λ bu kanala dokunmuyor. Belleksiz genom bunu "doyduysan dolaşma" türü bir aramaya çevirdi (M_zamanE = 0,77). Evrimde canlı e_rep'te bölünüyor ve enerjisi yarıya iniyor; aynı strateji orada çöküyor (rekabette belleksiz grubun hızlı tükenmesi bununla tutarlı). Bu, standart testin evrimdeki enerji düzenini yansıtmadığı anlamına geliyor. Hem ΔF hem M_zaman aynı testle ölçüldüğü için ikisi de etkileniyordu. §24.23 G-3 ve §24.27 R8-5 enerji düzeyi kanalını görmüştü, ama testteki gerçekçi olmayan birikimi görmemişti. | Kritik | **Düzeltildi (o6_jax_e.py sürüm 8):** bölünme benzetimi. Üreme kapalıyken enerjisi e_rep'i aşan canlı, gerçek bölünmedeki gibi (E − body)/2'ye iner; yavru oluşmaz (yavru göletten ayrılmış sayılır). Enerji deposu evrimdekiyle aynı aralıkta kalır. params_1b'de açık; varsayılan kapalı (sürüm 7 ve Kademe 1 testiyle birebir). Üreme açıkken etkisiz. 1b'de bütün standart test ölçülerine uygulanır: ΔF, M_zaman, M_zamanE ve evrimleşmiş genomların bütün M ölçüleri. Böylece ölçüler yine aynı birimde. Kademe 1 standart testinden bir sapma olarak raporlanır; Kademe 1 ile karşılaştırma zaten nitel (§24.3). Enerji düzeyi kanalı belleksiz ailede serbest kalmaya devam ediyor (R8-5); artık verdiği bilgi gerçekçi: açlık durumu, e_rep/2 ile e_rep arasında. |
| R11-2 | Rekabette ilk gözlem 1000. adımdaydı; hızlı tükenmede tükenme öncesi r hesaplanamadı. | Önemli | İlk 2000 adım 100 adımda bir, sonrası 1000 adımda bir gözleniyor. |
| R11-3 | İlk koşunun bulgusu bir uyarı da taşıyor: rastgele ve Kademe 1 başlangıçlı ES koşuları her iki ailede ~0,10'da takıldı (yerel çözüm). Bulunan en iyi çözümler elle yazılmış başlangıçlardan geldi. | Bilgi | F-1 doğrulandı: elle yazılmış alt sınırlar ve çok başlangıç gerekli. Yeni koşuda da kaynak alanları raporlanacak. |

**Kod:**
- o6_jax_e.py sürüm 8 (sürüm 7, o6_jax_e_v7.py adıyla saklandı); test_o6_e8.py 8/8.
- o6_degerC.py sürüm 3 (sürüm 2, o6_degerC_v2.py adıyla saklandı).
- Yeni koşunun çıktı klasörü YZDeney/sonuclar/es_v2. Eski klasör kullanılmaz; aynı klasör kullanılsaydı yeniden başlatma mantığı eski sonuçları "bitmiş" sayardı.

**Önceden yazılan kurallar değişmiyor:** E3, L1, L2 seçimi (§24.26, §24.29 R10-2), L3 rekabet ön koşulu (R10-10) ve yorum ağacı aynen geçerli.


### 24.31 Red team 12 (Gemini, üçüncü inceleme) ve red team 13 (kendi denetimim): standart testin ölçüsü, algı gürültüsünün biçimi, başlangıç konumu (28 Kasım 2026, 22:40–00:30; evrim verisinden önce; kullanıcı onayı 22:37)

**Kapsam:** Gemini'ye GEMINI_INCELEME_3.md ile şunlar verildi: sürüm 8 motoru, aşama C sürüm 3, sınamalar, bu belge ve ilk koşunun günlüğü. Bulguların her biri kodla karşılaştırılarak doğrulandı.

| No | Bulgu | Doğrulama | Önem | Karar |
|---|---|---|---|---|
| R12-1 | **Standart test brüt kazancı ölçüyor.** Hareket, sıcaklık ve atık bedelleri düşülmüyor; ölen canlılar paydadan çıktığı için ölüm cezalandırılmıyor. Evrimde seçilim net enerji ve hayatta kalma üzerinden işliyor; standart test ile rekabet arasındaki çelişkinin yapısal kaynağı bu. | Doğru (step: `alive_start_gain = gain.sum()`; payda o adımda hayatta olanlar). | Kritik | **Ölçü "net üretim" oldu:** (bölünmelerde ayrılan enerji + hayatta kalanların son enerjisi − başlangıç enerjisi) / (n0 · adım). Bedeller ve ölüm dahil; benzetilmiş bölünmelerle evrimdeki bölünme hızına en yakın sürekli ölçü. **ΔF de M_zaman da (bütün M ölçüleri de) bununla ölçülür;** iki ölçü yine aynı birimde (F-6). **Bu, Ö17'nin birincil ölçüsü M_zaman'ın biriminin değişmesi demek.** Ö17 henüz ön kayda girmedi; değişiklik evrim verisinden önce ve gerekçesiyle yapılıyor. Brüt kazanç da raporlanmaya devam ediyor (Kademe 1 ile karşılaştırma için). |
| R12-2 | **Kimyasal ve enerji algısındaki Gauss gürültüsü bilgi sızdırıyor.** Gürültü varyansı derişimle büyüdüğü için sinyalin büyüklüğü tek başına derişimi ele veriyor. | Doğru, ve Gemini'nin söylediğinden ağır. Fisher bilgisi: gerçek Poisson sayımında κ/C. Ortalaması C, varyansı C/κ olan Gauss'ta κ/C + 1/(2C²). Fazladan gelen 1/(2C²) terimi gerçekte olmayan bir bilgi; λ = 1/1024'te (κ_c ≈ 0,1) gerçek bilgiden onlarca kat büyük. | Kritik | **Sayım gerçek Poisson örneklemesiyle yapılıyor:** `say` işlevi küçük ortalamada (≤ 30) tam Poisson (sabit adımlı ters dağılım, döngüsüz), büyükte Gauss kullanıyor. Büyük ortalamada sahte terim 1/(2m) < %1,7. Alım, algılanan kimyasal ve algılanan enerji değişimi bununla örnekleniyor. Uykuda etkin sayım ölçeği sleep_noise_mult² kat küçülüyor. Yan kazanç: döngülü jax.random.poisson ortadan kalktı; adım süresi işlemcide 7,6'dan 4,5 ms'ye indi. |
| R12-3 | **Enerji düzeyi algısı gürültüsüz.** λ'yı dolanan, gürültüsüz bir yavaş bellek kanalı. | Doğru. Ayrıca bir tutarsızlık var: enerji değişimi algısı gürültülü, düzeyi değil. | Önemli | λ verildiğinde enerji düzeyi algısına da sensor_sd/√λ gürültü ekleniyor. Canlının gerçek enerjisi değişmiyor. Gerekçe: λ, canlının sinyal işleme hassasiyeti; aynı ilke iç duyuya da uygulanıyor. En gürültülü uçta enerji düzeyini kullanmak artık zaman içinde ortalama almayı, yani belleği gerektiriyor. |
| R12-4 | **Klonların hepsi kaynağın üstünde başlıyor.** Bu "yerinde dur" çözümünü ödüllendiriyor ve kaynağı bulma yeteneğini hiç sınamıyor. Belleğin bilgi değeri en çok kaynağa 10–20 hücre uzaklıkta (§24.25). | Doğru (init_state: C > 0,3 olan hücreler). | Önemli | **Karışık başlangıç (test_baslangic='karisik'):** klonların yarısı sıcak bölgede, yarısı kaynaktan yatayda 10–30 hücre uzakta, rastgele derinlikte başlıyor. ΔF, M_zaman ve rekabette (iki grup karıştırılarak) aynı kural. Evrimleşmiş genomların ölçümünde de bu kural kullanılacak; Kademe 1'deki "evrim sonundaki konum" kuralı yerine. |
| R12-5 | **Bölünme benzetiminde yavrunun maddesi sistemden siliniyordu;** kaynak çevresinde yapay bir tuz kaybı. | Doğru; benim gözden kaçırdığım bir şey. | Önemli | Yavrunun tuzu (q_salt · (E + body)/2) hücreye geri veriliyor. Sınama: 1500 adımda tuz kayması 2·10⁻⁶. |
| R12-6 | **Evrim stratejisi yerel çözümde takılıyor:** yuvarlanma çıkışı doyuyor, σ = 0,1 doymuş bölgeden çıkamıyor. | Akla yatkın; R12-4 ile birlikte tutarlı. | Önemli | σ, 100 kuşakta doğrusal olarak 0,25'ten 0,05'e iniyor. Başlangıçlar: geniş rastgele, en iyi elle yazılmış strateji, öbür kanaldaki en iyi elle yazılmış strateji. Kademe 1 başlangıcı çıkarıldı; ilk koşuda rastgeleyle aynı yere düşmüştü. |
| R12-7 | Yoğunluk farkı: standart testte 100 klon, evrimde ~900 canlı. | Doğru. | Bilgi | Değişiklik yok. Evrimdeki nüfus koşula göre değişecek ve önceden bilinmiyor; farkı rekabet doğrulaması yakalıyor. Sınırlılık olarak raporlanır. |
| R12-8 | Benzetilmiş bölünmede ebeveynin durumu (h, dE_prev) sıfırlanmıyor; evrimde yavrular sıfırdan başlıyor. | Doğru. | Küçük | Gerçek bölünmede de ebeveyn durumunu korur, yalnızca yavru sıfırdan başlar. Standart testte yavru olmadığı için yeni doğanların payı eksik; sınırlılık olarak raporlanır. |

**Red team 13 (değişikliklerden sonra kendi denetimim):**

| No | Bulgu | Önem | Karar |
|---|---|---|---|
| R13-1 | Net üretim sıfır ya da eksi olabilir. En iyi strateji bile bir λ'da net üretemiyorsa ΔF ve M ölçüleri tanımsız (goreli_kayip). | Önemli | **Kural (veriden önce):** bir λ'da en iyi bellekli ve en iyi belleksiz stratejinin bağımsız tohumlardaki net üretimi ≤ 0 ise o λ "standart testte yaşanamaz" sayılır; E3 ya da L koşulu olamaz ve raporlanır. Bootstrap'ta tanımsız yeniden örneklemeler dışarıda kalır (nanpercentile). |
| R13-2 | Gerçek Poisson algısında en gürültülü uçta tek molekül okuması kimyasal girdisini ~10'a çıkarıyor (κ_c ≈ 0,1). Ağ girdisinde ağır kuyruklu bir dağılım. | Bilgi | Fiziksel olarak doğru (sayım tahmini). Elle yazılmış filtrelerde giriş kazancı 0,04'e kadar taranıyor; ES ağırlıkları serbest. |
| R13-3 | §24.25'teki ΔI ölçümü eski (Gauss) algı modeliyle yapılmıştı. | Önemli | ΔI, o6_bilgi.py izleyicileri yeni sayım modeline uyarlanarak yeniden ölçülecek (bulut çalışma alanı; ön kayıttan önce). ΔI ikincil ölçü olduğu için aşama C'yi beklemez. |
| R13-4 | Eski sürümlerle birebir eşitlik bekleyen sınamalar (test_o6_e6, e7, e8), sürüm 9'un bilinçli değişikliklerinde kalıyordu. | Bilgi | Eşdeğerlik sınamaları hâlâ geçerli koşullara daraltıldı (κ_u ve λ kapalı; eski ölçü ve başlangıç). Yeni davranış test_o6_e9.py'de sınanıyor (24 sınama). |

**Kod:**
- o6_jax_e.py sürüm 9; sürüm 8, o6_jax_e_v8.py adıyla saklandı. test_o6_e9.py 24/24.
- o6_degerC.py sürüm 4; sürüm 3, o6_degerC_v3.py adıyla saklandı. test_o6_degerC.py 36/36.
- Öbür sınamalar: test_o6_e8 8/8, test_o6_e7 11/11, test_o6_e6 22/22, test_o6_e 62/62, test_o6_bilgi 16/16. Küçük gölette uçtan uca deneme çalıştı.
- Çıktı klasörü YZDeney/sonuclar/es_v3.
- Özetler: KOD_LISTESI.md.

**Sıradaki:** Dördüncü Gemini incelemesi (sürüm 9 ve aşama C sürüm 4); sonra aşama C koşusu.


### 24.32 Red team 14 (Gemini, dördüncü inceleme) ve kendi denetimim (29 Kasım 2026, 23:05–00:00; evrim verisinden önce)

**Kapsam:** Gemini'ye GEMINI_INCELEME_4.md ile sürüm 9 motoru, aşama C sürüm 4, sınamalar ve bu belge verildi. Gemini `say` örnekleyicisini, net üretim ölçüsünü ve karışık başlangıcı doğru buldu. Bir kritik ve iki önemli bulgu verdi. Hepsi kodla doğrulandı.

| No | Bulgu | Doğrulama | Önem | Karar |
|---|---|---|---|---|
| R14-1 | **Enerji değişimi algısında gürültüsüz bedel sızıntısı.** dEp = dE_prev + (sayım(gp)/κ_E − gp) ifadesi, dE_prev = gp − bedel olduğu için sayım(gp)/κ_E − bedel'e iniyor. En gürültülü uçta sayım çoğu adımda 0 geliyor; o adımlarda canlı −bedeli, yani sıcaklık stresini (kaynağa uzaklık), gürültüsüz okuyor. Sayım sıfırdan büyükken de bedel, okumanın kesirli kısmından ayıklanabiliyor. Belleksiz ailede dEin kapalı olduğu için bu yalnızca bellekli aileye yapay bir avantaj veriyordu. | **Doğru.** Yeni sınama sürüm 9'da kalıyor (sayım 0 iken algı = −bedel; değerler sayım ızgarasının dışında), sürüm 10'da geçiyor. | Kritik | **Düzeltildi (sürüm 10):** kazanç ve bedel ayrı ayrı sayılıyor: dEp = (sayım(κ_E·gp) − sayım(κ_E·bedel))/κ_E; bedel = max(gp − dE_prev, 0). Ortalama yine gerçek enerji değişimi; varyans (gp + bedel)/κ_E. Fiziksel yorum: canlı giriş ve çıkış akışlarını ayrı ayrı, aynı hassasiyetle algılıyor. |
| R14-2 | **goreli_kayip patlayabilir.** Net üretim eksi olabildiği için, tam değer sıfıra yakın pozitifken kısıtlı değer eksiyse oran 1'in çok üstüne çıkar. Bu, E3/L1/L2 kuralındaki "en yüksek ΔF'nin %10'u" ölçeğini bozar. | Doğru. | Önemli | Kısıtlı değer alttan 0'da kırpılıyor: (tam − max(kısıtlı, 0))/tam. Böylece kayıp en çok 1 (tam kayıp). Brüt kazanç hiçbir zaman eksi olmadığı için Kademe 1 ölçüsünde etkisiz. |
| R14-3 | R13-1 yaşanamazlık kuralı yalnızca belgede vardı, kodda yoktu. | Doğru. | Önemli | asama_df artık `yasanabilir` bayrağı yazıyor: en iyi stratejinin bağımsız tohumlardaki net üretimi > 0. Bellekli aile belleksizi kapsadığı için ölçüt en iyi bellekli genom. Yalnızca belleksiz ≤ 0 ise yaşanabilir sayılır (ΔF = 1, bellek zorunlu). |
| R14-4 | En gürültülü uçta tek molekül okuması (~10) elle yazılmış filtrenin giriş kazancını doyurabilir. | Doğru. | Küçük | Giriş kazancı ızgarasına 0,01 eklendi. |
| R14-5 | Karışık başlangıçtaki 20–30 hücre halkası, "uzaktan kaynağa dönüş" becerisini evrimdekinden fazla ağırlıklandırabilir. Halka yarıçapa göre düzgün örnekleniyor, alana göre değil (10–20 bandı daha yoğun). | Doğru. | Küçük | Değişiklik yok. Bütün λ koşullarında aynı uygulandığı için eksen karşılaştırmasını bozmaz. Sınırlılık olarak raporlanır. |
| R14-6 | `say` işlevinin sınır durumları (m = 0, çok küçük m, m ≈ 30, float32'de exp(−30), u ≈ F) ve Gauss dalına geçiş. | Gemini: sağlam. | — | Değişiklik yok. |

**Kendi denetimim (değişikliklerden sonra):**
- Bedel tahmini max(gp − dE_prev, 0), avlanma kazancını içermiyor: gp avlanmadan önce yazılıyor (R10-13). 1b'de avlanma etkisiz; K1-R ön kaydında not edilecek.
- Öbür kanallarda aynı türden bir sızıntı yok:
  - Kimyasal algısı saf sayım/κ_c.
  - Sıcaklık, enerji düzeyi, organik madde ve atık sürekli ve sabit varyanslı Gauss gürültüsü alıyor; kesirli kısım ya da varyans üzerinden bilgi taşımıyor.
  - Hareket bedeli canlının kendi hareketini bildiriyor; bu gerçek bir bilgi.
- ΔI izleyicileri (o6_bilgi.py) bu yeni enerji algısı modeline de uyarlanacak (R13-3).

**Kod:**
- o6_jax_e.py sürüm 10; sürüm 9, o6_jax_e_v9.py adıyla saklandı.
- o6_degerC.py sürüm 5; sürüm 4, o6_degerC_v4.py adıyla saklandı.
- test_o6_e9.py 26/26. Yeni R14-1 sınamaları sürüm 9'da kalıyor, yani sızıntıyı yakalıyor.
- test_o6_degerC.py 38/38 (yeni: yaşanabilirlik bayrağı, goreli_kayip kırpması).
- Öbür sınamalar: test_o6_e8 8/8, test_o6_e7 11/11, test_o6_e6 22/22 (enerji algısı sınaması yeni modele uyarlandı), test_o6_e 62/62, test_o6_bilgi 16/16. Küçük gölette uçtan uca deneme çalıştı.
- Özetler: o6_jax_e.py `feddeaec49eec69c`, o6_degerC.py `ac99429a6a4834b1`.

**Sıradaki:** Aşama C koşusu (çıktı YZDeney/sonuclar/es_v3; sınama beklentisi 38/38). Ardından ΔI'nın yeni algı modeliyle yeniden ölçümü (R13-3).


### 24.33 Red team 15: sürüm 10 üzerinde kanal kanal denetim ve seçim kurallarının tanımsız durumları (29 Kasım 2026, 00:30; evrim verisinden önce; kullanıcının isteğiyle, beşinci Gemini incelemesinden önce)

**Algı kanalları tek tek** (her kanal için iki soru: gürültünün biçimi derişim hakkında gerçekte olmayan bir bilgi taşıyor mu; gürültüsüz bir bileşen λ'yı dolanıyor mu):

| Kanal | Sürüm 10'daki biçim | Değerlendirme |
|---|---|---|
| Kimyasal | sayım(κ_c·C)/κ_c | Saf Poisson. Sızıntı yok (R12-2 kapandı). |
| Sıcaklık | T + Gauss(2·sd/√λ) | Sabit varyans; varyans ya da kesir üzerinden bilgi yok. |
| Enerji değişimi | (sayım(κ_E·gp) − sayım(κ_E·bedel))/κ_E, sonra tanh | Kapandı (R14-1). En gürültülü uçta üç değerli bir işaret (0, ±1). |
| Enerji düzeyi | E/e_rep + Gauss(sd/√λ) | Sabit varyans. Gürültüsüz ortalamaya ancak zaman içinde ortalama alarak, yani bellekle ulaşılır. Bu meşru bir kanal; 'zamanE' bu kanalı da kapatır. |
| Organik madde, atık | değer + Gauss(sd/√λ) | Sabit varyans. Atık izi gerçek bir dış işaret (kalabalık); λ ile ölçekli. |
| Işık, ışık yönü | mağarada 0 + gürültü | Bilgisiz; iki ailede de aranmıyor (R10-3). |
| Sabit girdi (1) | — | — |

**Bulgular:**

| No | Bulgu | Önem | Karar |
|---|---|---|---|
| R15-1 | **ΔF_özgün'ün tanımsız durumu.** Bulunan en iyi özgün bellekli strateji net üretemiyor (≤ 0), belleksiz üretiyorsa goreli_kayip nan veriyordu. Bootstrap da nan örneklemeleri atıyor ve aralığı yanlı hesaplıyordu. E3 kuralı (ΔF_özgün üst sınırı) bu durumda değerlendirilemezdi. | Önemli | **Tanım (veriden önce):** a > 0 ise goreli_kayip(a, b). a ≤ 0 ve b > 0 ise −∞: bulunan bellekli strateji yaşayamıyor, belleksiz yaşıyor, yani bellek değeri bulunamadı ve E3'e uygun. İkisi de ≤ 0 ise tanımsız (yaşanamaz; R13-1). Bootstrap −∞ değerleri sıralamaya katıyor; yüzdelikler 'nearest' yöntemiyle alınıyor (ara değer hesabı −∞ ile nan üretmesin). Sonlu durumlarda fark yüzdelik yönteminden gelen çok küçük bir kayma. `ozgun_yasanabilir` bayrağı eklendi. |
| R15-2 | Kısa testte (1000 adım) net üretimdeki −e0/adım terimi, tam teste (3000 adım) göre ölümü göreli olarak daha ağır cezalandırıyor. | Bilgi | Kuşak içi sıralama aynı ölçüyle yapıldığı için tutarlı. Son seçim tam teste ve bağımsız tohumlara göre (R8-1). |
| R15-3 | --hiz tahmini rekabeti (λ başına ~15 dk) ve genişleyen el yazımı ızgarasını içermiyor. | Küçük | Toplam süre tahmine ~2 saat eklenerek okunacak. |
| R15-4 | ΔI yeniden ölçümü (R13-3) hâlâ bekliyor. | Bilgi | Aşama C'yi beklemez; ön kayıttan önce. |

Seçim kurallarının bütün durumları artık tanımlı:
- ΔF (R9-1): en iyi bellekli > 0 ise [0, 1]; değilse yaşanamaz.
- ΔF_özgün: (−∞, 1] ya da tanımsız.
- E3: ΔF_özgün üst sınırı < en yüksek ΔF'nin %10'u; yalnızca yaşanabilir λ'lar arasından.
- L1, L2: ΔF'ye göre; yalnızca yaşanabilir λ'lar arasından.
- L3: λ = 4; yaşanamazsa ön kayıttan önce karar verilir.

**Kod:** o6_degerC.py sürüm 6 (sürüm 5, o6_degerC_v5.py adıyla saklandı); test_o6_degerC.py 41/41; küçük gölette uçtan uca deneme çalıştı. Motor değişmedi (sürüm 10).

**Sıradaki:** Beşinci Gemini incelemesi (GEMINI_INCELEME_5.md).


### 24.34 Red team 16 (Gemini, beşinci inceleme): engel yok; seçim kurallarının uç durumları kilitlendi (29 Kasım 2026, 23:45; aşama C koşusundan önce)

**Gemini'nin hükmü:** "Ana koşunun başlatılmasına kritik bir engel görmüyorum." Gemini R14-1 düzeltmesini 1b için her durumda doğru buldu (açlık, uyku, uyanma, yeni doğan, bölünme benzetimi). §24.33'teki kanal tablosuna katıldı; sızıntı bulmadı. Kod değişikliği gerektiren bir bulgu yok. Gemini sınama betiklerini çalıştırmadığını, incelemenin statik olduğunu belirtti.

**Koşudan önce kilitlenen kurallar (veriden önce):**

| No | Uç durum | Kural |
|---|---|---|
| R16-1 | E3 ile L3 arasında yeterli yaşanabilir λ yok. S = E3 ile L3 arasındaki yaşanabilir ızgara noktaları kümesi. | \|S\| ≥ 2: L1 ve L2 §24.26'daki kurala göre; ikisi aynı noktaya düşerse L1, S içindeki bir alt noktayı alır (E3'ün kendisini değil). \|S\| = 1: tek bir ara koşul (L) bu noktadır; koşullar N, E3, L, L3. \|S\| = 0: koşullar N, E3, L3. E3 kurulamazsa L1 ve L2, L3'ün altındaki yaşanabilir noktalardan aynı kuralla seçilir; koşullar N, L1, L2, L3. Her durumda eğilim testi o koşullarla yapılır ve koşul sayısı ön kayıtta yazılır. |
| R16-2 | R9-4'teki aşağı uzatma ile yaşanamazlığın etkileşimi. | Izgara yalnızca λ = 1/1024 **yaşanabilir** olduğu ve hiçbir yaşanabilir λ E3 ölçütünü sağlamadığı durumda aşağı uzatılır (1/4096, 1/16 384). λ = 1/1024 yaşanamazsa uzatılmaz (daha düşük λ daha da az yaşanabilir olur); E3 kurulamaz. Uzatılan noktalara da aynı yaşanabilirlik kuralı uygulanır. |
| R16-3 | R10-10 rekabet ön koşulunda hangi r'nin kullanılacağı belirsizdi. | Kendisiyle yarışta `r_1000adim` kullanılır (orada tükenme beklenmez; tükenme yoksa iki ölçü eşit). Bellekli–belleksiz yarışında `r_tukenme_oncesi` kullanılır. Bir gölette o değer tanımsızsa (ilk 100 adımda bir grup 10 canlının altına düşmüş) o gölet için `r_1000adim` kullanılır. Ölçüt aynı kalıyor: üç göletin her birinde bellekli–belleksiz değeri, kendisiyle yarışın üç \|r\| değerinin en büyüğünden büyük olmalı. |

**Sınırlılıklar (rapora girecek):**
- **R16-4:** 12 tohumla oran istatistiğinin yüzdelik bootstrap'ı nominal %90'dan biraz dar olabilir (Gemini'nin tahmini: gerçek kapsama ~%82–86). E3 kuralı üst sınıra baktığı için bu iyimser yönde bir sapma. E3 kararı sınırda kalırsa (üst sınır, eşiğin ±%20'si içinde) bu not edilir. Ayrıca bootstrap'ta atılan tanımsız örneklemlerin oranı ham dizilerden hesaplanıp raporlanır.
- **R16-5:** Rekabette konumlar karıştırılarak dağıtılıyor; gruplara tam 50 + 50 düşmesi garanti değil (sapma ~3–4 canlı). Üç gölet ve sürüklenme denetimi bunu karşılıyor. İleride tabakalı dağıtım daha temiz olur.
- **R16-6:** Colab kopmasından sonra hep aynı komutla devam edilmeli; `calistirma_bilgisi.json` her çalıştırmada yeniden yazılıyor.

**K1-R için not (R16-7):** gp avlanma kazancından önce yazılıyor. Avlanmanın etkin olacağı K1-R'den önce gp'nin avlanmadan sonra yazılması ya da bedelin durumda ayrıca saklanması gerekiyor. 1b'yi etkilemiyor.

**Karar:** Aşama C koşusu motor sürüm 10 (`feddeaec49eec69c`) ve aşama C sürüm 6 (`3e72c2be3898b961`) ile başlatılabilir. Çıktı klasörü YZDeney/sonuclar/es_v3.


### 24.35 Aşama C ara gözlemleri (λ = 1/1024 ve 1/256): ΔF ile rekabet ters yönde (29 Kasım 2026, 05:45; koşu sürerken, kalan λ'ların sonuçları görülmeden)

Bu bir manipülasyon denetimi verisi; evrim verisi değil. Kayıt, kalan beş λ'nın sonuçları görülmeden yapıldı.

**Gözlemler:**

| λ | G bellekli (12 tohum ort.) | G belleksiz | ΔF [%90 GA] | M_zaman | Rekabet r_tukenme_oncesi (3 gölet) | Kendisiyle yarış \|r\| en büyük |
|---|---|---|---|---|---|---|
| 1/1024 | 0,085 | 0,076 | 0,105 [0,077; 0,134] | 0,92 | −1,27; −1,30; −1,30 | 0,060 |
| 1/256 | 0,132 | 0,084 | 0,367 [0,330; 0,402] | 0,999 | −0,75; −0,75; −0,95 | 0,054 |

1. **ΔF λ = 1/1024'te sıfırdan ayrık.** Sohbette yazdığım "λ = 1/1024'te algı kör, ΔF ≈ 0 olmalı" beklentisi (ön kayıtlı değildi) tutmadı. Sızıntı adayı olarak enerji düzeyi algısı denetlendi: Ein gürültüsü λ ölçekli (`temp_sd = 2·sd/√λ`), dE sayımla, öbür bütün dış duyular ×1/√λ. Bulunan en olası açıklama zamansal tümleme: tek adımlık örnek seyrek, ama bellek ardışık sayımları biriktirerek bilgiyi geri kazanıyor. Bu belleğin modeldeki işlevinin ta kendisi. ΔF 1/1024'ten 1/256'ya artıyor; Ö17'nin yönüyle uyumlu, ama E3 noktası ızgaranın altında kalabilir. λ = 1/1024 yaşanabilir olduğundan R16-2'deki aşağı uzatma koşulunun ilk yarısı sağlandı; ikinci yarısı kalan λ'lara bağlı.
2. **Rekabette bellekli strateji iki λ'da da kaybediyor ve tükeniyor**, standart sınamada belleksizden yüksek olmasına karşın. İşaret tutarlı (6/6 gölet); büyüklük kendisiyle yarışın 10–20 katı. Kayıp ΔF yüksek olan λ'da daha küçük (−1,29'a karşı −0,82).
3. λ = 1/256 serilerinde bellekli grup toplam nüfus doyuma (~500) ulaşana kadar önde ya da başa baş; doyumdan sonra geriliyor. λ = 1/1024'te ilk 200 adımdan sonra geriliyor.
4. `r_1000adim` adı yanıltıcı: ilk 1000 adımın değil, 20 000 adımlık dönemin 1000 adım başına Lenski hızı (tükenen gruba 0,5 düzeltmesi). Tükenme olduğunda ~−0,345'te doyuyor. R16-3'teki kullanımı bu anlamla geçerli; raporda adı açıklanacak.

**Ayrımın iki aday açıklaması (sınanabilir):**
- **A1, yoğunluk:** Standart sınama boş bir gölette 100 klonla yapılıyor (düşük yoğunluk, büyüme hızı). Rekabet taşıma kapasitesine ulaşıyor. Evrimde ilgili uygunluk, yerleşik nüfusun dengede oluşturduğu ortamda istilacının büyüme hızıdır (Metz, Nisbet ve Geritz 1992; Geritz ve ark. 1998). Kalabalıkta tüketim kimyasal alanı zamanca dalgalandırıyor; hızlı–yavaş ortalama farkını ±2000–8000 kazançla kullanan bellekli strateji bu sahte eğimlere duyarlı olabilir.
- **A2, yavru belleği:** Gerçek üremede yavru boş bellekle (h = 0, EMA durumu sıfır) başlıyor. Standart sınamadaki bölünme benzetiminde hücre belleğini koruyor. Bu yüzden ΔF belleğin ısınma bedelini içermiyor ve bellek lehine yanlı. Isınma sırasında hızlı ve yavaş ortalamaların farkı büyük ve sahte.

**Ayrıca:** İki genom da standart sınamada eniyilendi; hiçbiri rekabet için eniyilenmedi. Belleksiz uzay 21 boyutlu, bellekli uzay 88 boyutlu. Bu sonuç "standart sınamanın en iyi bellekli stratejisi standart sınamanın en iyi belleksiz stratejisine yeniliyor" anlamına gelir; "bellek rekabette zararlı" anlamına gelmez.

**Karar (veriden önce, kalan λ'lar görülmeden):**
- Koşu sürüyor; durdurulmuyor. Kalan λ'larda işaretin dönüp dönmediği, ΔF ile r arasındaki ilişkinin tekdüze olup olmadığı belirleyici.
- Aşama C bittikten sonra, aşama D'den önce üç tanı koşusu (λ = 1/256 ve L3'te):
  - **T1 (A2):** Standart sınama, bölünmede hücrenin yinelemeli durumu ve EMA durumu sıfırlanarak (yavru benzetimi) → ΔF_sıfır.
  - **T2 (A1):** Standart sınama, taşıma kapasitesinde (yerleşik belleksiz nüfusun dengesinde) bellekli ve belleksiz istilacının 1000 adımlık büyüme hızı → istila uygunluğu.
  - **T3 (A2):** Rekabet, yavrunun ebeveyn belleğini kopyaladığı biçimde.
  - Öngörü: A2 doğruysa T1'de ΔF düşer ve T3'te rekabet işareti bellek lehine döner. A1 doğruysa T2'de bellekli istilacının üstünlüğü kaybolur, T1 ise ΔF'yi az değiştirir.
- Koşul seçimi ölçütünün (standart sınama ΔF'si, ya da rekabete dayalı bir ölçü) yeniden tartışılması bu tanılardan sonra, aşama D'den ve bütün evrim verisinden önce yapılır. Değişiklik gerekirse Ö17'nin eski hâli korunur ve gerekçesi yazılır.

**Ek (29 Kasım 06:10): zaman ölçekleri, tasarımdan beklenen ve ölçülen (λ = 1/1024 ve 1/256; ilk iki λ'nın genomlarıyla, bulut CPU'sunda, tohum 777).**

| Büyüklük | Koddan beklenen | Ölçülen 1/1024 (bellekli / belleksiz) | Ölçülen 1/256 |
|---|---|---|---|
| Kimyasal sayım aralığı, kaynakta (C = 1): 1/(κ_c·C), κ_c = λ/sd² | 10,2 adım (1/256: 2,6) | ekolojide C ≈ 0,9 → ~11 adım | C ≈ 0,77 / 0,92 → 3,3 / 2,8 adım |
| dE sayım hızı: κ_E·gp; tek başına kaynakta = κ_c | 0,098/adım (1/256: 0,39) | ekolojide 0,034 (kalabalıkta alım düşük) → ~29 adım | 0,094 / 0,137 |
| Bir dE sayımının girdi değeri | tanh(10·1/κ_E) ≈ ±1 (ikili olay) | — | — |
| Enerji düzeyi algısının gürültüsü (sd/√λ; sinyal aralığı 0–1) | 3,2 (1/256: 1,6) | — | — |
| Bellek: 4 sızdıran birim, zaman sabiti 1/τ | başlangıçta ~2 adım; gen −5'e itilirse ~150 adım | 4,7; 16,5; 1,6; 3,8 adım | 4,1; 18,8; 2,1; 3,8 adım |
| En uzun bellek penceresindeki beklenen kimyasal sayım | 0,098·17 ≈ 1,6 | — | 0,39·19 ≈ 7 |
| Kuşak süresi, tek başına kaynakta: 5,5 / (alım − bedel) | ~16 adım | standart sınamada ~28 adım (sağ kalan başına ~107 bölünme / 3000 adım) | — |
| Kuşak süresi, ekolojide (taşıma kapasitesi ~500) | — | 1074 / 447 adım | 672 / 492 adım |
| Ölüm yaşı (üst sınır max_age = 4000; dış ölüm 0) | açlıkla: 4,5 / ~0,034 ≈ 130 adım (gelirsiz) | ekolojide 1022 / 578; standart sınamada ~yarısı ilk adımlarda açlıktan (halka başlangıcı) | 700 / 603 |

Okuma (yorum, öngörü değil):
- λ = 1/1024'te en uzun bellek penceresinde ortalama ~1,6 sayım var. Bellek "çok sayımı biriktirerek ortalama" almıyor; seyrek olayları (~10 adımda bir) bir sonrakine kadar taşıyor. Sayım aralığı (~10 adım) bellek penceresinden (~17 adım) kısa olduğu sürece bu köprü işe yarar. Sohbetteki "biriktirerek geri kazanıyor" ifadesi bu ölçüyle düzeltildi.
- Bu okumaya göre belleğin değeri, sayım aralığı ES'nin ulaşabildiği en uzun bellek penceresini aştığında düşmeli. 1/4096'da aralık ~41 adım, 1/16 384'te ~164 adım. Bu bir beklenti; ızgara aşağı uzatılırsa öngörü olarak ayrıca kayda geçirilecek.
- **A1 için yeni bulgu:** Standart sınamada enerji akışı ekolojidekinin ~15–40 katı (kuşak ~28 adıma karşı 450–1070 adım). Ekolojide bellekli genomun kuşak süresi belleksizinkinin 2,4 katı (1/1024) ve 1,4 katı (1/256). Rekabetteki kayıp bununla uyumlu. 1/256'da bellekli genom kalabalıkta kaynağın merkezinden uzakta kalıyor (C 0,77'ye karşı 0,92).
- A2 için: Standart sınamada sağ kalan bir hücre 3000 adımda ~107 kez bölünüyor ve belleğini koruyor. Gerçek üremede her yavru boş başlıyor.

**Ek 2 (29 Kasım 06:30): bellek ne kadar süre tutuyor? Dürtü yanıtı ve unutma.** Kullanıcının sorusu üzerine: unutma eksik ya da yanlış mı kodlandı? Ölçüm yöntemi: özgün bellekli genoma, dengedeki ağa tek bir sayım verildi ve çıkıştaki fark izlendi (gürültüsüz, numpy).

| λ | Nominal en uzun zaman sabiti | Bir kimyasal sayımın yön çıkışını değiştirdiği süre (\|Δ\| > 1 / > 0,1) | Etkin zaman sabiti | En büyük \|W_out\| |
|---|---|---|---|---|
| 1/1024 | 16,5 adım | 0 / 7 adım | — (kısa) | 2000 |
| 1/256 | 18,8 adım | 224 / 291 adım | ~29 adım | 8000 |

- λ = 1/1024'te bellek beklenenden uzun tutmuyor (~7 adım). Buradaki ΔF kısa olay köprüsüyle açıklanabilir.
- λ = 1/256'da tek bir sayım davranışı ~220 adım kilitliyor; nominal zaman sabitinin ~12 katı. Tutma süresi ≈ etkin zaman sabiti × ln(kazanç × genlik). Yinelemeli bağlar zaman sabitini 18,8'den ~29 adıma uzatıyor (×1,5). Asıl etken ±8000'lik çıkış kazancı (×~8).
- **Kodlama açığı:** Unutma yalnızca deterministik sönüm (h ← (1−τ)h + τ·tanh(·)). İç durumda gürültü yok, hassasiyet float32. Algı λ ile sayım gürültülü, ama bellek hiçbir gürültüye tabi değil. Bu yüzden 1/8000'ine sönmüş bir iz bile çıkışı doyurabiliyor. Tek hücrede iç durum da molekül sayılarıyla tutulur ve gürültülüdür; bu asimetri modelde yok.
- **İkinci açık:** Ağırlık büyüklüğüne sınır ya da bedel yok. ±2000 ve ±8000 değerleri el yazımı başlangıçlardan geliyor (çıkış ağırlığı w/g, g = 0,04 ve 0,01). Evrimde mutasyon sd'si 0,05, başlangıç sd'si 0,5; bu büyüklüklere evrimle ulaşılması pek olası değil. ES'nin rastgele başlangıcıyla fark küçük: 1/1024'te bellekli 0,0952'ye karşı belleksiz 0,0936 (%1,7), 1/256'da 0,103'e karşı 0,095 (%8). El yazımı başlangıçla 1/256'da 0,149 (tam sınama değerleri; bağımsız tohumlarla değil). ΔF'nin büyük kısmı evrimin büyük olasılıkla ulaşamayacağı bir bölgeden geliyor olabilir.
- **Tanı T4 (veriden önce):** λ = 1/1024, 1/256 ve L3'te ΔF yeniden ölçülecek: (a) yalnızca rastgele başlangıçla; (b) ağırlıklar \|θ\| ≤ 10 ile sınırlanarak. Ayrıca her özgün genom için dürtü yanıtı tutma süresi raporlanacak. ΔF bu durumlarda belirgin düşerse koşul seçimi ölçütü ve bellek modeli (iç gürültü) aşama D'den önce yeniden tartışılır.
- **Tutumluluk:** İç duruma gürültü eklemek modele yeni bir yapı eklemektir. Ancak §1'deki kural uyarınca (ön kayıtlı bir öngörünün tutmaması, yeni sınanabilir öngörü, önceden kayıt) eklenebilir. Ağırlık sınırı ise ölçüm aracına ilişkin bir düzeltme. Hangisinin hangi statüde olduğu T4'ten sonra red team'de karara bağlanacak.

### 24.36 Yavrunun iç durumu: model, evrim motoru ve ölçü arasındaki uyumsuzluk; literatür ve kararlar (29 Kasım 08:30 – 1 Aralık 2026, 06:00; evrim verisinden önce; aşama C'nin ilk iki λ'sının rekabet verisi görüldükten sonra)

**Nasıl ortaya çıktı.** Dayanak ağındaki AS-34 için ("model yapısı" ile "simülasyon düzeltmesi" arasında yazılı ölçüt yok) veriye kör altıncı bir Gemini incelemesi hazırlandı (gemini/GEMINI_INCELEME_6.md; üç mesaj, sırayla). Gemini'nin önerdiği ölçüt dört sınıflı: (1) uygulama hatası (yazılı belirtimden sapma, korunum ihlali, yaklaşımdan doğan bilgi sızıntısı), (2) ölçüm aracı düzeltmesi (sınanan sistemin dinamiklerine dokunmaz), (3) idealleştirme düzeltmesi (var olan bir kanalın gerçekdışı idealleştirmesini giderir; yeni bileşen, ikinci görev ya da serbest parametre getirmez), (4) yeni model yapısı (tutumluluk kuralına tabi). Gemini ayrıca tutumluluk kuralının simülasyon gerçekçiliği kararlarına uygulanmasını bir kapsam kayması saydı (kuram katmanında tutumluluk, simülasyon katmanında deneysel yalıtım / model amacı; Grimm ve Railsback). İkinci mesajda "yavrunun belleği" durumunu, D kuralındaki "öğrenilen durum"un h'yi mi Wl'yi mi kapsadığı netleşmeden belirsiz bıraktı. Bunun üzerine kod denetlendi. Ölçütün kabulü ve üçüncü mesaj ayrıca kayda geçecek; AS-34 açık.

**Bulgu (kod; değişiklik yok).** o6_jax_e.py sürüm 10 (`feddeaec49eec69c`), `step`, üreme bölümü: yavruda `Wl = Gc[W_in]` (mutasyonlu genomdan; ebeveynin öğrenilmiş Wl'si değil), `h = 0`, `wp = 0`, `pe_f = pe_s = pred_prev = 0`. Kademe 1 motoru o6_jax.py (kilitli) aynı satırları taşıyor. Standart sınamadaki bölünme benzetiminde (R11-1) bütün durumlar korunuyor. Böylece üç ayrı varsayım var: model (zeka_modeli.md §5.2, "D kuralına not": öğrenen ve üreyen birim aynıysa öğrenilen durum varsayılan olarak yavruya geçer), evrim motoru (silinir), ölçü (tamamen ve gürültüsüz korunur). D notu, proje bilgisindeki 27 Kasım tarihli zeka_modeli.md'de var; yani §24.35'teki rekabet verisinden önce yazılıydı.

**Literatür (1 Aralık).**
- Bölünmede moleküller iki yavru arasında rastlantısal paylaştırılır; derişim ortalamada korunur, paylaştırma hatası bağlı süreçlerde kalıcı dalgalanma yaratır (Huh ve Paulsson 2011, Nature Genetics; Huh ve Paulsson 2011, PNAS).
- Mayada iki durumlu bir GAL anahtarında kardeş hücreler bölündükten kuşaklar sonra bile eşzamanlı geçiş yapıyor; aktarılan bileşenlerin etkisi birkaç kuşakta sönüyor (Kaufmann ve ark. 2007, PLoS Biology).
- E. coli'de kararlı lac proteinlerinin aktarılması, dalgalanan karbon kaynaklarında gecikme evresini kısaltan bir "fenotip belleği" sağlıyor; ayrıca kuşaktan kısa dalgalanmalarda histerezisli bir yanıt belleği var (Lambert ve Kussell 2014, PLoS Genetics). Klasik başlangıç: Novick ve Weiner 1957, PNAS (uyarılmış durumun korunması; içerik bilgiden).
- Mayada galaktoz belleği yedi kuşak kadar sürüyor (Genetics 206:1895, 2017; yazarlar doğrulanacak); mekanizması kromatin değil, yavrulara sitoplazmayla geçen Gal1 (Zacharioudakis ve ark. 2007, Current Biology).
- Davranış düzeyi, bizim canlımıza en yakın örnek: klonal E. coli bireylerinin koş-yuvarlan davranışındaki genetik olmayan farklar ömür boyu sürüyor (Spudich ve Koshland 1976, Nature) ve kuşaklar boyunca aktarılıyor (Pleška ve ark. 2021, PNAS).
- Okuma: Hızlı bileşenler de bölünmede sıfırlanmıyor, paylaştırılıyor; kalıcılıklarını kendi yıkım süreleri sınırlıyor. Yavaş, deneyimle yazılan bileşenler birkaç kuşak taşınıyor ve uyum değeri taşıyor.

**Model belgesinde düzeltme (1 Aralık; kullanıcının isteğiyle).** zeka_modeli.md §5.2 "Hücrenin hafıza katmanları" tablosunun son sütunu ("Kalıtsal mı" → "Bölünmede") ve "D kuralına not" düzeltildi; önceki hâl tablonun altındaki değişiklik notunda korunuyor. "Protein durumları: kalıtsal değil" mekanizma olarak yanlıştı. Yeni bir yapı değil, var olan bir satırın literatüre göre düzeltilmesi; modelin öngörülerini değiştirmiyor. §6 kanıt haritasının D satırına ve §12'ye kaynaklar, §9'daki Kademe 1 sonucunun altına sınırlılık eki (karar 4) eklendi.

**Sınıflama (Gemini'nin ölçütüyle; ölçüt henüz kabul edilmedi, sınıflar öneri):**
- Wl'nin yavruya aktarılmaması: Sınıf 1. Yazılı belirtimden (D notu; §5.2'de düzenleyici ağ ve epigenetik katmanlar aktarılır) sapma.
- wp'nin (B modülünün öğrenilmiş tahmin ağırlıkları) aktarılmaması: aynı gerekçeyle Sınıf 1.
- h'nin yavruda sıfırlanması: Sınıf 3. h hızlı katmana karşılık geliyor; model onu "öğrenilen durum" saymıyor, ama literatür bu durumun paylaştırıldığını gösteriyor. Sıfırlama bir idealleştirme.
- Bölünme benzetiminde durumun gürültüsüz %100 korunması: Sınıf 3 (paylaştırma gürültüsü yok).

**Veri sonrası damgası.** Bu karar §24.35'ten sonra veriliyor ve oradaki A2 açıklaması (yavrunun boş belleği bellekli stratejiyi rekabette zayıflatıyor) değişikliğin yönünde. Gerekçe veriden bağımsız: D notu ve §5.2 tablosu veriden önce yazılıydı; literatür ayrıca. Ö17'nin sınandığı evrim verisi görülmedi; 1b için ön kayıt henüz yapılmadı. Usul (Gemini incelemesi 6, madde 6): değişiklik öncesi ve sonrası birlikte raporlanır.

**Kararlar (kullanıcı, 1 Aralık 05:37: "tablodaki durum uygun görünüyor"; "kararları gerekçeleriyle güncelleyelim"):**
1. Model tablosu ve D notu düzeltildi (yukarıda).
2. D notu Wl'yi ve wp'yi kapsar. Mevcut evrim motoru bu noktada modelden sapıyor.
3. o6_jax_e.py sürüm 11'de yavru durumu seçeneği eklenecek; varsayılanı kapalı (sürüm 10 ile birebir). Kod, sınama ve red team'den sonra; bu kayıt kod değildir.
4. Kademe 1 raporuna sınırlılık: öğrenilen ağırlık değişimleri soya geçmiyordu. Plastisitenin ve B'nin değeri bu varsayım altında, yalnızca birey içi değer ve Baldwin yolu açıkken ölçüldü. Kademe 1 kodu ve sonuçları değişmez.
5. T3'ün yeri değişti: yalnızca A2'nin tanısı değil, modele uygun varsayılanın rekabette sınanması. T1 (bölünmede sıfırlama) karşıolgusal bir tanı olarak kalır; ekolojinin benzetimi değildir (AS-35).

**Açık (karar bekliyor; evrim verisinden ve ön kayıttan önce verilecek):**
- 1b evriminde birincil biçim: sürüm 11 (aktarım açık) mı, sürüm 10 mu. Öneri: sürüm 11 birincil (model ve literatürle uyumlu), sürüm 10 duyarlılık analizi; gerekçe ön kayıtta. Gemini'nin ikinci mesajdaki "ön kayıtlı biçim birincil kalsın" önerisi yanlış bir öncüle dayanıyordu (1b için ön kayıt yok); düzeltme üçüncü mesajla iletildi ya da iletilecek.
- Paylaştırma gürültüsü: 'kopya' mı 'paylas' mı. 'paylas' ise sayım ölçeği κ_h. İç durum gürültüsüyle (AS-13) tek bir kalibrasyon kuralı önerisi: iki gürültü de aynı molekül sayısı varsayımından türer.
- L3 rekabet ön koşulu ve §24.35'teki rekabet bulgusu sürüm 11 ile yeniden koşulacak mı (birincil biçime bağlı).

**Sürüm 11 tasarım taslağı (red team'e girdi; kod değil):**
- Parametre `yavru_durum`: None (sürüm 10 ile birebir), 'kopya', 'paylas'.
- 'kopya': yavru ebeveynin h, wp, pe_f, pe_s, pred_prev ve z_prev değerlerini alır. Wl_yavru = Wl_ebeveyn + (W_in(Gc) − W_in(G_ebeveyn)): öğrenilen değişim aktarılır, genomdaki mutasyon da eklenir; ±5 kırpma korunur. dE_prev ve gp 0 kalır (yavrunun kendi geçmiş adımı yok).
- 'paylas': bölünmede iki hücreye bağımsız paylaştırma gürültüsü, ör. x' = x·2B/n, B ~ Bin(n, 1/2), n = κ_h·|x| (büyük n'de Gauss yaklaşımı). Aynı gürültü bölünme benzetiminde ebeveynin durumuna da uygulanır; ölçü ile evrim tutarlı kalır.
- Red team soruları: h ∈ (−1, 1) işaretli; derişim gibi paylaştırılabilir mi, yoksa iki havuzun farkı olarak mı modellenmeli? Wl için paylaştırma gürültüsü gerekir mi? Sınamalar: None iken birebir; 'kopya'da yavru durumu = ebeveyn durumu; tuz ve enerji korunumu değişmez.

**Etkiler:**
- Aşama C'nin ΔF'si (standart sınama) 'kopya' altında değişmez, çünkü bölünme benzetimi durumu zaten koruyor. 'paylas' seçilirse benzetime gürültü eklenir ve ΔF yeniden ölçülmeli.
- Rekabet (OLC-15), L3 ön koşulu ve evrim birincil biçime bağlı.
- Dayanak ağı: N-001 ve N-002 (dayanak_agi_notlar.md).

### 24.37 Değişiklik sınıflama ölçütü (AS-34) kilitlendi; AS-28, A1, B ve D sınıflandı (1 Aralık 2026; aşama C'nin kalan λ'larının çıktılarına bakılmadan)

**Dayanak.** Gemini incelemesi 6 (üç mesaj; yanıtlar `gemini/GEMINI_INCELEME_6_yanit.md`). Gemini veriye kördü. Mesaj 1'de dört sınıflı bir ölçüt önerdi, Mesaj 2'de bunu A1, A2, B, C ve D durumlarına uyguladı, Mesaj 3'te projenin dört koşullu ikili ölçütüyle (sonuçları görülmeden yazılmıştı) birleştirdi. Aşağıda A ve B bölümleri bu birleşik ölçütü, Gemini'nin Mesaj 2'nin sonunda önerdiği parametre şerhiyle birlikte, anlamını değiştirmeden aktarır. C bölümü, 1 Aralık oturumunda önerilen üç eki içerir. Bu ekler §24.36'da metin olarak yazılı değildir; §24.36'daki "Veri sonrası damgası" paragrafı yalnızca usullerine örnek oluşturur.

**Kilit kuralı.** Ölçüt bu bölümle kilitlenir. Ancak kendi red team incelemesi ve yeni bir kayıtla değişir; bir durumu sınıflarken uyarlanmaz. Bir durum ölçüte sığmıyorsa bu ayrıca ve açıkça yazılır (Gemini'nin Mesaj 2'deki uygulama kuralı).

**Bilgi durumu (usul güvencesi için).** Bu bölümü yazan oturum §24.35'i (ilk iki λ'nın ΔF'si ve M_zaman'ı, rekabet işareti, Ek 1 ve Ek 2) ve dayanak ağını gördü. Aşama C'nin kalan λ'larının çıktılarına (ΔF, rekabet, L3 ön koşulu) bakılmadı. Evrim verisi yok. Gemini'nin A1, B ve D sınıflamaları kördür. Bu bölümdeki AS-28 sınıflaması kör değildir. Ayrıca D'nin h parçası için bu bölüm kör hakemin (Gemini, Mesaj 3) kararını kullanır, kendi kararını koymaz.

**Bu proje için terimler.** *Pilot (ara sonuç) verisi:* aşama C'nin çıktıları (ΔF, ΔF_özgün, M ölçüleri, rekabet). Bunlar koşul seçimi içindir; Ö17'yi sınamaz. *Nihai veri:* evrim koşularının (aşama E) çıktıları; Ö17 bunlarla sınanır. *Kör hakem:* ilgili sonuçları görmemiş bağımsız bir inceleyici (şimdiye kadar Gemini, veriye kör pakette).

---

#### A. Epistemik sınıflama

Koşullar şu sırayla uygulanır: **1 → 2 → 4 → 3**. İlk sağlanan koşul sınıfı belirler.

**Sınıf 1 — Uygulama hatası (doğrulama).** Değişiklik, model ya da simülasyon belgelerinde önceden yazılı bir matematiksel ya da kavramsal belirtimden sapan kodu, bir fiziksel korunum ihlalini ya da sayısal yaklaşımın amaçlanmayan bilgi sızıntısını giderir. (Zaman şerhi: C bölümü, Ek 1.)

**Sınıf 2 — Ölçüm aracı düzeltmesi.** Değişiklik evrim motorunun, canlının ve ortamın dinamiklerine hiç dokunmaz. Yalnızca gözlem, değerlendirme ya da standart sınama düzeneğindeki bir yapay etkiyi (artifact) ya da tutarsızlığı giderir.
- *Parametre şerhi:* Ölçüm aracı düzeltmesi yeni bir ayar parametresi getiriyorsa (ör. bir sınır c), bu parametre veriden bağımsız bir kuralla sabitlenir. İlgili ara sonuçlar görüldükten sonra ekleniyorsa duyarlılık analizi zorunludur.

**Sınıf 4 — Modele yeni yapı (Sınıf 3'ten önce elenir).** Değişiklik aşağıdakilerden en az birini yapar:
- (a) Kuramın kurallarına ya da canlının işlevsel kapasitelerine yeni bir bileşen ekler (yeni bir bellek türü, duyu ya da eylem kanalı, bedel ya da ödül mekanizması).
- (b) Ortama, sınanan öngörünün sorusundan bağımsız ikinci bir seçilim görevi ekler (deneysel yalıtımın ihlali).
- (c) Kuramdan, fiziksel sabitlerden ya da veriden bağımsız bir kalibrasyon kuralından türetilemeyen yeni bir serbest parametre getirir.

**Sınıf 3 — İdealleştirme düzeltmesi (pozitif koşul; artık sınıf değil).** 1, 2 ve 4'ü sağlamayan değişiklik, sistemde zaten var olan bir kanalın ya da mekanizmanın gerçekdışı bir fiziksel ya da sayısal idealleştirmesini (ör. gürültüsüz aktarım, sonsuz hassasiyet) giderir. Bunu belgede tanımlı bir kalibrasyon ya da ölçekleme kuralıyla yapar.

**Varsayılan kural.** Dört sınıftan birine açıkça girmeyen her değişiklik Sınıf 4 sayılır. Belirsizlik sürüyorsa önce kör hakeme gider.

#### B. Usul ve zamanlama (sınıftan ayrı uygulanır)

- **Sınıf 1:** Her zaman düzeltilir, değişiklik günlüğüne işlenir (zamanlama: C, Ek 2).
- **Sınıf 4:** Tutumluluk kuralının üç şartına tabidir: ön kayıtlı bir öngörü tutmamış olmalı, ekleme yeni ve sınanabilir bir öngörü getirmeli, ekleme sınamadan önce kayda geçmeli.
- **Sınıf 2 ve Sınıf 3:**
  - *İlgili veri görülmeden önce:* red team incelemesi ve gerekçeli kayıtla uygulanır.
  - *Pilot ya da ara sonuçlar görüldükten sonra (ön kayıttan önce):* "pilot sonrası karar" diye damgalanır. Değişiklik sınanan bağımsız değişkenle (λ) doğrudan etkileşiyorsa ya da yeni bir kalibrasyon ya da sınır parametresi içeriyorsa, eski ve yeni biçim en azından ΔF düzeyinde birlikte raporlanır. Koşul seçimi iki biçimde farklı çıkarsa, evrim düzeyinde ikinci biçim yalnızca farkın olduğu kritik koşullarda koşulur.
  - *Nihai veri (evrim) görüldükten sonra:* "veri sonrası karar" diye damgalanır. Ön kayıtlı biçim birincil analiz olarak kalır; yeni biçim yalnızca duyarlılık analizidir.
- **Belirsiz durum:** Önce kör hakeme gider. Hakem de sınıf belirleyemezse iki biçim veriden önce kaydedilir: biri birincil, öbürü sağlamlık analizi olarak etiketlenir. İki biçim çelişirse sonuç "bu tasarım seçimine duyarlı" diye raporlanır.

#### C. Ekler (1 Aralık oturumunda önerildi; bu bölümle kilitlenir)

> Not: Eklerin ifadeleri, kullanıcının verdiği ek adlarından yazıldı. §24.36 sonradan okundu ve eklerle çelişen bir şey bulunmadı: §24.36'daki zaman denetimi ("D notu 27 Kasım kopyasında var") Ek 1'in, oradaki "değişiklik öncesi ve sonrası birlikte raporlanır" usulü ise Ek 2 (c) ile Ek 3'ün bir uygulamasıdır.

**Ek 1 — Sınıf 1 zaman şerhi.** Sınıf 1'in dayandığı "önceden yazılı belirtim", değişikliğe yol açan bulgudan ve değişikliğin etkileyeceği verinin görülmesinden **önce** yazılmış olmalıdır. Kayıtta belirtimin yeri (belge ve bölüm) ve tarihi gösterilir. Belirtim ilgili veri görüldükten sonra yazılmış ya da değiştirilmişse, o belirtime dayanarak Sınıf 1 denemez; değişiklik 2, 4 ve 3. koşullardan geçer. Gerekçe: veri görüldükten sonra belirtimi değiştirip sapmayı "hata" saymak, Sınıf 1'in usul güvencelerinden muaf tutulmasını sonuca göre kullanmak olur.

**Ek 2 — Veri sonrası Sınıf 1 usulü.** Bir Sınıf 1 hatası, ilgili pilot ya da nihai veri görüldükten sonra bulunursa:
- (a) Hata yine düzeltilir ve birincil biçim düzeltilmiş biçim olur. Hatalı kod belirtimi uygulamadığı için "ön kayıtlı biçim" sayılmaz.
- (b) Kayıt "veri sonrası bulundu" diye damgalanır; bulgunun tarihi ve hangi veriden sonra bulunduğu yazılır.
- (c) Hatalı biçimle elde edilmiş sonuçlar silinmez; düzeltilmiş sonuçlarla birlikte raporlanır.
- (d) Düzeltmeden önce, hatanın bulunduğu kod bölgesinin tamamı aynı belirtime göre denetlenir; yalnızca istenmeyen sonuç üreten yer değil. Böylece hata arayışı sonucun yönünden bağımsız olur.
- (e) Hatanın belirtimden sapma olduğu, mümkünse kör hakemce doğrulanır.

**Ek 3 — D kuralına dokunan değişikliklerde rekabet düzeyinde çift raporlama.** Üremeyi ya da kalıtımı (D kuralını) etkileyen bir değişiklik pilot sonrası yapılırsa, B'deki "en azından ΔF düzeyinde" çift raporlama yetmez. Eski ve yeni biçim, rekabet düzeninde de (OLC-15; her λ'da, aynı tohumlarla, kendisiyle yarış dahil) birlikte raporlanır. Gerekçe: standart sınamada yavru yoktur; ΔF bu tür değişikliklere ya hiç duyarlı değildir ya da yalnızca bölünme benzetimi üzerinden duyarlıdır. Etkinin görüldüğü yer üremeli düzendir (§24.35'teki ters işaret de orada görüldü).

---

#### D. Sınıflamalar

| Durum | Sınıf | Belirleyici koşul | Zaman damgası | Çift raporlama | Gemini'nin kör sınıflaması |
|---|---|---|---|---|---|
| AS-28 (rekabet ön koşulunda pencere eşleştirme) | 2 | 2 (karar aracı; dinamiğe dokunmuyor) | Bulgu ara gözlemden sonra; ilgili veri (L3 rekabeti) görülmeden kilitlenir | Evet (maliyetsiz) | Sınıflamadı |
| A1 (iç duruma λ'ya bağlı gürültü) | 3 (koşullu) | 3; 4(c)'den kalibrasyon kuralıyla çıkıyor | Pilot sonrası | Evet, ΔF düzeyinde bütün ızgarada | Sınıf 3 (aynı) |
| A2 (iç duruma bağımsız parametreyle gürültü) | 4 | 4(c) | — | — | Sınıf 4 (aynı; kayıt için) |
| B (ΔF ölçümünde ağırlık sınırı) | 2 | 2 + parametre şerhi | Pilot sonrası | Evet, ΔF düzeyinde | Sınıf 2 (aynı) |
| C (ağırlık ya da bellek bedeli) | 4 | 4(a), 4(c) | — | — | Sınıf 4 (aynı; kayıt için) |
| D-Wl, wp (öğrenilen ağırlıklar yavruya aktarılmıyor) | 1 | 1; Ek 1'den geçiyor | Veri sonrası bulundu (Ek 2) | Ek 2 (c) | Sınıf 1 (aynı) |
| D-h (yavru h = 0 ile başlıyor) | 3, biçime bağlı; kör hakem kararı | 1 değil (Ek 1); 3 ya da 4(c) biçime göre | Pilot sonrası, sonuca bitişik | Ek 3: ΔF ve rekabet düzeyinde zorunlu | Sınıf 3 |
| D-benzetim (bölünme benzetiminde durum %100 korunuyor) | 2 | 2 | Seçilen motor kuralına bağlı | D-h ile birlikte | Sınıf 2 (aynı) |

**AS-28 — Rekabet ön koşulunda pencere uyuşmazlığı.**
- *Sorun (dayanak ağı, AS-28):* R16-3, bellekli–belleksiz yarışının değerini kısa bir pencerede (r_tukenme_oncesi; tükenmeden önceki son gözlem) ölçüyor. Bunu, 20 000 adımlık pencerede ölçülen kendisiyle yarış |r_1000adim| değerleriyle karşılaştırıyor. Sürüklenmeden gelen hız kısa pencerede daha büyük olduğu için eşik, kısa penceredeki sürüklenmeyi hafife alıyor.
- *Düzeltme:* Kendisiyle yarışın r'si, aynı tohumun bellekli–belleksiz yarışındaki r_tukenme_oncesi'nin ölçüldüğü t* anında ve aynı formülle hesaplanır (`_r(nA, nB, n0, t*)`). Eşik, üç tohumdaki |r_kendi(t*)| değerlerinin en büyüğüdür. Tükenme yoksa iki taraf da r_1000adim kullanır (pencereler zaten aynı). Gözlem takvimi iki yarışta aynı olduğu için t* her zaman kendisiyle yarışta da bir gözlem anıdır. Yeni koşu gerekmez; yeni serbest parametre yoktur (t* veriden mekanik olarak alınır).
- *Sınıf 2:* Değişiklik bir karar aracını değiştiriyor; motora, canlıya ve ortama dokunmuyor. Sınıf 1 değil, çünkü R16-3 yazıldığı gibi uygulanmış; sorun kuralın kendisinde, uygulamasında değil. Sınıf 4'ün hiçbir şıkkı yok.
- *Zamanlama:* Sorun, ilk iki λ'nın rekabet çıktıları görüldükten sonra, dayanak ağı denetiminde (29 Kasım) bulundu. Ön koşulun uygulandığı veri ise yalnızca L3'tür ve henüz görülmedi. Bu yüzden kural, **L3 rekabet çıktısı açılmadan** kilitlenir. Eski kural (R16-3) ve yeni kural aynı veriyle maliyetsiz hesaplandığı için ikisi birlikte raporlanır. Birincil: yeni kural.
- *Kör değil:* Bu sınıflamayı ara gözlemi görmüş bir oturum yaptı. Sınıf 2 olduğu ve iki kural birlikte raporlandığı için risk düşük. İstenirse bir sonraki Gemini paketinde kör olarak doğrulatılır.

**A1 — İç duruma λ'ya bağlı gürültü.**
- *1 değil:* λ ilkesi (§24.24) "ölçüm aygıtının hassasiyeti" olarak duyular için yazıldı. h bir duyu değil; h'nin gürültülü olması gerektiğini söyleyen önceden yazılı bir belirtim yok.
- *2 değil:* Canlının dinamiğini değiştiriyor.
- *4 değil (koşullu):* (a) Yeni bir bileşen yok: h ve gürültü kavramı zaten var; gürültü yeni bir bellek türü değil. (b) İkinci görev yok. (c) Parametre, var olan kalibrasyon şablonundan türetilirse (§24.24: "λ = 1'de, kaynakta, göreli gürültü dış duyununkine eşit") serbest değil.
- *3:* Var olan bir kanalın (h) sonsuz hassasiyet idealleştirmesini, belgede tanımlı bir kalibrasyon kuralıyla gideriyor.
- *Koşul:* A1'in Sınıf 3 sayılması, kalibrasyon kuralının **tam matematiksel biçimiyle**, h gürültülü bir ölçüm yapılmadan önce yazılmasına bağlıdır. Kural λ'dan başka bir serbest sayı gerektirirse (ör. h'nin "molekül sayısı" ölçeği), o sayı da kuraldan türemeli. Türemiyorsa değişiklik 4(c)'ye, yani A2'ye düşer.
- *Bağlantı:* Aynı kural, D-h'nin binom paylaştırma biçimindeki κ_h için de kullanılırsa (N-002'deki öneri), A1 ile D-h tek bir parametresiz kurala bağlanır. Ayrı kurallar iki ayrı ayar derecesi demektir.
- *Usul:* Pilot sonrası karar (§24.35 Ek 2, ilk iki λ'nın ΔF'si görüldükten sonra yazıldı). λ ile doğrudan etkileştiği için iki biçim (gürültüsüz ve gürültülü h) ΔF düzeyinde bütün ızgarada ölçülür. Hesap: aşama C'nin bütün ızgarada yeniden koşulması (§24.35'teki hızla λ başına ~2,5 saat, L4).
- *Birincil biçim: onay bekliyor.* Gemini (Mesaj 3, ön kayıt olmadığı düzeltildikten sonra) gürültülü h'nin birincil olabileceğini yazdı. Öneri: kural yazılır ve red team'den geçerse A1 birincil, gürültüsüz h sağlamlık analizi olur. Gerekçe: AS-13 "Kritik" ve asimetri, λ'nın tanımından geliyor.

**B — ΔF ölçümünde ağırlık sınırı |θ| ≤ c.**
- *2:* Yalnızca ES'in arama uzayını sınırlıyor; evrim motoru, canlı ve ortam değişmiyor.
- *Parametre şerhi:* c, veriden bağımsız bir kuralla sabitlenmeli. Kuralda yalnızca evrim motorunun parametreleri (başlangıç sd 0,5, mutasyon sd 0,05) ve evrim koşusunun önceden kayıtlı uzunluğu kullanılabilir. ΔF, M_zaman ve rekabet çıktıları kullanılamaz. Kuşak sayısı kestirimi için §24.35 Ek 1'deki ekolojik kuşak süresi kullanılırsa bu açıkça yazılır (bir ortam ölçüsü; Ö17'nin sonucu değil).
- *Kapsam:* Sınır iki aileye ve bütün aranan genlere (zaman sabitleri ve eğilimler dahil) aynı uygulanır (AS-37). El yazımı başlangıçlar (|W_out| 8000'e kadar) sınırın dışında kalıyor. Sınıra kırpılmaları mı, yoksa el yazımı ızgarasının sınıra göre yeniden kurulması mı gerektiği bir tasarım sorusu; c kuralıyla birlikte karara bağlanır.
- *Usul:* Pilot sonrası karar (§24.35 Ek 2'den sonra). Duyarlılık analizi zorunlu: sınırsız ve sınırlı ES, ΔF düzeyinde birlikte.
- *ΔF'nin tanımı (Gemini'nin ek sorusu):* B'nin birincil olup olmayacağı, ΔF'nin neyi ölçtüğüne bağlı: (i) ağın kodlayabileceği en iyi bellekli strateji mi, (ii) evrimin bu ortamda erişebileceği bellekli strateji mi? Bu seçim modele yeni yapı değil, Ö17'nin işlemselleştirmesidir: Sınıf 2, pilot sonrası karar. Ö17'nin metni ("eniyileyiciyle bulunan en iyisi") arama uzayını belirtmediği için iki tanımla da uyumlu.
- *Birincil biçim: onay bekliyor.* Gemini (ii)'yi Ö17 ile daha uyumlu buldu. Öneri: (ii) seçilirse sınırlı ES birincil, sınırsız ES duyarlılık analizi olur. KAR-14'teki T4(b) (|θ| ≤ 10) bu kararın tanı biçimiydi; c kuralı yazılınca T4(b)'nin 10'u ya bu kurala bağlanır ya da yalnızca tanı olarak kalır.

**D — Yavru durumu (üç parça).**

*D-Wl, wp (öğrenilen girdi ağırlıkları ve B modülü tahmin ağırlıkları yavruya aktarılmıyor): Sınıf 1.*
- Belirtim: zeka_modeli.md §1.1 D kuralı ("Öğrenen ve üreyen birim aynıysa öğrenilen durum da aktarılır") ve §5.2 "D kuralına not". Wl'nin plastik değişimi ve wp, doğrudan öğrenilen durumdur.
- **Ek 1 denetimi:** Proje bilgisindeki zeka_modeli.md kopyası (yükleme 27 Kasım 05:15) bu iki metni içeriyor. Yani belirtim §24.35'ten (29 Kasım 05:45) önce yazılmış. Şerhten geçiyor.
- **Ek 2:** Sapma 29 Kasım 08:35'te (N-001), §24.35'ten sonra bulundu: "veri sonrası bulundu" damgası. Düzeltilmiş biçim (aktarım) birincil olur. Eski biçimle elde edilen sonuçlar (Kademe 1; §24.36 karar 4'teki sınırlılık) korunur.
- **Etki kapsamı:** Aşama C'de eta = 0 ve kB = 0, rekabette mut_sd = 0. Bu yüzden yavrunun genomdan aldığı Wl, ebeveyninkiyle aynıdır ve wp davranışa girmez. Tek istisna, |W_in| > 5 geni olan bir genomda yavrunun ilk adımıdır; ardından ±5 kırpması iki tarafı eşitler. Bu çıkarım dayanak ağındaki satır tanımlarından yapıldı, kodla doğrulanmadı. Sonuç: düzeltme mevcut ΔF ve rekabet verisini (pratikte) değiştirmez; evrimi (aşama E) etkiler. Bu yüzden sonuca bitişik bir düzeltme değil.

*D-h (yavru h = 0 ile başlıyor): 1 değil; sınıf biçime bağlı; kör hakemin kararı Sınıf 3.*
- **Ek 1 denetimi:** §24.35'ten önce yazılı belirtim, h'nin aktarılmasını söylemiyordu. 27 Kasım kopyasındaki §5.2 tablosunda protein durumları (saniye–dakika) "kalıtsal: hayır" olarak geçiyordu. h'nin hızlı katmana karşılık geldiği eşlemesi de (N-001) §24.35'ten sonra yazıldı. h'nin bölünmede sıfırlanmadığını ve paylaştırıldığını söyleyen düzeltme (§24.36; Huh ve Paulsson 2011, Lambert ve Kussell 2014, Kaufmann ve ark. 2007, Pleška ve ark. 2021) 1 Aralık'ta, ara gözlemden sonra geldi. Bu yüzden D-h Sınıf 1 sayılamaz.
- *Biçime göre sınıf:* (i) **Kopyalama** (yavrunun h'si ebeveyninkine eşit; derişimin korunduğu, paylaştırma gürültüsünün sıfır olduğu sınır): parametre yok; sıfırlama idealleştirmesini kaldırır → Sınıf 3. (ii) **Binom paylaştırma**, κ_h A1'in kuralıyla belirlenirse → Sınıf 3; κ_h bağımsız bir sayıysa → 4(c), Sınıf 4.
- *§24.36 ile uyum:* §24.36 da h'nin sıfırlanmasını Sınıf 3 önermişti; Wl ve wp için Sınıf 1 önerisi de aynı. Birincil biçim önerisi (sürüm 11, aktarım açık; sürüm 10 duyarlılık analizi) ve 'kopya'/'paylas' ile κ_h soruları §24.36'nın "Açık" listesiyle aynıdır. §24.36'nın "Etkiler" maddesine göre 'kopya' altında aşama C'nin ΔF'si değişmez (benzetim durumu zaten koruyor); 'paylas' seçilirse ΔF yeniden ölçülür.
- *Sonuca bitişiklik:* §24.35'teki A2 açıklaması tam bu değişikliğe dayanıyor (yavrunun boş belleği, rekabetteki ters işaretin aday nedeni). Bu, ölçütün en ağır usul durumu. Bu bölüm sınıfı kendisi koymuyor, kör hakemin (Gemini, Mesaj 3; literatür bilgisiyle, ΔF ve rekabet sonuçlarını görmeden) Sınıf 3 kararını kullanıyor.
- *Usul (Ek 3, zorunlu):* İki biçim (h = 0 ve aktarım) hem ΔF düzeyinde (bölünme benzetimi seçilen kurala uydurularak) hem de **rekabet düzeyinde**, her λ'da ve aynı tohumlarla birlikte raporlanır. KAR-13'teki T3 (kopyalamalı rekabet), kopyalama biçimi için bu çift raporlamanın rekabet yarısıdır. Evrim düzeyinde ikinci biçim, rekabet işaretinin iki biçimde farklı çıktığı λ'larda koşulur.
- *Birincil biçim: onay bekliyor.* İki seçenek var. **Aktarım birincil:** model (düzeltilmiş D notu), literatür ve kör hakemin Sınıf 3 kararı bunu destekliyor. Ama düzeltme ara gözlemden sonra yapıldı; usul riski, Ek 3'ün zorunlu çift raporlamasıyla sınırlanıyor. **h = 0 birincil:** durumu korur. Ama artık belgelenmiş bir model sapmasını birincil analizde bırakır. Öneri: aktarım birincil. Kopyalama mı, binom paylaştırma mı sorusu A1 kararına bağlanır: A1 kabul edilirse aynı κ_h ile paylaştırma, edilmezse kopyalama.

*D-benzetim (standart sınamanın bölünme benzetiminde durum %100 korunuyor): Sınıf 2.* **§24.36'dan fark:** §24.36, ölçüt kabul edilmeden önce, bu parçayı Sınıf 3 olarak önermişti (paylaştırma gürültüsü yok). Kilitli ölçütte koşullar 1 → 2 → 4 → 3 sırasıyla uygulanır. Benzetim standart sınamanın, yani ölçüm aracının bir parçasıdır ve evrim motoruna dokunmaz; bu yüzden 2. koşul önce sağlanır ve sınıf 2'dir. Gemini'nin kör sınıflaması da 2'dir. Usule etkisi küçük: iki sınıf da pilot sonrası damgayı ve çift raporlamayı gerektirir. Benzetim, evrim motorunda seçilen kurala birebir uydurulur. Kopyalama seçilirse benzetim zaten uyumlu: kalan hücre ebeveyndir ve durumunu korur. Binom paylaştırma seçilirse ebeveyne de paylaştırma gürültüsü uygulanır. h = 0 kalırsa benzetim değişmez; CAN-19 (a)'daki nüfus düzeyi fark (gerçek nüfusta yavruların boş başlaması) sınırlılık olarak kalır. Wl için benzetim zaten D-Wl düzeltmesiyle uyumlu.

#### E. Geriye dönük tutarlılık

Gemini'nin Mesaj 2'deki geriye dönük değerlendirmesi (sıcaklığa bağlı hızlar: doğru karar, gerekçe deneysel yalıtım; R6-9: Sınıf 3; R6-6 gerekçesi yanlış, R12-2: Sınıf 1; sıcaklık algısının λ ile ölçeklenmesi: Sınıf 3; R11-1: Sınıf 2) Ek 1–3 ile değişmez. R12-2'nin Sınıf 1'i, bir belge belirtimine değil, tanımdaki "amaçlanmayan bilgi sızıntısı" şıkkına dayanıyor; zaman şerhi uygulanmaz.

#### F. Kayıt durumu ve sıradaki adımlar

- **Kilitlendi:** A, B ve C bölümleri (ölçüt ve ekler). AS-34'ün kapanmaya adaylığı denetmene bildirildi (N-003).
- **Sınıflandı:** AS-28 (2), A1 (3, koşullu), B (2), D-Wl/wp (1), D-h (kör hakem: 3; biçime bağlı), D-benzetim (2). A2 ve C (4) kayıt için.
- **Onay bekleyen kararlar:** (1) A1'in birincil olması; (2) ΔF tanımı (ii) ve B'nin birincil olması; (3) D-h için aktarımın birincil olması ve biçimi; (4) AS-28'in yeni kuralının birincil olması.
- **Uygulamadan önce yazılacaklar (red team ile):** A1'in ve κ_h'nin kalibrasyon kuralı (tam biçim); c kuralı ve el yazımı başlangıçların sınırla ilişkisi; AS-28 kuralının kodu (rekabet analizinde t* eşleştirmesi; L3 çıktısı açılmadan); motor sürüm 11 (D-Wl/wp aktarımı; D-h seçilen biçim; benzetimin uydurulması).
- **Tutumluluk kuralının kapsamı:** Gemini'nin "kuram katmanı için tutumluluk, simülasyon katmanı için deneysel yalıtım" ayrımı, ölçüte 4(b) olarak girdi. Proje talimatlarındaki tutumluluk kuralının metni değişmedi; talimat değişikliği kullanıcının kararı.
- **Aşama kapısı notu:** A1 AS-13'e (Kritik), B AS-20'ye (Kritik) bağlı. Aşama D'den ve ön kayıttan önce bunların kapatılması ya da gerekçeli sınırlılık olması gerekiyor.

#### G. Onay (1 Aralık 2026, 06:24; aşama C'nin kalan çıktıları açılmadan)

Kullanıcı, F'deki dört öneriyi onayladı ("önerilerin güzel görünüyor uygulayalım"). Aşama C'nin uzun koşusu bu saatte bitmişti; çıktılarına (kalan λ'ların ΔF'si, rekabet sonuçları, L3 ön koşulu) bakılmadı. Bu yüzden aşağıdaki kararlar, ilgili verinin görülmesinden önce verilmiş sayılır. Tek istisna, §24.35'te zaten görülmüş olan ilk iki λ'nın verisidir; bu kararlar o veri için "pilot sonrası" damgasını korur (B bölümü).

1. **A1 birincil.** İç durum gürültüsü, kalibrasyon kuralı red team'den geçtikten sonra birincil analizdir; gürültüsüz h sağlamlık analizi olur. Kural yazılamazsa ya da λ dışında serbest bir sayı gerektirirse A1 düşer (A2, Sınıf 4) ve gürültüsüz h birincil kalır.
2. **ΔF tanımı (ii); sınırlı ES birincil.** ΔF, evrimin bu ortamda erişebileceği bellekli stratejinin değerini ölçer. |θ| ≤ c ile sınırlı ES birincil, sınırsız ES duyarlılık analizidir. c, yalnızca evrim motorunun parametrelerinden türeyen bir kuralla belirlenir (D bölümü, B).
3. **D-h: aktarım birincil.** 1b evriminin birincil motoru sürüm 11'dir (yavru durumu aktarılır; Wl ve wp aktarımı Sınıf 1 düzeltmesi olarak zaten zorunlu). Biçim A1'e bağlıdır: A1 geçerse aynı κ_h ile 'paylas', geçmezse 'kopya'. Sürüm 10 (h = 0) sağlamlık analizidir; Ek 3'e göre ΔF ve rekabet düzeyinde birlikte raporlanır.
4. **AS-28: yeni kural birincil.** Kendisiyle yarışın r'si, aynı tohumdaki r_tukenme_oncesi'nin t* anında hesaplanır (D bölümü, AS-28). R16-3'ün eski biçimi de aynı veriyle hesaplanıp raporlanır.

**Şimdi açılacak aşama C çıktılarının durumu.** Bu çıktılar sürüm 10 ile, gürültüsüz h ve sınırsız ES ile elde edildi. Kararlar 1–3'e göre bunlar birincil analiz değil, sağlamlık analizinin bir yarısıdır. Koşul seçimi (E3, L1, L2) birincil biçimle yeniden ölçülen ΔF'den yapılır. Mevcut çıktılardan yapılacak koşul seçimi yalnızca ön bilgi olarak raporlanır. Rekabet ön koşulu (KAR-06) için kural 4 geçerlidir.

**Sıra:** (a) kalibrasyon kuralı (A1 ve κ_h), c kuralı, AS-28 kodu, sürüm 11 tasarımı yazılır; (b) red team; (c) veriye kör Gemini incelemesi 7 (paket aşama C çıktılarını içermez); (d) sürüm 11 kodu ve sınamaları; (e) ΔF'nin ızgarada birincil ve sağlamlık biçimleriyle yeniden ölçümü; (f) koşul seçimi.


### 24.38 Uzun koşu çıktıları açılmadan yazılanlar: AS-28 kodu (kilitli); c kuralı, A1/κ_h kalibrasyon kuralı ve AS-39 kuralı (taslak, red team'e girdi) (1 Aralık 2026, 06:50–; aşama C'nin kalan λ'larının çıktılarına ve L3 rekabet çıktısına bakılmadan)

**Bilgi durumu.** Bu bölümü yazan oturum §24.35'i (ilk iki λ), §24.36–§24.37'yi ve dayanak ağının 1 Aralık denetimini (D-001) gördü. Aşama C uzun koşusunun kalan çıktılarına (λ = 1/64 … 4; L3 rekabeti ve ön koşulu) bakılmadı. Evrim verisi yok. Sıra §24.37 G ve D-001'deki zamana bağlı uyarılara göre: (1) AS-28 kodu, L3 rekabet çıktısı açılmadan; (2) c, A1/κ_h ve AS-39 kuralları, uzun koşu çıktıları açılmadan.

---

#### A. AS-28 kuralının kodu: o6_onkosul.py sürüm 1 (kilitli)

- **Dosya:** `kod/ortam_E/o6_onkosul.py` sürüm 1 `e1a44d6fb09a7e41`; sınama `test_o6_onkosul.py` `29f3fe8df1e42a2d` (11/11, sentetik seriler). Yalnızca o6_degerC.py'nin yazdığı `rekabet_<λ>.json` dosyasını okur; motoru çalıştırmaz; jax gerekmez; yeni koşu yok.
- **Hesapladığı:** eski kural (R16-3, §24.34) ve yeni kural (§24.37 D) birlikte (G karar 4). Kayıtlı r_1000adim, r_tukenme_oncesi ve tükenme bayrağı seriden yeniden hesaplanıp karşılaştırılır; uyuşmazlıkta ve iki yarışın gözlem takvimi ya da tohumları farklıysa durur. `_r` o6_degerC.py sürüm 6'daki tanımın birebir kopyası (sınanıyor). Karşılaştırma kesin büyüklük (>).
- **§24.37 D'nin tanımsız bıraktığı iki uç durum ve karar (kullanıcı, 1 Aralık 2026, L3 çıktısı açılmadan):**
  1. *t\* tanımı.* Metin "tükenme yoksa iki taraf r_1000adim (pencereler zaten aynı)" diyor. Ama tükenme yokken bir grup dönem sonunda 1–9 canlıdaysa R16-3'ün bellekli–belleksiz değeri daha erken bir gözlemden gelir; pencereler aynı değildir. **Karar ('ilke'):** t\* her durumda bellekli–belleksiz değerinin (R16-3'teki değerin) ölçüldüğü gözlem anıdır. İki grup dönem sonunda ≥ 10 ise t\* = 20 000 ve metinle aynı sonuç verir.
  2. *Eşik.* Metin tek eşik veriyor: max_i |r_kendi_i(t\*_i)|. t\*'lar göletten gölete farklıysa bu, farklı pencereleri yeniden karıştırır (AS-28'in sorununun küçük bir tekrarı). **Karar ('golet'):** her gölette eşik e_i = max_j |r_kendi_j(t\*_i)|, yani üç kendisiyle yarışının o göletin t\*'ındaki değerlerinin en büyüğü. Gözlem takvimi aynı olduğu için t\*_i her kendisiyle yarışında bir gözlem anıdır.
- **Raporlama:** Birincil 'ilke'/'golet'. §24.37 D'nin yazımı ('metin'/'metin'), öbür iki karışım ve eski kural her zaman birlikte raporlanır (maliyetsiz). Sınıf 2; iki uç durum kararı da Sınıf 2, veriden önce.
- **Kapsam:** Ön koşul L3'te uygulanır (KAR-06). Ek 3 gereği rekabet sürüm 11 ile yeniden koşulacağı için aynı kod o çıktılara da uygulanır. Uzun koşunun L3 çıktısına uygulanan sonuç sağlamlık analizinin yarısıdır (§24.37 G).
- **Kilit:** Bu bölümden sonra L3 rekabet çıktısı açılabilir. Kod yalnızca kendi red team'i ve yeni bir kayıtla değişir.

---

#### B. c kuralı (B, Sınıf 2 + parametre şerhi): taslak

**Şerhin sınırları (§24.37 D-B):** Kuralda yalnızca evrim motorunun parametreleri (başlangıç sd 0,5, mutasyon sd 0,05) ve evrim koşusunun önceden kayıtlı uzunluğu kullanılabilir. Kuşak süresi için §24.35 Ek 1'deki ekolojik ölçü kullanılırsa açıkça yazılır.

**Önerilen kural:**

  c = 3 · init_sd + 3 · mut_sd · √K,   K = adım_evrim / kuşak_min

- adım_evrim = 1 000 000: §24.10 E'nin alt sınırı. Ön kayıtta daha uzun bir koşu yazılırsa c aynı formülle yeniden hesaplanır (kural değişmez; girdi ön kayıttan gelir, ΔF'den değil).
- kuşak_min = 447 adım: §24.35 Ek 1, ekolojide en kısa ölçülen kuşak (belleksiz genom, λ = 1/1024; tohum 777). Bu bir ortam ölçüsüdür, Ö17'nin sonucu değildir. En kısa kuşak, en çok kuşak sayısını, dolayısıyla en geniş sınırı verir.
- K ≈ 2237 → **c ≈ 8,59.**
- Gerekçe: Başlangıç dağılımının 3 sd'si, artı K kuşaklık nötr mutasyon yürüyüşünün 3 sd'si. "Evrimin erişebileceği" bölgenin ölçeği, mutasyonun kuşak başına adımı ve kuşak sayısıyla belirlenir.

**Bilinen zayıflık (red team sorusu R17-1):** Yönlü seçilim altında bir gen √K ile değil, en çok K ile ilerleyebilir (mut_sd · K ≈ 112). Nötr yürüyüş ölçeği, ~2000 kuşak boyunca tutarlı bir seçilim yönü olmadığı varsayımına dayanır. Bu varsayımı destekleyen motor içi bir gerekçe: 88 genin aynı anda ve aynı yönde seçilmesi gerekir; nüfus ~500, mutasyon bütün genlere eşit dağılır. Karşı aday kurallar:

| Kural | c | Ne dışlar |
|---|---|---|
| Önerilen (K = 1 M / 447, z = 3) | 8,59 | El yazımı EMA'nın w/g > c yapıları; ES'in sınırsız bölgesi |
| Alt sınır (K = 1000, §24.10 E'nin kuşak alt sınırı) | 6,24 | Yukarıdakinin aynısı, daha sıkı |
| Yönlü üst sınır (mut_sd · K) | ~112 | Yalnızca el yazımı başlangıçların ±2000–8000'i |

**Kapsam (AS-37 ile aynı):** |θ_k| ≤ c, iki ailenin bütün aranan genlerine, gen başına (kutu sınırı): ağırlıklar, eğilimler, zaman sabiti logitleri. Logit sınırı τ ≥ sigmoid(−8,59) ≈ 1,9·10⁻⁴ demek (zaman sabiti ~5400 adıma kadar); bellek penceresini pratikte sınırlamaz. Taban genomdaki b_out[1] = −10 (uyku isteği) aranan bir gendir ve sınırın dışındadır. −c'ye kırpılır; uyku olasılığı adım başına ~1,9·10⁻⁵ olur (−10'da ~4,5·10⁻⁶). Davranış pratikte değişmez.

**El yazımı başlangıçlar (§24.37 D-B'nin açık sorusu):** Öneri, ızgaranın sınır içinde yeniden kurulmasıdır, kırpılması değil. Gerekçe: el yazımı adaylar yalnızca ES başlangıcı değil, ΔF'nin aday kümesinde de (en_iyi_genom). (ii) tanımında sınır dışı bir aday ΔF'ye giremez. Kırpılmış bir EMA (8000 → 8,59) adı aynı kalan, sınanmamış başka bir stratejidir. Yeni ızgara: çıkış ağırlığı W ∈ {2, 4, c}, giriş kazancı g ∈ {1; 0,2; 0,04; 0,01}, etkin kazanç W·g. Zaman sabitleri ve eğilimler eski ızgaradaki gibi. Kinezis ızgarası (|w| ≤ 8) zaten sınır içinde.

**ES'te uygulama (sürüm 7 tasarımına girdi):** Adaylar θ ± σε ve her Adam adımından sonra θ kutuya izdüşürülür (kırpma). Ters işaretli örneklemede sınırdaki kırpma gradyan kestirimini yanlılaştırır (R17-2). Alternatif: tanh yeniden parametrelemesi, θ = c·tanh(φ). Bu sınırın yakınında adımı küçültür ve arama dinamiğini değiştirir. Öneri: kırpma; sınırda kalan gen oranı raporlanır.

**T4(b) ile ilişki:** T4(b)'nin |θ| ≤ 10'u ayrı bir sınır olarak kalmaz; T4(b) = c ile birincil ΔF (AS-37'nin birinci yarısı bu kuralla kapanır).

---

#### C. A1 ve κ_h kalibrasyon kuralı (A1 Sınıf 3, koşullu): taslak

**Şablon (§24.24, değişmeden):** "λ = 1'de, kaynakta, göreli gürültü dış duyununkine eşit." Dış kimyasal duyusu kaynakta (C = 1, tam ölçek) κ_c = λ / sensor_sd² sayımla ölçülür; λ = 1'de göreli sd = sensor_sd = 0,1.

**Kural:** İç durumun her birimi bir molekül havuzu olarak taşınır. Tam ölçek |h| = 1, κ_h molekül demektir:

  **κ_h = κ_c = λ / sensor_sd²**

Böylece λ = 1'de tam ölçekteki durağan göreli sd 1/√κ_h = 0,1 olur. Bu, dış duyununkiyle aynıdır. λ dışında serbest sayı yoktur (sensor_sd zaten şablonun sayısı).

**Dinamik (üretim–yıkım süreci; işaretli durum için iki havuz):** Birim k'nin durumu iki sayımla taşınır: a_k, b_k ≥ 0; h_k = (a_k − b_k) / κ_h. Deterministik güncelleme h' = (1 − τ)h + τ·tanh(pre) beklenen değer olarak korunur:

  a' = a − Bin(a, τ) + say(κ_h · τ · max(tanh(pre), 0))
  b' = b − Bin(b, τ) + say(κ_h · τ · max(−tanh(pre), 0))

- Yıkım: her molekül adım başına τ olasılıkla. Üretim: Poisson; mevcut `say()` örnekleyicisiyle, ≤ 30'da tam, büyükte Gauss. Binom, büyük a'da Gauss yaklaşımıyla örneklenir; yaklaşım eşiği `say` ile aynı.
- Durağan dağılım Poisson: var(h) = (E[a] + E[b]) / κ_h². τ'dan bağımsızdır. Yavaş birim gürültüyü azaltmaz, yalnızca yavaşlatır.
- Uyku iç durumu etkilemez (uyku yalnızca algının ölçeğini değiştirir).
- Ablasyon a = b = 0.
- Neden iki havuz: tek havuzlu kaydırmalı biçimde (h = 2u − 1) dinlenme durumu (h = 0) en gürültülü olur. Langevin (Gauss) biçimi ise düşük sayımda R12-2'nin dersini tekrarlar. İki havuz, aktivatör/baskılayıcı çiftinin en basit karşılığıdır. h'nin derişim gibi paylaştırılıp paylaştırılamayacağı (§24.36 red team sorusu) bu biçimle yanıtlanır: iki havuz ayrı ayrı paylaştırılır.

**Sonuç (formülden, veriden değil):**

| λ | κ_h | Bir molekül (h birimi) | Durağan sd, \|h\| = 0,5 | Durağan sd, \|h\| = 1 |
|---|---|---|---|---|
| 1/1024 | 0,098 | 10,2 | 2,26 | 3,20 |
| 1/256 | 0,39 | 2,56 | 1,13 | 1,60 |
| 1/64 | 1,56 | 0,64 | 0,57 | 0,80 |
| 1/16 | 6,25 | 0,16 | 0,28 | 0,40 |
| 1/4 | 25 | 0,04 | 0,14 | 0,20 |
| 1 | 100 | 0,01 | 0,07 | 0,10 |
| 4 | 400 | 0,0025 | 0,035 | 0,05 |

**Okuma ve red team soruları:**
- λ ≤ 1/256'da tek molekül h'nin tanh aralığından büyüktür. İç durum ayrık ve sıçramalıdır; dereceli bir iz taşıyamaz. Bellek orada pratikte bir "olay oldu / olmadı" anahtarına iner. Bu, şablonun doğrudan sonucudur; ayarlanmış değildir.
- **R17-3 (döngüsellik):** Kural, iç durum gürültüsünü λ'ya bağlar. ΔF'nin düşük λ'da düşmesi kısmen yapı gereği olur. Ö17'yi sınayan şey ΔF ile evrimleşen M_zaman'ın sıralı ilişkisidir (ΔF'nin λ ile artması değil). Bu yüzden kural Ö17'yi doğrudan önceden belirlemez. Ama E3'ü ızgaranın yukarısına iter ve aşağı uzatma kuralını (R16-2) etkisiz bırakabilir. Red team ve Gemini 7 bunu değerlendirmeli.
- **R17-4 (tam ölçek eşlemesi):** "|h| = 1 ↔ kaynakta bir adımlık sayım (κ_c)" eşlemesi şablonun harfi harfine uygulamasıdır. Bir hücre havuzu birçok adımın sayımını biriktirebilir. Bunu yansıtan her çarpan (ör. κ_h = κ_c / τ) yeni bir sayı demektir ve A1'i 4(c)'ye, yani A2'ye düşürür (§24.37 A1 koşulu).
- **R17-5:** Wl ve wp için paylaştırma gürültüsü yok ('kopya'). Ağırlıkların sayım ölçeği yoktur; eklenmesi 4(c) olur.

**Bölünmede ('paylas', D-h; aynı κ_h):** Her havuz için B ~ Bin(n, 1/2). Yavru 2B, ebeveyn 2(n − B) alır (hacim yarıya iner, derişim ortalamada korunur; §24.36 x' = x·2B/n). Bölünme benzetiminde ebeveyne aynı gürültü uygulanır (D-benzetim, Sınıf 2). A1 düşerse 'kopya': yavru a, b'yi aynen alır; benzetim değişmez.

---

#### D. AS-39 kuralı: etkenlerin ayrılması (taslak; ΔF yeniden ölçülmeden önce)

**Etkenler.** A: iç durum gürültüsü (A1). Standart sınamada 'paylas'ın benzetim gürültüsü de aynı κ_h'den gelir ve A'dan ayrılamaz; bu yüzden ikisi tek etken sayılır. B: |θ| ≤ c ve sınır içi el ızgarası (tek paket). D: yavru durumu aktarımı (sürüm 11). D, standart sınamada yalnızca benzetim üzerinden etkilidir; 'kopya'da ΔF'yi değiştirmez (§24.36 Etkiler). Bu yüzden D'nin etkisi ΔF düzeyinde değil, rekabet ve evrim düzeyinde ayrılır.

**ΔF düzeyi (aşama C yeniden ölçümü): zincir, birer birer.**
- A0B0: mevcut uzun koşu (sürüm 10, gürültüsüz h, sınırsız ES); sağlamlık.
- A0B1: yalnızca sınır eklenir.
- A1B1: birincil.
- Böylece B'nin etkisi = A0B1 − A0B0, A'nın etkisi = A1B1 − A0B1. Önce B, çünkü B ölçüm aracıdır (Sınıf 2), A canlının dinamiğidir (Sınıf 3). Zincirin sırası veriden önce sabittir.
- Ek maliyet: bir ızgara (A0B1) daha; 7 λ × ~2,5 saat ≈ 17,5 saat L4 (~41 birim). Tam 2×2 düzen (A1B0 da) 35 saat (~82 birim) ister ve etkileşimi ölçer. Öneri: zincir; etkileşim sınırlılık olarak yazılır.

**Koşul seçimi.** Birincil biçimden (A1B1) yapılır. Zincirin üç halkasının her birinde aynı kural uygulanır ve raporlanır. Seçim halkalar arasında değişirse, değişikliğin hangi halkada olduğu yazılır.

**Rekabet düzeyi (Ek 3): bir seferde tek etken.** Genomlar sabit tutulur (her λ'da birincil biçimin özgün bellekli ve belleksiz genomu). Motor sürüm 11, A1 açık. Değişen yalnızca yavru durumu: yavru_durum = None (h = 0, Wl genomdan) ile 'paylas' (A1 geçmezse 'kopya'). Bu karşılaştırma D'nin etkisini tek başına verir. Uzun koşunun rekabeti (sürüm 10, A0B0 genomları) ayrıca sağlamlık olarak raporlanır; birincille farkı ayrıştırılmaz.

**Evrim düzeyinde ikinci biçim (§24.37 B'deki "kritik koşullarda ikinci biçim" kuralının tamamlanması).** Koşul seçimi farklı çıkan halkada değişen tek etkenin eski biçimiyle koşulur. "Hepsi eski" biçim (A0B0 + sürüm 10) evrim düzeyinde koşulmaz. Rekabet işareti D'nin iki biçiminde farklı çıkan λ'larda (Ek 3) evrimde ikinci biçim: sürüm 11, yavru_durum = None.

---

#### E. Durum ve sıradaki

- **Kilitli:** A (AS-28 kodu, o6_onkosul.py `e1a44d6fb09a7e41`).
- **Taslak, red team bekliyor:** B (c ≈ 8,59; R17-1, R17-2), C (κ_h = λ/sensor_sd², iki havuzlu üretim–yıkım; R17-3…R17-5), D (zincir A0B0 → A0B1 → A1B1; rekabette tek etken).
- **Sıra (§24.37 G):** red team (bu üç taslak + sürüm 11 tasarımı; Ek 2 (d) gereği üreme bölümünün tamamının D denetimi: pe_f, pe_s, pred_prev, z_prev, uyku, bst, yaş) → veriye kör Gemini 7 (paket aşama C çıktılarını içermez) → sürüm 11 kodu ve sınamaları; aşama C sürüm 7 (sınırlı ES, yeni el ızgarası) → ΔF zinciri → koşul seçimi.
- **Uzun koşu çıktıları:** A kilitlendiği için L3 rekabet çıktısı açılabilir. B, C ve D taslakları uzun koşu çıktıları görülmeden yazıldı. Çıktılar açıldıktan sonra yapılacak değişiklikler "pilot sonrası" damgası alır ve hangi çıktıdan sonra yapıldığı yazılır.
- **Aşama kapısı:** Kritik dört sorun (AS-13, AS-20, AS-25, AS-32) açık. AS-25'e bu bölüm de dokunmuyor.
- Dayanak ağı notu: N-005.

## Kaynaklar

- [Pontes ve arkadaşları (2020), The American Naturalist: ilişkisel öğrenmenin dijital evrimi](https://par.nsf.gov/servlets/purl/10308961)
- [Todd ve Miller (1991), ilişkisel öğrenmenin evriminin simülasyonu](https://rd.springer.com/content/pdf/10.1007%2FBFb0029769.pdf)
- [Soltoggio, Stanley ve Risi (2018), evrimleşmiş plastik yapay sinir ağları](https://arxiv.org/abs/1703.10371)
- [Moreno ve Ofria (2021), dijital çok hücrelilikte yaşam öyküleri](https://arxiv.org/pdf/2104.10081)
- [Willensdorfer (2007), organizma büyüklüğü ve özelleşmiş hücreler](https://pmc.ncbi.nlm.nih.gov/articles/PMC2387225)
- [Cope (2023), yapay gen düzenlemesiyle çok hücreliliğin evrimi](https://ar5iv.labs.arxiv.org/html/2305.12249)
- [Solé ve Duran-Nebreda, bilgisayarda çok hücreliliğe geçiş](https://arxiv.org/pdf/1403.3217)
- [Kaplan ve Oudeyer (2007), öğrenme ilerlemesi ve içsel motivasyon](https://www.frontiersin.org/articles/10.3389/neuro.01.1.1.017.2007/pdf)
- [Hou, An ve Du (2025), öğrenme ilerlemesini izleme ve gürültülü televizyon sorunu](https://arxiv.org/abs/2509.25438)
- [Phattanasri, Chiel ve Beer, evrimleşmiş devrelerde ilişkisel öğrenme](https://case.edu/biology/people/chiel_AssociativeLearningBeerChiel.pdf)
- [JaxLife (2024)](https://arxiv.org/abs/2409.00853)

**§24.6 için eklenen kaynaklar:** Kussell E, Leibler S (2005) Phenotypic diversity, population growth, and information in fluctuating environments. Science 309:2075–2078. · Chu D, Barnes DJ (2016) The lag-phase during diauxic growth is a trade-off between fast adaptation and high growth rate. Sci Rep 6:25191. · Chen Z ve ark. (2022) Proteomic responses of dark-adapted Euglena gracilis and bleached mutant against light stimuli. Front Bioeng Biotechnol 10:843414 (Stern 1964'e atıfla). · Freyssinet G, Schwob C, Plant Physiol (paramylon ve yeşillenme gecikmesi; yıl doğrulanacak). · Raven JA (1997); Ward BA ve ark. (2011) karışık beslenmenin bedeli (künyeler doğrulanacak).

**§24.9 için eklenen kaynaklar:** Sarbu SM, Kane TC, Kinkle BK (1996) A chemoautotrophically based cave ecosystem. Science 272:1953–1955. · Kumaresan D ve ark. (2014) Microbiology of Movile Cave. Geomicrobiol J 31:186–193. · Le Bris N ve ark., Is temperature a good proxy for sulfide in hydrothermal vent habitats? (Cah Biol Mar; yıl doğrulanacak). · Luther GW ve ark. (2012) Oceanography 25(1):234–245. · Beatty JT ve ark. (2005) An obligately photosynthetic bacterial anaerobe from a deep-sea hydrothermal vent. PNAS 102:9306–9310. · Reid CR, Latty T, Dussutour A, Beekman M (2012) Slime mold uses an externalized spatial "memory" to navigate in complex environments. PNAS 109:17490–17494. · Lambert G, Kussell E (2014) Memory and fitness optimization of bacteria under fluctuating environments. PLoS Genet 10:e1004556.

**Sıcaklık değerlendirmesi için:** Gillooly JF ve ark. (2001) Effects of size and temperature on metabolic rate. Science 293:2248–2251. · Huey RB, Kingsolver JG (1989) Evolution of thermal sensitivity of ectotherm performance. Trends Ecol Evol 4:131–135. (Künyeler bilgiden yazıldı; makalede doğrulanacak.)

**§24.14 için eklenen kaynaklar:** Grabowski LM, Elsberry WR, Ofria C, Pennock RT (2008) On the evolution of motility and intelligent tactic response. GECCO '08. · Grabowski LM ve ark. (2010) Early evolution of memory usage in digital organisms. ALife XII (künye doğrulanacak). · Grabowski LM (2009) The evolutionary origins of memory use in navigation. Doktora tezi, Michigan State Univ. · Goldstein RA, Soyer OS (2008) Evolution of taxis responses in virtual bacteria: non-adaptive dynamics. PLoS Comput Biol 4:e1000084. · Soyer OS, Goldstein RA (2011) BMC Evol Biol 11:240. · Celani A, Vergassola M (2010) Bacterial strategies for chemotaxis response. PNAS 107:1391–1396 (sayfa doğrulanacak). · Gosztolai A, Barahona M (2020) Cellular memory enhances bacterial chemotactic navigation in rugged environments. Commun Phys 3:47. · Mattingly HH, Kamino K, Machta BB, Emonet T (2021) Escherichia coli chemotaxis is information limited. Nat Phys 17:1426–1431. · Mattingly HH ve ark. (2026) E. coli chemosensing accuracy is not limited by stochastic molecule arrivals. Nat Phys. · Becker NB, Mugler A, ten Wolde PR (2015) Optimal prediction by cellular signaling networks. PRL 115:258103. · Bergstrom CT, Lachmann M (2004) Shannon information and biological fitness. IEEE ITW. · Donaldson-Matasci MC, Bergstrom CT, Lachmann M (2010) The fitness value of information. Oikos 119:219–230. · Kozielska M, Weissing FJ (2024) A neural network model for the evolution of learning in changing environments. PLoS Comput Biol 20:e1011840. · Pontes AC, Mobley RB, Ofria C, Adami C, Dyer FC (2020) The evolutionary origin of associative learning. Am Nat 195:E1–E19. · Marstaller L, Hintze A, Adami C (2013) The evolution of representation in simple cognitive networks. Neural Comput 25:2079–2107.

**§24.20–§24.22 için eklenen kaynaklar (künyeler bilgiden yazıldı; doğrulanacak):** Berg HC, Purcell EM (1977) Physics of chemoreception. Biophys J 20:193–219. · Wadhams GH, Armitage JP (2004) Making sense of it all: bacterial chemotaxis. Nat Rev Mol Cell Biol 5:1024–1037. · Taylor BL, Zhulin IB, Johnson MS (1999) Aerotaxis and other energy-sensing behavior in bacteria. Annu Rev Microbiol 53:103–128. · Alexandre G ve ark., Azospirillum'da enerji taksisi (künye doğrulanacak). · Stocker R (2012) Marine microbes see a sea of gradients. Science 338:628–633.

**§24.23 için eklenen kaynaklar (Gemini'nin önerisi; künyeler doğrulanacak):** Beer RD (2003) The dynamics of active categorical perception in an evolved model agent. Adaptive Behavior 11:209–243. · Izquierdo E, Bührmann T (2008) Analysis of a dynamical recurrent neural network evolved for two qualitatively different tasks: walking and chemotaxis. Artificial Life XI. · Strong SP, Freedman B, Bialek W, Koberle R (1998) Adaptation and optimal chemotactic strategy for E. coli. Phys Rev E 57:4604–4617.

**§24.36 için eklenen kaynaklar:** Huh D, Paulsson J (2011) Non-genetic heterogeneity from stochastic partitioning at cell division. Nat Genet, doi:10.1038/ng.729. · Huh D, Paulsson J (2011) Random partitioning of molecules at cell division. PNAS 108:15004–15009. · Kaufmann BB, Yang Q, Mettetal JT, van Oudenaarden A (2007) Heritable stochastic switching revealed by single-cell genealogy. PLoS Biol 5:e239. · Lambert G, Kussell E (2014) Memory and fitness optimization of bacteria under fluctuating environments. PLoS Genet 10:e1004556. · Novick A, Weiner M (1957) Enzyme induction as an all-or-none phenomenon. PNAS 43:553–566. · Zacharioudakis I, Gligoris T, Tzamarias D (2007) A yeast catabolic enzyme controls transcriptional memory. Curr Biol 17:2041–2046. · GAL transkripsiyon belleği, Genetics 206:1895 (2017; yazarlar doğrulanacak). · Spudich JL, Koshland DE Jr (1976) Non-genetic individuality: chance in the single cell. Nature 262:467–471. · Pleška M, Jordan D, Frentz Z, Xue B, Leibler S (2021) Nongenetic individuality, changeability, and inheritance in bacterial behavior. PNAS 118:e2023322118.
