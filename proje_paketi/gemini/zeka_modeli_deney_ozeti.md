# zeka_modeli.md: deneyle ilgili bölümler (Gemini incelemesi için özet; 28 Kasım 2026)

> Bu dosya zeka_modeli.md'nin (17 Kasım 2026'dan beri güncellenen ana model belgesi) yalnızca 1b-bellek deneyinin değerlendirilmesi için gereken bölümlerini, değiştirmeden içerir: §1 (kurallar, türetilmiş ilkeler, tanımlar), §5.1 (2. aşama: bireysel uyum ve kemotaksis), §9'dan Ö6 ve Ö17–Ö19, §10'dan yapay yaşamda açık uçluluk sorusu. Diğer bölümler (kanıt haritası, model testleri, risk notları, kaynakçanın çoğu) bu inceleme için gerekli olmadığından çıkarıldı. Ö17'nin deney ekseni 28 Kasım'da yeniden ele alınıyor (o6_deney_tasarimi.md §24.20–§24.22); buradaki Ö17 metni o güncellemeden önceki son kayıtlı hâlidir.

## 1. Güncel model

Kırmızı takım çalışmasından ve sonraki model testlerinden sonra sabitlenen hâl.

**Temel ilke:** Kurallar bileşenleri değil düzenlemeleri tanımlar ve ölçekten bağımsız ifade edilir. Bileşenler kapasiteleri taşır; kurallar bu kapasitelerin belirli bir düzenlemede gerçekleşmesidir. Öncül ile kural aynı şey olmak zorunda değildir.

### 1.1 Kurallar

| | Kural | Gerekli kapasite |
|---|---|---|
| **A** | Bileşenleri birbirini ve sınırı üreten, varlığı sürekli faaliyete bağlı (dinamik kinetik kararlı) bir düzenleme. Sınır zar olmak zorunda değil. | Kendiliğinden kese oluşturma, kataliz, enerjiyi bağlama |
| **B** | Bilgi kazanımı içsel olarak ödüllendirilir; en çok ödüllendirilen, ilerlemenin mümkün olduğu orta zorluktaki alanlardır. Kısa vadeli kötüleşmeye tolerans vardır. Not: Tatlı noktanın yeri ve tahmin hatalarına verilen ağırlık bireyler arasında değişir; bu çeşitlilik D'den gelir. | Kalıcı durum, farklı zaman ölçekleri, hatası izlenebilen bir model |
| **C** | Birimler birleşebilir ve hedeflerini üst katmanla kısmen hizalayabilir. | Hedef kazanmış birimler, birimler arası sinyal |
| **D** | Yapıyı belirleyen bilgi küçük değişikliklerle yeni birimlere aktarılır; bilgi, ürettiği sonuçlarla aynı sınırdadır. Öğrenen ve üreyen birim aynıysa öğrenilen durum da aktarılır. | Sıralı ya da konumlu taşıyıcı, kusurlu kopyalama |
| **Ortam** | Sürekli ama sonlu bir termodinamik enerji akışı | — |

**B'ye not (hacklenme):** Ödül gerçek ilerlemeye değil, algılanan ilerlemeye dayanır; bu yüzden iki yoldan hacklenebilir. Bilgi yolu: öngörülemeyen ya da aralıklı ödül öğrenme sinyalini en üst düzeye çıkarır (kumar, yakın kaçış, kontrol yanılsaması, travmatik bağlanma). Doğrudan sinyal yolu: ödül sinyali dışarıdan üretilir (bağımlılık yapan maddeler; Redish 2004; Olds ve Milner 1954; yapay zekâda ödül hackleme).

### 1.2 Türetilmiş ilkeler

**Öz model (önce tanımlanır):** T5'in sistemin kendisine uygulanmasıdır: sistem kendi durumunu nesne olarak temsil eder. Tanımı yalnızca T5'e dayanır. T7 (kısıtlara uygulanması), T8 (dürtülere uygulanması) ve T11b (bilgiye uygulanması) bu yapıyı kullanır. **Hipotez (Ö2 sonrası):** Öz modelin bu üç yeteneğin tek ortak kökü olduğu iddiası zayıfladı; sağlıklı bireylerde üstbiliş ile yürütücü işlevler büyük ölçüde ayrışıyor (Palmer 2014). Öz model bu yetenekler için gerekli bir yapı olabilir, ama her birinin ayrıca kendine özgü bileşenleri var; birlikte değişmeleri beklenmez.

| | İlke | Kaynağı |
|---|---|---|
| **T1** | İç model taşıyan sistemlerde A, başlıca (ama tek olmayan) biçim olarak tahmin hatasının küçültülmesini alır (3. aşamadan itibaren). Hata üç yoldan küçültülebilir: modeli güncellemek, dünyayı değiştirmek (eylem) ya da kanıtı değersiz saymak. Üçüncü yol T1'in hacklenmesidir; B'nin bilgi yolundan hacklenmesi, Einstellung etkisi ve yanlılık kör noktası bu yolun örnekleridir. | A + iç model |
| **T2** | Kapasitenin üst sınırı, bilgiyi paylaşan etkin birim sayısıyla üstel olarak artar. Gerçekleşen kapasite iki nedenle bu sınırın altında kalır: mimari (bilgilerin birbirine karışması gibi) ve deneyim/kültür (öğrenme fırsatı, ihtiyaç, birikim). Potansiyel, gerçekleşen performanstan çıkarılamaz. Ayrım (Ö3 sonrası): bilgiyi paylaşan birimler birikim üretir (her birim ötekinin ürettiğinin üzerine kurar); bağımsız birimlerin oylaması ise yalnızca hatayı ortalar. İkisi de başarıyı artırır, ama yalnızca ilki kapasitenin üst sınırını yükseltir. | C + D'nin taşıyıcı şartı |
| **T3** | Kültür, D'nin C'nin oluşturduğu üst birimde işlemesidir. | C + D |
| **T4** | Birleştirilebilirlik, sıkıştırma ile kültürel aktarımın birlikte işlemesinden çıkar. | T1 + T3 |
| **T5** | Özyineleme, C'deki hiyerarşinin çalışan bellekle temsillere uygulanmasıdır (sondan özyineleme ve iç içe gömme). | C + çalışan bellek |
| **T6** | Dil, özyinelemeli yapının aktarım kanalıdır; farklılaşması yalıtılmışlık (D), kimlik ve saklamadan (A'daki sınırın C ölçeğinde tanınması ve geçirimsizliği) doğar. | T3 + T5 + A |
| **T7** | Dönüştürücü yaratıcılık, sistemin kendi kısıtlarını öz model aracılığıyla nesne olarak ele alıp geçici kötüleşmeyi göze alarak değiştirmesidir (B). Tetikleyiciler: uzayın tükenmesi (B), anomali (T1), başka alandan yapı aktarma (C + T5), farklı önsel beklentiler (B ve D), rastgele üretim (B). Yeni uzayın değeri, sistemin kendisinde ve başka zihinlerde yarattığı öğrenme ilerlemesiyle belirlenir (B + T3). | Öz model + B + C + T3 |
| **T8** | İrade, sistemin kendi dürtülerini öz model aracılığıyla nesne olarak modelleyip onları geçersiz kılabilmesidir. Hangi benliğin korunacağını, sistemin özdeşleştiği düzey belirler (C + T6). İradenin kaybı iki biçimde olur: üst katmanın zayıflaması, ya da kontrolün zincirin dışına (bir otoriteye veya gruba) devredilmesi. Stres ve yük alt katmanları güçlendirmez, üst katmanı zayıflatır; davranış alt katmanlara bu yüzden kalır (Otto 2013, Ö16). | Öz model + C + T6 |
| **T9** | **Duygu:** Uyaranla tetiklenen, uyarandan uzun süren, benzer durumlara genelleşen ve birden fazla tepkiyi aynı anda yönlendiren merkezi bir durum; uyaran-tetiklemeli programın genelleşmiş hâli (2. aşamadan itibaren). **Ruh hâli:** Son tahmin hatalarının birikimi (T1); sonuçların algılanmasını ve dolayısıyla öğrenmeyi (B) yeniden ayarlar (3. aşamadan itibaren). Çürütücü sonuç: ruh hâlinin tahmin hatasına değil mutlak ödül düzeyine bağlı çıkması. | Uyaran-tetiklemeli program + B + T1 + farklı zaman ölçekleri |
| **T10** | Sistem gelişim sırasında ortamın öngörülebilirliğine ve güvenilirliğine göre kendi tepki eşiklerini kalibre eder. Kalibrasyon gelecekteki ortamın tahmini (dış) ya da sistemin kendi durumunun tahmini (iç) olarak işleyebilir; hangisinin baskın olduğu ortamın zamansal sürekliliğine bağlıdır. Bu kalibrasyonun duyarlı dönemi bilişsel öğrenmeninkinden erken kapanır. Kalibrasyon kuşaklar arasında davranış yoluyla da aktarılabilir (T3). Sistemin kendine duyduğu genel güven düzeyi, bu kalibrasyonun öz modele uygulanmış hâlidir. | T1 + T3 + farklı zaman ölçekleri |
| **T11a** | İç modelli sistem, dünyanın ne kadar hızlı değiştiğini tahmin eder ve öğrenme hızını buna göre ayarlar: eski bilgiyi atmaz, ona verdiği ağırlığı değiştirir. Bu kapasite, model zenginliğiyle (T2) kendiliğinden gelmez; zengin model güçlü önseller de taşır. Çürütücü sonuç: değişkenliğin manipüle edildiği deneylerde öğrenme hızının değişmemesi. | T1 + farklı zaman ölçekleri |
| **T11b** | Sistem, kendi modelinin bir alandaki geçerliliğini tahmin eder (üstbilişsel duyarlılık). Bu sinyal aynı modelden türediği için alana özgüdür; modelin zayıf olduğu alanda hatayı fark etme sinyali de zayıftır. Hata sinyali dışarıdan net geldiğinde düzeltme kapasiteyle artar; hatayı sistemin kendisinin bulması gerektiğinde ya da hata öz modeli tehdit ettiğinde artmaz. Genel güven düzeyi (üstbilişsel yanlılık) T10'a aittir. Çürütücü sonuç: düşük performanslıların güveninin doğruluğa yüksek performanslılarınki kadar duyarlı çıkması. | Öz model + T1 |
| **T12** | Bir bilginin hangi düzeyde saklandığını (soy, olasılıksal soy, gelişim, birey, grup), çevrenin değişim hızının kuşak süresine oranı ve öngörülebilirliği belirler (Botero 2015): uyarlanımsal izleme (D), risk dağıtma (1. aşama), geri döndürülemez esneklik (T10), geri döndürülebilir esneklik (T11a), kültür (T3). Aktarım iki yönlüdür. Soydan bireye: ortam bir yaşam süresi içinde değişmeye başlayınca sabit bilgi yerini esnekliğe bırakır (Mitchell 2009). Bireyden soya: çevrenin sürekli ortaya çıkardığı bir yanıt, soyda zaten bulunan gizli varyasyonun seçilimiyle çevreden bağımsız hâle gelebilir (genetik asimilasyon); bu, edinilmiş özelliğin kalıtımı değildir. Hiçbir yön genel olarak baskın değildir. Bir strateji kendi bölgesinin sınırında kademeli değil ani biçimde başarısız olur. Çürütücü sonuç: strateji türünün ortamın değişim hızı ve öngörülebilirliğiyle ilişkisiz çıkması. | D + T3 + T10 + T11a |

**T7'nin öngörüleri:** (1) Öğrenme ilerlemesi azaldıkça kendi kısıtlarını değiştirme girişimleri artmalı (zorunlu koşul değil). (2) Gelişim döneminde güvenli oyundan yoksun kalanlarda bu kapasite zayıf olmalı. (3) Dış kısıtların etkisi her yaşta, kısıtın ağırlığına değil, kontrol edilebilir görünüp görünmediğine bağlı olmalı.

### 1.3 Tanımlar ve notlar

**A'ya not (öz modeli koruma):** Kendini koruma eğilimi öz model düzeyinde kendi modelini korumaya dönüşür: kendi hataları sınırın içinde, başkalarınınki dışında kalır (yanlılık kör noktası). Bu yüzden kapasite arttıkça özeleştiri kendiliğinden artmaz; kendi modelini savunma yeteneği de artabilir. Özeleştirinin bir bedeli de vardır (B'deki kötüleşmeye tolerans sınırlı); seçilim onu en üst düzeye değil bir denge noktasına iter.

**Israra not:** Dışarıdan aynı görünen iki ısrar vardır. Kanıta dayalı ısrar: ortam gürültülü ama değişmiyorsa tek tek ters sonuçlara göre fikir değiştirmemek (T11a, düşük öğrenme hızı), güçlü önseller (uzmanlık) ve T7'deki geçici kötüleşmeyi göze alma. Kimliğe dayalı ısrar: fikri değil öz modeli korumak (Einstellung, yanlılık kör noktası). Ayırt edici test: ısrar eden, hangi kanıt karşısında fikrini değiştireceğini önceden söyleyebiliyor mu? Hataya yaklaşım da belirleyici olabilir: hatayı tehdit olarak görmek hata farkındalığını bastırıyor (Moser 2011; gelişim zihniyeti müdahalelerinin genel etkisi küçük).

**Zekâ (model içinde):** Belirli bir görev kapsamında, sahip olunan önsel bilgi (D, T10) ve deneyim miktarına göre yeni beceri edinme verimliliği (Chollet 2019). Tek boyut değildir; bileşenleri: kapasite (T2), öğrenme hızının ayarı (T11a), öz modelin doğruluğu (T11b), dış geri bildirimle kural değiştirme ve öz model işlevleri (T7, T8). Bileşenlerin birbiriyle ilişkisi gelişim sırasında karşılıklı beslenmeden (C) doğar; tek bir nedene işaret etmez (van der Maas 2006). IQ bu yapının iyi ölçülen ama dar bir kesitidir. Merdivendeki aşamalar düzenlemenin türünü (nitel), zekâ ise o tür içindeki verimliliği (nicel) belirler. Çürütücü sonuç: gelişim sırasında bir yeteneği güçlendirmenin diğerlerine hiç yansımaması.

**Zekânın olmazsa olmazları (iki düzey):**

*Düzey 1, işlevsel koşullar.* Hangi yolla ortaya çıkmış olursa olsun, bir sistemin en az düzeyde zekâ sayılması için dördü birden gerekir:

| | Koşul | Modeldeki karşılığı |
|---|---|---|
| İ1 | Geçmişi taşıyan durum (bellek) | 2. aşama, kalıcı durum kapasitesi |
| İ2 | Hatanın hesaplandığı bir ölçüt (hedef ya da beklenti) | A ve B'den türeyen hedef zinciri; yapay sistemde kayıp fonksiyonu |
| İ3 | Hataya göre kendi durumunu değiştirme | T1 |
| İ4 | Değişikliğin yeni durumlara aktarılması (genelleme) | Chollet tanımındaki kapsam |

Dördü birlikte en az zekâyı tanımlar; zekânın derecesi bu döngünün verimliliğidir (yukarıdaki tanım).

*Düzey 2, kendiliğinden ortaya çıkış koşulları.* Zekânın dışarıdan kurulmadan, kendiliğinden ortaya çıkması için gereken koşullar: Ortam, A, B, D; ölçek için C (T2). Düzey 1'i karşılayıp düzey 2'yi karşılamayan bir sistem zekâyı kopyalar, üretmez: zekâsı onu kuranların ve verisinin zekâsına bağlıdır.

**Performans zekâ değildir:** Bir davranış ne kadar amaca uygun görünürse görünsün, İ1–İ4 davranışta değil sistemin kendisinde gösterilmedikçe zekâ sayılmaz. Sınama: Sistem hata aldığında davranışını değiştiriyor mu, değişiklik kalıcı mı, yeni bir duruma aktarılıyor mu? Bir potansiyelin eğimini izlemek (düşen cisim, labirentte yol bulan damlacık) bu sınamayı geçemez.

**Aşamaların kısmi sırası:** Merdiven doğada izlenen yolu gösterir, zorunlu bir doğrusal sıra değildir. Ahtapot sosyal C ve kültür olmadan 4. aşama düzeyinde bireysel zekâya ulaşıyor; dil modelleri A, B, D ve T10 olmadan 5. aşamanın ürünlerini kullanıyor. Bileşenler birbirinden ayrılabilen modüllerdir: bazıları ötekilerin önkoşuludur (bellek olmadan ilişkisel öğrenme olmaz), bazıları değildir (kültür bireysel iç modelin önkoşulu değildir).

**T2'ye not (gizli varyasyon):** Popülasyonun potansiyeli de gözlenen fenotiplerden çıkarılamaz. Waddington'ın deneyinde 25°C'de hiç görülmeyen kanat kusuru, ısı şoku sonrası sineklerin %40'ında ortaya çıktı; seçilimle yaklaşık 16 kuşak sonra ısı şoku olmadan da görülmeye başladı. Temeli, popülasyonda zaten bulunan ve eşiği birlikte aşan varyantlardı (poligenik; bazı vakalarda büyük etkili bir gen artı değiştiriciler). Hsp90 gibi tamponlar bu varyasyonu saklar, stres açığa çıkarır; bu, T7'deki anomali tetikleyicisiyle uyumludur.

### 1.4 Kapasiteler (kural değil)

Kalıcı durum ve çalışan bellek, engelleme, çakışma algılama, farklı zaman ölçekleri, sayaçlar, uyaran-tetiklemeli hazır programlar, gürültü.

**Uyaran-tetiklemeli hazır program:** Hedefini yüzeysel işaretlerle tanıyan, D'nin ürünü olan bir davranış programı (Tinbergen'in kilit uyaranı). Yanlış hedefte tetiklenebilir (yavru oryx sahiplenen dişi aslan, yavru babunu koruyan leopar) ve sömürülebilir (guguk kuşu, süpernormal uyaranlar). Rehinelerdeki yatıştırma tepkisi de bu türden bir hayatta kalma programı.

**Gürültüye not:** Gürültü yalnızca keşif aracı değil; görev dağılımını piyangoya bağlayarak hileye karşı savunma da sağlıyor (Dictyostelium'da sap/spor rolü; Strassmann ve Queller 2011).

---

## 5.1'den: 2. aşama (bireysel uyum ve kararı değiştiren hafıza)

### 5.1 2. aşama: Bireysel uyum ve kararı değiştiren hafıza

**Eşik:** Koşulun, bireyin kendi geçmişini taşıyan bir durum değişkenine bağlı olması. Kemotaksis bunu karşılıyor; Physarum'daki alışma 2 ile 3 arasında bir geçiş.

**Örnekler:**

- **Bakteri kemotaksisi:** Besin yoğunluğunun değişimini birkaç saniyelik bir hafızayla algılıyor (Berg ve Brown, 1972). Hızlı fosforlanma ve yavaş metillenme iki zaman ölçeği sağlıyor; yapı integral geri beslemeyle tam uyum sağlıyor (Barkai ve Leibler, 1997; Yi ve arkadaşları, 2000). Bakteri çevrenin türevini hesaplıyor; B'deki öğrenme ilerlemesi ise kendi model hatasının türevi. Kemotaksis B'nin öncülü.
- **Stentor:** Hiyerarşik kaçınma (Jennings, 1906; Dexter ve arkadaşları, 2019). Büzülme ile kopma arasındaki seçim yazı-tura gibi; geçmiş seçenekleri daraltıyor, rastgelelik birini seçiyor.
- **Physarum:** Uyarana özgü alışma (Boisseau, Vogel ve Dussutour, 2016), birleşmeyle aktarılan alışkanlık (Vogel ve Dussutour, 2016), dönemsel olayları önceden tahmin (Saigusa ve arkadaşları, 2008).

**Alışma, yorgunluk ve algılayıcı uyumunu ayırma ölçütleri** (Thompson ve Spencer, 1966; Rankin ve arkadaşları, 2009): uyarana özgüllük, kendiliğinden geri dönüş, yeniden öğrenmede hızlanma.

**Programlama karşılıkları:**

| Aşama | Koşullu ifade | Döngü | Örnek |
|---|---|---|---|
| 0 | Donanım eşiği: koşul fizikle sabit | İçeride dönen kimyasal döngüler | Kaynama, uyarılabilir ortamlar |
| 1 | Sabit kodlu if/else: koşul keyfî ama evrimle sabit (Monod'un gratuite kavramı) | Homeostatik denetim döngüleri | Riboswitch, allosteri, lac operonu |
| 2 | Durum değişkenli if/else | Çevreden geçen algı-eylem döngüsü, integral denetim | Kemotaksis |
| 2–3 | Koşulun kendisi deneyimle değişiyor | Sayaçlı döngüler | Physarum'da alışma; sinekkapanı, Hayflick sınırı |

Biyolojik döngüler sırayla değil, aynı anda ve sürekli çalışıyor; analoji mantığı anlatıyor, zamanlamayı anlatmıyor.

---

## 9'dan: ilgili öngörüler

| No | Öngörü | Kaynağı | Çürütücü sonuç | Önceden bilinirlik | Sonuç |
|---|---|---|---|---|---|
| Ö6 | A ve D aynı sınırda birleşmiş bir yapay yaşam simülasyonuna öğrenme ilerlemesi ödülü (B) eklenince bireysel uyum (2. aşama) ve ötesi kendiliğinden ortaya çıkar | Düzey 2 koşulları, B | B eklendiği hâlde ilerleme olmaması | Düşük | Çalışma bulunamadı. JaxLife (2024) açık uçluluğun önündeki engel olarak ortamın yeterince zengin olmamasını gösteriyor; modelin üç açıklamasından biriyle uyumlu, B'nin rolünü sınamıyor. Tasarım ve kademe öngörüleri: o6_deney_tasarimi.md (17 Kasım 2026, veriden önce kaydedildi). **Kısmen (20 Kasım 2026, ön kayıtlı test, 3B, 90 koşu):** K1-c tuttu: bilgi–sonuç bağı koparılınca uyum birikmiyor (H3b, Holm p = 1,2·10⁻⁵). K1-a tutmadı: B olmadan bellek kullanımı ortaya çıkmadı (H1, Holm p = 0,10); ortam belleği gerektirmiyordu (sabit kaya, korunaklı dip). B'nin etkisi belirsiz (H2), yönü beklenmedik: B ile bellek kullanımı daha düşük. Plastisite bu ortamda zararlı; seçilim büyümesini frenliyor. Rekabet testi (ikinci ön kayıt): S 30/30 eşleşmede tamamen elendi, kuraldan bağımsız; İ genomları 0 genomlarını yeniyor (eşdeğerlik öngörüsü tutmadı), ama bu üstünlük kurala bağlı değil (ev sahibi üstünlüğü yok). Tek başına kazanç (standart test) rekabetçi uyumu öngörmüyor. Ayrıntı: o6_deney_tasarimi.md §13.3, §19 |

**İlk ön kayıtlı deney sonucu (20 Kasım 2026, Ö6 Kademe 1):** Ö6 "test yok"tan "kısmen tuttu"ya geçti; güncel durum: 6 tuttu, 5 kısmen, 2 tutmadı, 3 test yok (Ö4, Ö9, Ö10). Modele etkisi:

- *Güçlenen:* A–D bağı (bireyin bilgisinin kendi sonucuna bağlı olması) uyumun birikmesi için gerekli. Bu, modelin ilk ön kayıtlı, veriden önce öngörülmüş ve tutmuş sınaması (önceki sınamaların çoğu literatür taramasıydı; bkz. "Tür" sütunu).
- *Daralan:* B'nin (öğrenme) değeri ortama bağlı. Sabit bir nişte öğrenme ve plastisite maliyettir ve seçilimle bastırılır; bu literatürle uyumlu (Stephens 1991; Dunlap ve Stephens 2009). Ortam kuralı netleşti: "Ortam" yalnızca enerji akışı değil, öğrenmenin çözeceği bir sorun da içermeli (orta düzeyde öngörülebilir değişim).
- *Açık kalan:* B'nin bellek kullanımını azaltması (H2'nin beklenmedik yönü) yalnızca sonradan bir gözlem; rekabet testi (Y5) ve yeni deneyle sınanacak.

| No | Öngörü | Dayandığı ilke | Yanlışlayıcı sonuç | Önbilgi | Sonuç |
|---|---|---|---|---|---|
| Ö17 | Evrimleşen bellek kullanımı (M_zaman), ortamın sunduğu belleğin uyum değeriyle (ΔF: evrimden önce ölçülen, bellekli en iyi stratejinin kazancı eksi kinezisi de bulabilen belleksiz en iyi stratejinin kazancı) sıralı olarak artar; belleğin değeri olmayan ortamlarda (N, E3) sıfıra yakındır. (26 Kasım 2026, veriden önce iki kez yeniden yazıldı: önce kemotaksisin kendisinin bellek işlemi olması nedeniyle ters U yerine bilgi değeri; sonra belleksiz kinezis ve bilginin uyum değerine yalnızca üst sınır koyması nedeniyle bilgi değeri yerine belleğin uyum değeri; o6_deney_tasarimi.md §24.7, §24.14, §24.15) | B, Ortam | ΔF > 0 olan koşullarda M_zaman'ın ΔF sırasıyla artmaması (Jonckheere–Terpstra) ya da ΔF ≈ 0 iken M_zaman > 0 | Kısmi (Stephens 1991; Grabowski 2010; Goldstein ve Soyer 2008; Bergstrom ve Lachmann 2004) | Test yok; ayrı ön kayıtla sınanacak. Yorum ağacı ve istatistik planı §24.15–24.16 |
| Ö18 | Yüzeyden dibe uzanan bir kimyasal kaynak (rampa kaya), karışık beslenmeyi bir ara basamak yaparak ışıkla üretime geçişi kolaylaştırır: geçiş oranı dip kayadan yüksek, karışık beslenme sığ bölgelerde yoğun, dikey dağılım geniştir | Ortam (basamaklı uyum vadisi) | Rampada geçiş oranının dip kayadan yüksek olmaması | Kısmi (uyum vadisi ve basamak literatürü) | Test yok; ayrı ön kayıtla sınanacak (o6_deney_tasarimi.md §21.2) |
| Ö19 | İki enerji yolunun (ışık ve kimyasal) göreli değeri zamanla değiştiğinde ve birey beslenme biçimini gecikmeli ve bedelli olarak değiştirebildiğinde, bireyler geçmiş duyularını kullanarak o an daha iyi olan kaynağa geçmeyi evrimleştirir (karar öncülü). Geçişler değişimden önce başlar (uyarlamalı öngörü); belleği kapatmak kararın doğruluğunu düşürür. Hangi stratejinin seçildiğini (genetik uzmanlaşma, nüfus düzeyinde çok biçimlilik ya da bireyin geçişi) mevsim süresinin ömre oranı belirler (T12) | B, Ortam, T12 | Bireyin kaynak seçiminin doğruluğunun, geçiş sayısı eşlenmiş rastgele geçişten yüksek olmaması ya da belleği kapatınca düşmemesi; ya da ömür içi değişen ortamda bile yalnızca uzmanlaşmanın kalması | Kısmi (Mitchell 2009; Botero 2015; Kussell ve Leibler 2005; Chu ve Barnes 2016) | Test yok; 1b-bellek (Ö17) sonucundan sonra ayrı ön kayıtla sınanacak (o6_deney_tasarimi.md §24.5) |

---

## 10'dan: yapay yaşamda açık uçluluk

**Açık soru (yapay yaşamda açık uçluluk):** Yapay yaşam sistemleri merdivenin alt basamaklarında kalıyor:

| Sistem | Ne yapıyor | Merdivendeki yeri |
|---|---|---|
| Fontana'nın AlChemy'si, Kauffman'ın otokatalitik kümeleri | Yapay kimyada kendini sürdüren tepkime ağları | 0 → 1 geçişi |
| Avida | Dijital organizmalar; karmaşık işlevler basit parçalardan aşamalı evrimleşiyor (Lenski ve arkadaşları 2003) | 1 |
| Lenia ve parçacıklı Lenia | Sürekli hücresel otomatlar; kendini koruyan ve hareket eden yapılar kendiliğinden çıkıyor | 1 ile 2 arası |

Bilinen hiçbir yapay yaşam simülasyonu kendiliğinden 2. aşamayı aşıp 3–4'e ulaşmadı (açık uçluluk problemi). Modelin önerdiği açıklamalar (hipotez): B'nin eksikliği, ortamın fazla basit kalması ya da A ile D'nin aynı sınırda birleşmemesi. Bu, kendiliğinden ortaya çıkış koşullarının (1.3, düzey 2) doğrudan sınanabileceği bir alan.
