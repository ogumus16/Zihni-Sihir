# Kuram incelemesi 1: beklentiye bağlı iç düzenleme, dağıtık ölçüm ve iş bölümünün öncülleri (15 Aralık 2026)

## Kullanıcıya not (Gemini'ye gönderilmez)

- **Kapsam:** N-057'deki tartışmanın kuram ve felsefe katmanı. Kod, ölçüt ve veri yok. "Gemini 9" adı ölçüt tartışmasına ayrılmış olduğu için bu paketin adı ayrı.
- **Usul:** Proje usulüne göre bu tür bir karar için bir paragraflık denetim yeterli. Bu tam inceleme kullanıcının isteğiyle yapılıyor.
- **Körlük:** Bu paket veriye değil, bizim vardığımız sonuçlara kördür.
  - Mesaj 1 olguları ve soruları verir, bizim yanıtlarımızı vermez.
  - Mesaj 2 kayıtlı yorumlarımızı verir. Gemini'den, Mesaj 1'deki kendi yanıtıyla karşılaştırmasını ister.
- **Gönderme sırası:** İki mesaj aynı sohbette, sırayla gönderilir. Mesaj 2'yi Gemini Mesaj 1'i yanıtladıktan sonra gönder.
- **Ek dosya yok;** paket kendi içinde yeterli.
- **1b körlüğü:** N-057'deki §24.58 bağı (veri sonrası genom incelemesi) pakete bilerek konmadı. Gemini 8'de olduğu gibi 1b sonuçları dışarıda kalıyor.
- **Eklenmeyecekler:** N-057, notlar ve günlükler, dayanak_agi.md, 02_GUNCEL_DURUM.md, zeka_modeli_deney_ozeti.md. Özet dosyası Kademe 1 sonuçlarını içeriyor ve bu sorular için gerekmiyor.
- **Gemini veri isterse verme:** "Bu inceleme bilerek veriye kör tutuluyor."
- **Yanıtların saklanması:** Yanıtları `GEMINI_INCELEME_kuram_1_yanit.md` adıyla sakla ya da sohbete yapıştır. Değerlendirme bir çalışma oturumunda yapılır.

---

## Mesaj 1

Sen bağımsız bir hakemsin. Bu bir kuram incelemesi: kod, istatistik ya da deney verisi yok. Senden olguları doğru okuyup okumadığımızı ve kuramın iç tutarlılığını denetlemeni istiyoruz. Bu mesajda bizim yanıtlarımızı vermiyoruz; soruları kendi değerlendirmenle yanıtla. Mesaj 2'de kayıtlı yorumlarımızı göreceksin.

### Bağlam: kuram

Proje, zekânın doğada ortaya çıkışını dört kurala ve bir ortam koşuluna indirgeyen bir model. Model yapay yaşam simülasyonlarıyla, ön kayıtlı deneylerle sınanıyor. Temel ilke şu: kurallar bileşenleri değil düzenlemeleri tanımlar ve ölçekten bağımsızdır. Bileşenler kapasiteleri taşır, kurallar bu kapasitelerin belirli bir düzenlemede gerçekleşmesidir. Öncül ile kural aynı şey olmak zorunda değildir.

| | Kural | Gerekli kapasite |
|---|---|---|
| **A** | Bileşenleri birbirini ve sınırı üreten, varlığı sürekli faaliyete bağlı (dinamik kinetik kararlı) bir düzenleme. | Kese oluşturma, kataliz, enerjiyi bağlama |
| **B** | Bilgi kazanımı içsel olarak ödüllendirilir; en çok ödüllendirilen, ilerlemenin mümkün olduğu orta zorluktaki alanlardır. Kısa vadeli kötüleşmeye tolerans vardır. | Kalıcı durum, farklı zaman ölçekleri, hatası izlenebilen bir model |
| **C** | Birimler birleşebilir ve hedeflerini üst katmanla kısmen hizalayabilir. | Hedef kazanmış birimler, birimler arası sinyal |
| **D** | Yapıyı belirleyen bilgi küçük değişikliklerle yeni birimlere aktarılır; bilgi, ürettiği sonuçlarla aynı sınırdadır. | Sıralı taşıyıcı, kusurlu kopyalama |
| **Ortam** | Sürekli ama sonlu bir termodinamik enerji akışı | — |

**Zekânın en az koşulları (İ1–İ4):**
- İ1: Geçmişi taşıyan durum.
- İ2: Hatanın hesaplandığı bir ölçüt (hedef ya da beklenti).
- İ3: Hataya göre kendi durumunu değiştirme.
- İ4: Değişikliğin yeni durumlara aktarılması.

**Aşamalar (kısmi):**
- 1. aşama: sabit kodlu koşul ve homeostatik döngü.
- 2. aşama: koşul bireyin geçmişini taşıyan bir duruma bağlı. Örnek: bakteri kemotaksisi (integral geri besleme). Physarum'un dönemsel olayları önceden kestirmesi 2 ile 3 arasında.

**Tutumluluk kuralı:** Modele ya da simülasyona yeni yapı yalnızca üç koşulla eklenir:
- ön kayıtlı bir öngörü tutmamışsa,
- ekleme yeni ve sınanabilir bir öngörü getiriyorsa,
- öngörü sınamadan önce kayda geçmişse.

Değişiklikler önceden kilitlenmiş bir sınıflama ölçütüyle sınıflanır. Yeni yapı en ağır sınıftadır.

**Simülasyon (yalnızca soruların gerektirdiği kadarı):**
- Her birim tek bir küçük yinelemeli kontrol ağıyla yönetiliyor. Bu ağ algılama, karar ve eylemi birlikte yapıyor; birimin içinde fiziksel bölmeler yok.
- Birim her adımda kendi enerji değişimini bir iç duyu girdisi olarak alıyor. Bu girdi anlık ve gürültüsüz.
- Birimin bir tahmin modülü (B) var: bir sonraki duyu girdisini tahmin ediyor. Bu tahmin birimin bakım maliyetini ya da metabolizmasını değiştiremiyor.
- Dış işaretlerin güvenilirliği bir ortam parametresi olarak ayarlanabiliyor.

### Olgular (bizim okumamız; doğru okuyup okumadığımızı da denetle)

1. **Crum, Corbin, Brownell, Salovey (2011), Health Psychol 30(4):424–429.**
   - Herkes aynı 380 kcal'lik içeceği içti. Etiket ya "şımartıcı" (yüksek kalorili) ya "sağlıklı" (düşük kalorili) idi.
   - Şımartıcı etikette ghrelin içtikten sonra daha dik düştü, sağlıklı etikette neredeyse yatay kaldı. Tokluk da inanca uygundu.
   - Yorumda (Tomiyama ve Mann 2011) analizin güçsüz olabileceği belirtiliyor.
2. **Williams, Cummings, Grill, Kaplan (2003), Endocrinology 144:2765–2767.**
   - Sıçanlarda pilor kapatılınca midedeki glikoz da su da ghrelini düşürmedi. Ghrelinin çoğu mideden salgılansa da yemek sonrası düşüşü mideden sonraki bir uyarı gerektiriyor.
   - Sonraki çalışmalara göre düşüşün büyüklüğü toplam kaloriyle ilişkili ve ince bağırsak ozmolaritesi katkıda bulunuyor (Overduin ve ark. 2014).
3. **Mide esas olarak hacmi bildiriyor.** Besin türü ve miktarı ince bağırsaktaki hormon hücrelerinde algılanıyor (CCK, GLP-1, PYY, GIP).
   - Bu hücreler vagus nöronlarıyla sinaps kurup milisaniyeler içinde iletebiliyor (Kaelberer ve ark. 2018, Science; fare).
   - Ölçüm sonra kan ve karaciğerde, uzun vadede leptinle sürüyor.
4. **Birçok endokrin hücrede algılayıcı ile salgılayıcı aynı hücre:**
   - aynı hücrede: pankreas beta hücresi (glikoz), paratiroid (kalsiyum), kalp kulakçığı (gerilme, ANP), bağırsak hormon hücreleri;
   - ayrı yerlerde: kortizol (hipotalamus–hipofiz ekseni), tiroit, böbreküstü özü (sempatik sinir);
   - pankreasta ikisi bir arada: beta hücresi kendi ölçer, ama inkretin etkisi ve sefalik (yemek öncesi) insülin salınımı tepkisini uzaktan ayarlar.
5. **Sefalik faz:** besin gelmeden önce salgı ve hormon hazırlığı (Pavlov; sefalik insülin). Bir kısmı öğrenilmiş.
6. **Tat–besin öğrenmesi (Sclafani):** sindirim sonrası sinyaller bir tadın değerini öğretiyor.
7. **İş bölümü tek hücrede de var:**
   - bakteride iki bileşenli sistemler (algılayıcı kinaz ve tepki düzenleyicisi);
   - kemotaksis (algılayıcı ile motor ayrı, sinyal yayılan bir protein);
   - RNA'dan DNA–protein ayrımına geçiş (Maynard Smith ve Szathmáry 1995).

### Sorular

**S1. Kural mı, düzenleme mi, yapı mı?**
- Beklentiye bağlı önden iç düzenleme (allostaz, sefalik faz, milkshake etkisi) bu dört kuralın bir düzenlemesi olarak türetilebilir mi, yoksa yeni bir kural ya da ilke gerektirir mi?
- Türetilebiliyorsa hangi kuralların hangi bileşimiyle?
- "Kural", "kapasite" ve "simülasyondaki yapı" ayrımı bu durumda tutarlı biçimde uygulanabiliyor mu, yoksa ayrımlardan biri bir kaçamağa mı dönüşüyor?

**S2. Tahminin değeri.**
- Önden tahminin uyumsal değeri hangi koşullara bağlıdır?
- İç ölçümün gecikmeli, gürültülü ya da kaba olması bu değeri nasıl etkiler?
- Ölçüme gürültü eklemek ile gecikme eklemek aynı soruyu mu sınar? Sınamıyorsa her biri neyi sınar?
- İç duyunun anlık ve gürültüsüz olduğu bir simülasyonda önden düzenleme ortaya çıkabilir mi?

**S3. Ölçüm ile eylemin ilişkisi.**
- Milkshake bulgusu "ölçümden önce eylem" mi, "ölçüm ile tahminin birleşmesi" mi, yoksa başka bir şey mi gösteriyor?
- İçtikten sonraki tepkinin bir süre beklentiye uyup sonra ölçümle düzeltildiği düşüncesini deney destekliyor mu, yoksa bu bir öngörü mü?
- Düzeltmenin her zaman tam olacağını varsaymak için gerekçe var mı?

**S4. Olguların okunuşu.**
- Olgular 1–7'yi doğru mu okuyoruz? Abartı ya da eksik var mı?
- Crum ve ark. 2011'in tekrarlanma durumunu biliyor musun? Bildiğin kaynakları yaz; künyeleri kendimiz doğrulayacağız.
- Ghrelin düşüşünün mideden sonraki sinyale bağlı olması önceden beklenebilir miydi, yoksa gerçekten şaşırtıcı mıydı?

**S5. İş bölümünün sırası.**
- "Algılayıcı ile etkileyici önce aynı birimde, sonra ayrı ve sinyalle bağlı" sırası evrimsel olarak savunulabilir mi?
- Bu iş bölümü organellerden önce protein düzeyinde mi başlıyor?
- Bu sıranın karşı örnekleri var mı?

**S6. Deneyimsiz birey.**
- İçeceği hiç tatmamış biri, kalori kavramına sahip olan ya da olmayan biri, bu deneyde nasıl bir tepki verirdi?
- Bu soru sınanabilir bir öngörüye dönüştürülebilir mi? Modelin kurallarına (D'den gelen öncül, B'nin öğrenmesi) bağlanabilir mi?

**S7. Tutumluluk.**
- Simülasyona ortam parametresi olarak bir "iç duyu gürültüsü" ya da "gecikme" eklemek (varsayılanı 0) modele yeni yapı eklemek sayılır mı?
- Bu, tutumluluk kuralını örtük biçimde delmenin bir yolu olabilir mi?
- Ayrım nerede çizilmeli?

**S8. Katalogda olmayan bir bağ var mı?** Bu konuların, bizim yazmadığımız bir biçimde başka bir varsayımı ya da ölçüyü etkilemesi. Örnek: simülasyonda birimlerin kararlarını iç duyuya dayandırma derecesi ile bir iç duyu gürültüsü arasındaki ilişki.

**Önceden yazılı karar kuralları.**
- Hiçbir öneri otomatik uygulanmaz; değerlendirme belgeye yazılır.
- "Yeni kural gerekir" ya da "yeni yapı gerekir" yanıtı modele hemen ekleme getirmez. Ekleme tutumluluk kuralına bağlıdır ve karar kullanıcınındır.

---

## Mesaj 2

Aşağıda aynı sorulara kayıtlı yorumlarımız var. Bunları Mesaj 1'deki kendi yanıtınla karşılaştır. Nerede ayrıştığımızı, hangi yorumumuzun yanlış, eksik ya da aşırı olduğunu yaz. Uyuştuğumuz yerlerde gerekçemizin zayıf olduğu bir nokta varsa onu da belirt.

**Y1 (S1).**
- Yeni ana kural gerekmiyor. Önden düzenlemenin üç parçası şöyle eşleniyor:
  - A: kendini sürdürme, enerji bütçesinin homeostatik düzenlemesi;
  - B: tahmin modeli ve hata;
  - D: deneyim yokken tahmini taşıyan öncül.
- İzleri modelde zaten var: İ2 "hedef ya da beklenti", 2. aşamada önceden kestirim.
- Eksik olan kuramda değil, simülasyonda: birimin kendi metabolizmasını önden ayarlayacağı bir çıkış kanalı. Bu kanal eklenirse en ağır sınıfta yeni yapı olur.

**Y2 (S2).**
- Önden tahmin ancak ölçüm gecikmeli ya da gürültülü olduğunda değer kazanır. Ölçüm anında ve kusursuzsa tahmine gerek yoktur.
- Gürültü ile gecikme ayrı şeyler sınar:
  - **Gürültü** tahmini durum kestirimi için değerli kılar (işaret ile ölçümün Bayesçi birleşmesi). Ağ bunun yerine ölçümleri zaman içinde ortalamayı da öğrenebilir.
  - **Gecikme** önden eylemi anlamlı kılar. Milkshake etkisi (besin gelmeden hormonun değişmesi) ancak gecikmeyle anlam taşır.
- Usul uyarısı: ortam ölçüme kusur eklemeden ileri besleme sınanırsa olumsuz sonuç bilgi taşımaz.

**Y3 (S3).**
- Deney "ölçümden önce" değil, "ölçümle birlikte" diyor. İki grupta besin, dolayısıyla ölçüm, aynıydı; beklenti ölçümün üstüne eklendi.
- "Bir süre sonra ölçümle normale döner" deneyde ölçülmedi; bu bir öngörü. Bildiğimiz kadarıyla ölçüm içtikten ~30 dakika sonra bitiyor (doğrulanacak).
- Düzeltmenin tam olacağını varsaymıyoruz. Karşı düzenleyici yeme bunun tersine işaret ediyor.
- Hormon tepkisi bir karar değil, karar devrelerinin kazancını ve eşiğini ayarlayan bir sinyal.

**Y4 (S4).** Ghrelin bulgusu geriye bakınca mantıklı, ama önceden beklenen sonuç değildi.
- Endokrinolojinin en iyi bilinen örneklerinde algılayan ile salgılayan aynı hücre. Araştırmacıların yerel ölçüm beklemesi saf değildi.
- "Mide tasarımı gereği ölçemez" gerekçesi tek başına yetmiyor, çünkü mide bazı besinleri algılayabiliyor.
- Daha iyi gerekçe: mide bir bekleme haznesi, bedene neyin girdiğini emilim belirliyor.
- İlginç olan, sinyal kaynağı ile ölçüm noktasının ayrılması.

**Y5 (S5).**
- Sıra genel olarak "aynı birimde → ayrı ve sinyalle bağlı" yönünde. Bu sıra akla yatkın ama doğrudan gösterilmiş değil.
- İş bölümü protein düzeyinde, tek hücrede başlıyor (iki bileşenli sistemler, kemotaksis).
- Organeller mekânsal bölme, çok hücrelilik hücreler arası uzmanlaşma ekliyor.
- Simülasyonda birim içi iş bölümünün fiziksel karşılığı yok. Öncülü, evrilmiş kontrol ağlarında işlevsel modülerlik olarak ölçülebilir (Kashtan ve Alon 2005; Clune ve ark. 2013; doğrulanacak).

**Y6 (S6).** Beklenti üç kaynaktan gelir:
- Kavramsal bilgi: varsa etiket yine işler; yoksa, örneğin küçük bir çocukta, işlemez.
- Benzer yiyeceklerden genelleme.
- Doğuştan gelen eğilim, örneğin tatlıya yönelim (D'den gelen öncül).

Öngörü: aynı etiket tanıdık ve yeni bir tatla verilir. Yeni tatta önden tepki zayıftır ve tat–besin eşleşmeleriyle güçlenir. Model dilinde: deneyim yokken tahmini D ve genelleme taşır, sonra B devralır.

**Y7 (S7).**
- Varsayılanı 0 olan bir ortam parametresi (σ, k) modele yeni yapı sayılmaz; çevrenin bir özelliğidir. Altyapıdaki dış işaret güvenilirliği ızgarasının iç duyudaki karşılığıdır.
- Önden ayar kanalı yeni yapıdır. Ancak σ ya da k ile yazılmış ön kayıtlı bir öngörü tutmazsa gündeme gelir.
- Ölçüt maliyet değil, öngörünün tutmamasıdır.

**Y8 (S8).** Bulduğumuz aday bağ: iç duyu gürültüsü, birimlerin kararlarını iç duyuya dayandırma derecesini doğrudan değiştirir. Bu yüzden birimlerin iç duyuya dayanma derecesini kullanan her ölçü ya da yorum σ'ya bağlanır. Bu bağ henüz katalogda değil.

Öngörü taslağı: σ arttıkça B'li birimler işaretlere daha çok, iç duyuya daha az dayanır.

(Simülasyonun şimdiye kadarki sonuçları bu incelemenin dışında tutuluyor.)

**Senden istenen.**
1. Y1–Y8'in her biri için: uyuşma, ayrışma ya da düzeltme, kısa gerekçeyle.
2. Bizim gözden kaçırdığımız, kuramı zorlayan en güçlü karşı argüman.
3. Kurduğumuz aday öngörülerden (σ, k, kanal, yeni tat, modülerlik) en bilgilendirici olanı ve gerekçesi.
