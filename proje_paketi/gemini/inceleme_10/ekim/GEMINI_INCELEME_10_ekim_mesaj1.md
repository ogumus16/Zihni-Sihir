Aşağıda bir yapay yaşam deneyinin, ana evrim koşularından sonra gerekirse yapılacak bir ek sınamasının tasarımı var. Bazı yerlerinde birden çok yazım mümkün; seçenekleri yan yana yazdım. Hangisinin yürürlükte olduğunu ve hangisini önerdiğimizi bilerek söylemiyorum; yanıtından sonra ikinci bir iletide göndereceğim. Yalnızca bu metne ve kendi bilgine dayan, araç kullanma. Metinde bulunmayan bir bilgiye ihtiyaç duyarsan tahmin etme, eksik olduğunu yaz.

# 1. Deney

**Canlılar ve eksen.** Izgara üzerinde yüzen canlılar tek noktalı, durağan bir kimyasal kaynaktan besleniyor. Yön algıları yok. Her canlıyı küçük bir yinelemeli ağ yönetir: girdiler (organik madde, kimyasal, sıcaklık, atık, ışık, enerji düzeyi, son enerji değişimi), 4 iç birim (h), çıkışlar (yuvarlanma, uyku). λ, algının sayım ölçeği: küçük λ daha gürültülü duyu demek. Izgara: 1/1024, 1/256, 1/64, 1/16, 1/4, 1, 4. Kaynak mağarada olduğu için ışık girdileri bilgi taşımaz, yalnızca gürültüdür.

**Evrim.** Eşeysiz üreme; yavru ebeveynin genomunu alır, 122 genin her birine sd 0,05 normal mutasyon eklenir. Ağırlıklara sınır yok. Ağırlıklar yaşam içinde de değişebilir (plastisite); hızı bir gendir ve 0'dan başlar. Ana evrim ≥ 1 milyon adım, ~900–2200 kuşaktır.

**ΔF.** Evrimden önce ölçülür: bir evrim stratejisiyle (ES) bulunan en iyi bellekli genomun, en iyi belleksiz genoma göre kazanç üstünlüğü (seyrek gölette, 100 klon, üreme yok). Koşul başına dört ES takımı var, yani dört bellekli ES genomu.

**G_tam, G_zaman, M_zaman.** G_tam: bir genomun ya da nüfus örneğinin bu standart sınamadaki net enerji üretimi. G_zaman: aynı sınama, ama iç birimler ve enerji değişimi girdisi her adım sıfırlanıyor. **M_zaman = (G_tam − max(G_zaman, 0)) / G_tam.** En çok 1; G_tam ≤ 0 ise tanımsız. **M_d:** aynı ölçü, yaşam içi ağırlık değişimi dondurulmuşken.

**Δ, istila uygunluğu.** Bir genomla dengeye gelmiş kalabalık gölete az sayıda öbür genomdan birey konur; soyunun büyümesi, aynı yolla konan yerleşik soyunkiyle karşılaştırılır. Düzeneğin eski biçiminde Δ (bellekli istilacı, belleksiz yerleşik) yedi λ'nın hepsinde eksiydi, ΔF ise hepsinde artı. Yeni biçimde ikisi de henüz ölçülmedi.

**İki öngörü.** *Ana öngörü:* evrimleşen M_zaman, ΔF ile sıralı artar. *Rakip öngörü:* Δ < 0 olan λ'da evrimleşen M_zaman ~0'dır (bellek kalabalıkta elenir). Δ > 0 olan λ'da rakip kayıp öngörmez.

# 2. Ekim sınaması

**Ne zaman:** ana evrimde ΔF > 0 olan koşullarda bellek görülmezse.

**Soru:** neden görülmedi? (1) evrim belleğe ulaşamadı; (2) seçilim belleğin aleyhine; (3) mutasyon biriktiği için bellek korunamadı; (4) yaşam içi ağırlık değişimi belleği örttü.

**Bütün seçeneklerde ortak olan:** nüfus bu kez bellekli ES genomuyla başlatılır (600 klon) ve ana evrimle aynı uzunlukta evrilir. λ başına 12 koşu: dört ES genomu × üç tohum. En çok üç λ. Ağırlık değişimi ve sınırsız ağırlıklar ana evrimdeki gibi. Genomlar yedi ara noktada ve sonda saklanır. Bütçe sınırı 40 hesap birimi; λ başına ~4–12 birim.

**Koşunun sınıfı:** var (M_zaman > 0,10); örtülü (M_zaman ≤ 0,10, M_d > 0,10); yok (ikisi de ≤ 0,10). **Hüküm:** ≥ 9 koşu "var" → korundu; ≥ 9 koşu "yok" → kayboldu; öbürleri ayırt edilemedi. Sınıf, nüfustan örneklenen bireylerin birlikte konduğu **karışık bir göletin** M_zaman'ından okunur.

# 3. Bildiğimiz olgular

**Nötr yürüyüş.** ES genomu yerine, elimizdeki bellekli bir başlangıç genomuna seçilimsiz mutasyon eklenir (K kuşak, gen başına sd 0,05·√K) ve genom standart sınamada ölçülür. Yalnızca **bellek yolunun** genleri yürür: bellekli ailede serbest, belleksiz ailede sıfır olan 67 gen (iç birimlerin girdi ve geri besleme ağırlıkları, zaman sabitleri, eğilimleri, çıkışa ağırlıkları; bir de enerji değişimi girdisinin çıkışa ağırlıkları). Genomun kalanı sabit. Başlangıç genomu ve K başına 16 yürüyüş; küçük gölet, genom başına üç sınama tohumunun ortalaması:

| Başlangıç genomu | Başlangıçta M_zaman | K | Yaşayan (G_tam > 0) | M_zaman > 0,10 | M_zaman > 0,80 | G_tam / başlangıç, ortanca | G_tam başlangıcın onda birinin altında, ama M_zaman > 0,10 | Yaşıyor, M_zaman ≤ 0,10 |
|---|---|---|---|---|---|---|---|---|
| λ = 1/256, kısa aramayla bulunmuş | 0,96 | 300 | 16/16 | 15 | 10 | 0,33 | 3 | 1 |
| | | 1000 | 16/16 | 14 | 12 | 0,30 | 0 | 2 |
| λ = 1/16, el yazımı 1 | 1,00 | 300 | 14/16 | 14 | 14 | 0,52 | 1 | 0 |
| | | 1000 | 15/16 | 15 | 15 | 1,25 | 0 | 0 |
| λ = 1/16, el yazımı 2 | 0,86 | 300 | 15/16 | 12 | 10 | 0,89 | 0 | 3 |
| | | 1000 | 15/16 | 15 | 11 | 2,46 | 0 | 0 |

- Yaşayan 91 genomun 85'inde M_zaman > 0,10. İşlev ise iki λ'da ters yönde değişiyor: 1/256'da ortanca üçte bire iniyor, 1/16'da 1000 kuşakta artıyor. 1/16'nın el yazımı genomları eniyilenmemiş ve kazançları düşük (0,003–0,004; 1/256'da 0,045); rastgele değişiklik onları sık sık iyileştiriyor.
- Yalnızca bellek yolu yürüdüğünde G_zaman yapı gereği değişmez: sıfırlama, yürüyen genlerin etkisini zaten siliyor. Bu yüzden yürüyüşte M_zaman yalnızca G_tam'a bağlıdır; M_zaman > 0,10 demek, G_tam'ın G_zaman'ın 1,11 katından büyük olması demektir. G_zaman ≤ 0 ise yaşayan her genomda M_zaman = 1'dir.
- Sınır: üç başlangıç genomu, iki λ. ES genomlarında ölçülmedi; onlar eniyilenmiş olduğu için bozulma daha belirgin olabilir; belleksiz yedek davranışı olan bir genom farklı olabilir.

**Rastgele vericili kol.** Seçilimi kapatmanın başka bir yolu, yavrunun genomunu ebeveynden değil rastgele bir canlıdan almaktır. Bu motorda bir kip olarak var, ama yeni motor sürümü ister ve mutasyonu soy boyunca başka hızda biriktirir: gerçek soyda kuşak ebeveynin yaşıdır, bu kolda nüfusun devir süresidir. Oyuncak nüfusta gen başına birikimin oranı (kol / gerçek soy): sabit ölüm ve hemen üreme 0,99; üremeden önce 500 adım bekleme 1,41; sabit ömür 0,76. Eski biçimin ölçümlerinde iki sürenin oranı çoğu λ'da 0,8–1,2, bellekli genomla λ = 4'te 0,30. Ayrıca iç durumlar ve enerji havuzları genomla birlikte karıştırılmaz.

**Nötr gen.** Her genomda davranışa hiç girmeyen bir gen var. Kuşak sayısı K koşunun demografisinden kestirilir; nötr genin birikimi (beklenen kare uzaklık 0,0025·K) bunu bağımsız denetler. Denetim: 12 koşunun ortalaması beklenenin üçte biri ile üç katı arasındaysa K kabul. Yanlış alarmı 0,02; 3,25 katlık bir hatayı 0,52–0,63 olasılıkla yakalar.

**Gen uzaklığı oranı.** Bellek yolunun genlerinin başlangıçtan kareli uzaklığı, nötr beklentiye (0,0025·K) bölünür. 1 dolayı seçilim yok; belirgin küçük: korunuyor; büyük: yönlü değişim. Moleküler evrimdeki dN/dS'nin karşılığı. 67 gen × 12 bağımsız koşuda benzetim (korunan bir gende birikim nötrün onda biri; hangi genin korunduğu rastgele):

| Korunan genlerin payı | Oranın %90 aralığı |
|---|---|
| 0 | 0,92–1,08 |
| yarısı | 0,44–0,66 |
| dörtte üçü | 0,24–0,42 |

**On iki koşu dört genomdan geliyor.** Gerçek korunma oranı 0,5 iken "korundu" (≥ 9) deme olasılığı, aynı genomdan gelen koşuların benzerliğine (ICC) bağlı: ICC 0 / 0,2 / 0,5 / 0,9 iken 0,07 / 0,11 / 0,16 / 0,26. Gerçek oran 0,9 iken 0,97 / 0,95 / 0,92 / 0,94.

**Karışık nüfus.** Bellek yolu, göletteki canlıların ~%11'inde sağlamsa karışık göletin M_zaman'ı 0,10'u aşabilir. Seçilim yokken tek bir soyun belleği koruma oranı 0,25'e indiği anda koşunun "var" çıkma olasılığı (Wright–Fisher nüfusu): 200 canlıda K = 300 / 1000 / 2000 için 0,55 / 0,35 / 0,31; 500 canlıda 0,72 / 0,48 / 0,40.

# 4. Seçenekler

## S1. "Korundu / kayboldu" hangi ölçüyle okunsun?

| Seçenek | |
|---|---|
| a | M_zaman > 0,10, tek başına |
| b | Eşik aynı; yanında G_tam / başlangıç ve yaşayan sayısı raporlanır, hükme girmez |
| c | Ölçü değişir: belleğin katkısı G_tam − G_zaman, başlangıçtaki katkıya oranla; eşik konur |
| d | Başka |

## S2. Mutasyonun tek başına yapacağı bozulma neyle karşılaştırılsın?

| Seçenek | |
|---|---|
| a | Nötr yürüyüş, yalnızca bellek yolu yürür, genomun kalanı sabit |
| b | Nötr yürüyüş, bütün genler yürür |
| c | a birincil, b yanında |
| d | Rastgele vericili evrim kolu (yeni motor sürümü; iki kol adımla değil nötr genin birikimiyle eşlenir) |
| e | Motoru değiştirmeyen başka bir karşılaştırma: hangisi? |

## S3. Bellek kaybolduysa hangi cümle?

"Hızlı kayboldu": nötr yürüyüşte genomların dörtte üçünün belleğini hâlâ koruduğu anda ekim koşularının ≥ 9'unda "yok".

| Seçenek | Cümle |
|---|---|
| a | "Bellek, mutasyonun tek başına bozacağından hızlı kayboldu: seçilim aleyhine. Rakip desteklenir" |
| b | "Bellek, yalnızca mutasyonla açıklanamayacak biçimde kayboldu; seçilim belleksiz davranışı öne geçirdi. Doğrudan aleyhine mi, yoksa başka yol iyileştiği için mi, ayrılmadı." Rakip hakkında: Δ < 0 olan λ'da "desteklenir"; Δ > 0 ise "bu λ'da tutmadı"; Δ ölçülmediyse cümle yok |
| c | Yalnızca "kayboldu"; nedeni hakkında cümle kurulmaz |
| d | Başka |

## S4. Bellek korunduysa "seçilim koruyor" ne zaman denir?

| Seçenek | |
|---|---|
| a | **Geç an:** nötr yürüyüşte genomların en çok dörtte birinin belleğini koruduğu ilk anda da ≥ 9 koşu "var" ise. Böyle bir an koşu süresinde hiç gelmeyebilir; o zaman cümle kurulmaz |
| b | **Gen uzaklığı oranı < 0,5** ise; değilse "henüz bozulmamış olabilir" |
| c | İkisi de sağlanırsa |
| d | Başka |

## S5. Sınıfların boşlukları

| Konu | a | b |
|---|---|---|
| G_tam ≤ 0 olan koşu | "yok" sayılır | "okunamaz" sayılır |
| "var" + "örtülü" ≥ 9, ama tek başına hiçbiri ≥ 9 değil | "ayırt edilemedi" | "bellek genomda duruyor" |
| Erken anda "kayboldu", sonda "korundu" | "kayıp görülmedi" | "ayırt edilemedi" |
| Sayılar | yalnızca toplam | genom başına da |

## S6. Bütçe aşılırsa hangi λ kalsın?

| Seçenek | |
|---|---|
| a | Δ'sı en eksi olan |
| b | Δ ölçüldüyse en eksi olan; ölçülmediyse ΔF'si en yüksek olan |
| c | Başka |

## S7. Belleğin değişimi seçilimden mi, aktarımdan mı?

Dört pencerede (~25–55 kuşak) soy etiketiyle betimsel ayrıştırma: *seçilim terimi* = ataların, torun sayısıyla ağırlıklı değeri − nüfusun ortalaması; kalanı aktarım. Ölçüm, 100 atanın birlikte konduğu karışık göletle yapılabiliyor; atalar tek tek ölçülürse bütçe aşılıyor.

| Seçenek | |
|---|---|
| a | Terimler karışık göletlerin M_zaman'larıyla |
| b | Terimler G_tam ve G_zaman ortalamalarıyla (toplanabilir büyüklükler), M_zaman sonda türetilir |
| c | Yapılmasın |

## S8. İstila ne söyler?

Bellek korunduysa: her ekim koşusunun son nüfusu, bir ana evrim koşusunun belleksiz nüfusuyla iki yönlü istilaya sokulur (12 çift, mutasyon kapalı). İki nüfus ayrı başlangıçlardan geldi; bellek dışındaki genleri de farklı.

| Seçenek | Bellekli girer, belleksiz giremezse |
|---|---|
| a | "Bellek kalabalıkta değerli; ana evrim ona ulaşamadı" |
| b | "Bellekli soy üstün; üstünlüğün bellekten geldiği gösterilmedi" |
| c | b, artı üçüncü kol: aynı ekim nüfusunun bellek yolu sıfırlanmış hâli (λ başına ~0,6–0,8 birim) |
| d | Başka |

## S9. Nötr yürüyüşte hangi genler?

Işık girdilerinin iç birimlere giden 8 ağırlığı "bellek yolu" tanımının dışında: aramada her iki ailede de sıfır tutuluyorlar. Ekimde ise mutasyona açıklar ve iç birimlere gürültü taşıyabilirler. (a) dışarıda kalsın; (b) yürüyüşe eklensin (bedeli yok).

# 5. Yanıt biçimi

S1–S9'un her biri için **önce seçimini yaz**, sonra en çok üç cümle gerekçe, sonra "kararımı şu bulgu değiştirirdi". Hiçbir seçenek uygun değilse kendi seçeneğini yaz. Ayrıca şu dördünü açıkça yanıtla:

- **S1'de:** M_zaman, işlevin büyük bölümü kaybolduğunda da 0,10'un üstünde kalıyorsa korunma hangi ölçüyle okunmalı?
- **S2 ve S3'te:** genomun kalanı sabitken "seçilim aleyhine" cümlesi kurulabilir mi; motoru değiştirmeyen daha iyi bir nötr karşılaştırma var mı?
- **S4'te:** gen uzaklığı oranını ve 0,5 eşiğini K'nın hatası, aynı koşudaki bireylerin ortak soyu ve yönlü seçilim yanıltır mı?
- **S8'de:** istiladan bellek hakkında ne söylenebilir?

- **S10.** Katalogda olmayan bir bağ var mı? (Katalog burada bu iletide yazılı ilişkilerdir. Ortak tasarıma itirazın varsa buraya yaz.)

Sonunda dayandığın kaynakları yazar, yıl ve dergiyle listele; emin olmadığın künyenin yanına "emin değilim" yaz.
