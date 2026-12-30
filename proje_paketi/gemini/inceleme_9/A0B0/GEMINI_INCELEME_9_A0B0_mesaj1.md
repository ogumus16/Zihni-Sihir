Aşağıda bir yapay yaşam deneyinin, evrim koşularından önce karara bağlanacak ölçütleri var. Her maddede sorunu, bildiğimiz olguları ve seçenekleri yazdım. Bizim önerimizi bilerek yazmadım; yanıtından sonra ikinci bir iletide göndereceğim. Yalnızca bu metne ve kendi bilgine dayan, araç kullanma. Metinde bulunmayan bir bilgiye ihtiyaç duyarsan tahmin etme, eksik olduğunu yaz.

# 1. Deney

**Canlılar ve eksen.** Izgara üzerinde yüzen canlılar tek noktalı, durağan bir kimyasal kaynaktan besleniyor. Yön algıları yok; kaynağa yaklaşmak için zamansal karşılaştırma gerekir. Her canlıyı küçük bir yinelemeli ağ yönetir: girdiler (kimyasal, sıcaklık, atık, enerji düzeyi, son enerji değişimi), 4 iç birim (h), çıkışlar (yuvarlanma, uyku). Bağımsız değişken λ, algının sayım ölçeği: küçük λ daha gürültülü duyu demek. Izgara: 1/1024, 1/256, 1/64, 1/16, 1/4, 1, 4.

**ΔF, belleğin uyum değeri.** Evrimden önce, her λ'da ölçülür. İki genom ailesi: bellekli ve belleksiz (iç birim bağlantıları ve enerji değişimi girdisi yapısal olarak sıfır). Her ailenin en iyi genomu bir evrim stratejisiyle (ES) aranır. ΔF = (G_bellekli − max(G_belleksiz, 0)) / G_bellekli. G, standart sınamadaki net enerji üretimi: neredeyse boş bir gölette 100 klon, üreme kapalı, 3000 adım. ΔF, 12 bağımsız tohumla ve %90 aralıkla verilir.

**M_zaman.** Bir genomun kazancının, iç birimler ve enerji değişimi girdisi her adım sıfırlandığında kaybolan payı. En çok 1. **M_h:** yalnızca iç birimler sıfırlanır.

**Ana öngörü (Ö).** *Evrimleşen M_zaman, evrimden önce ölçülen ΔF ile sıralı olarak artar. Belleğin değeri olmayan koşullarda (N ve E3) M_zaman eşdeğerlik sınırı içinde sıfırdır.* Evrim yaklaşık 2000 kuşak sürer; koşul başına en az 20 bağımsız koşu.

**Koşullar.** N: kimyasal bütün dipte eşit (denetim). E3: ΔF'sinin üst sınırı, en yüksek ΔF'nin %10'unun altında kalan en yüksek λ. L3: λ = 4 (yazıldığında "ΔF'nin en yüksek olması beklenen uç" diye gerekçelendirilmişti). L1 ve L2: E3 ile L3 arasında, ΔF'si en yüksek ΔF'nin 1/3'üne ve 2/3'üne en yakın λ'lar; ikisi aynı noktaya düşerse L1 bir alttakini alır. Koşullar ΔF'ye göre sıralanır; birincil sınama tek yönlü eğilim testi (Jonckheere–Terpstra, α = 0,05).

**Yorum ağacı.** (a) M_zaman ΔF ile artıyor: Ö tuttu. (b) ΔF > 0 olan koşullar var, M_zaman artmıyor: Ö desteklenmedi; ardından ayrı bir sınama, ES'in bellekli genomuyla başlatılan nüfusta belleğin korunup korunmadığına bakar. (d) N ya da E3'te M_zaman sınırı aşıyor: çürütür. Bir (c) dalı daha var; ayrı ele alınıyor, burada sorulmuyor.

**Ön koşul.** Evrimden önce L3'te bellekli ve belleksiz genom 100'er klonla, üremeli bir gölette yarışır (üç gölet, 20 000 adım). Bellekli–belleksiz büyüme hızı farkı v, üç gölette de aynı genomun kendisiyle yarışındaki en büyük |r|'yi (eşik e) aşmalı. Kural: "Sağlanmazsa evrime geçilmez; durum incelenir ve karar yeni bir kayıtla verilir." Gerekçesi: "sınama gücü baştan zayıflar."

**Ölçümlerin sırası.** *İlk ölçüm* düzeneğin eski biçimiyle yapıldı ve bitti (iç gürültü yok, ağırlık sınırı yok, yavru boş bellekle doğuyor). *Birincil ölçüm* yeni biçimle yapılacak (iç gürültü var, ağırlıklar sınırlı, yavru ebeveynin iç durumunu paylaşıyor). İkisinin arasında tek etken değiştiren ara ölçümlerden oluşan bir **zincir** var. Kararlar birincil ölçümün sonucu yokken verilecek, ama ilk ölçüm ve aşağıdaki tanılar görüldü. Her karar "tanılar görüldükten sonra" damgası taşıyacak ve eski biçim yeni biçimle birlikte raporlanacak.

# 2. Bilinen sonuçlar (hepsi ilk ölçümün genomlarıyla)

**Tablo 1**

| λ | ΔF [%90] | M_zaman | Üremeli yarış, üç gölet | Δ, belleksiz yerleşiğe bellekli istilacı [%90] | Denge nüfusu, bellekli / belleksiz | Takılı pay, bellekli |
|---|---|---|---|---|---|---|
| 1/1024 | 0,105 [0,077; 0,134] | 0,919 | belleksiz kazandı | −0,49 [−0,57; −0,41] | 485 / 499 | 0,03 |
| 1/256 | 0,367 [0,330; 0,402] | 0,999 | belleksiz kazandı | −1,44 [−1,59; −1,30] | 461 / 496 | 0,07 |
| 1/64 | 0,423 [0,388; 0,454] | 0,932 | belleksiz kazandı | −4,19 [−4,45; −3,93] † | 336 / 493 | 0,08 |
| 1/16 | 0,332 [0,306; 0,358] | 0,877 | belleksiz kazandı | −3,70 [−3,92; −3,48] † | 205 / 501 | 0,19 |
| 1/4 | 0,252 [0,217; 0,291] | 0,975 | belleksiz kazandı | −1,45 [−1,60; −1,31] | 207 / 480 | 0,15 |
| 1 | 0,261 [0,240; 0,281] | 0,971 | ayırt edilmedi | −0,30 [−0,46; −0,15] | 211 / 476 | 0,18 |
| 4 | 0,238 [0,205; 0,268] | 0,987 | belleksiz kazandı | −2,60 [−2,73; −2,47] | 340 / 475 | 0,74 |

- **Δ (istila uygunluğu):** belleksiz 200 klonla dengeye gelmiş gölete az sayıda bellekli birey konur; 1000 adımda soyunun, aynı yolla konan belleksiz soya oranının doğal logaritması. † İstilacı çoğu kez tükendiği için büyüklük tabana dayanıyor; işaret geçerli.
- Belleksiz istilacı, bellekli yerleşiğe altı λ'da giriyor; 1/1024'te 1000 adımda ayırt edilmedi.
- Yarışlarda bellekli pay, 1/64 ile 1 arasında nüfus seyrekken 0,56–0,72'ye çıkıyor, kalabalıkta geriliyor.
- E3 kurulamadı: hiçbir λ'da ΔF yeterince küçük değil.
- **Takılı pay:** duvara dönük olduğu için yürürken yerinde kalan uyanık canlı oranı, kalabalık dengede (tek tohum). Belleksizde her λ'da 0,03–0,04.
- Her λ'da en iyi bellekli genom, elle yazılmış bir stratejiden başlatılan ES'ten geldi; rastgele başlangıç hiçbir λ'da en iyi olmadı.

**Tanılar**
- *Bölünmede belleği silmek:* standart sınamada ΔF yedi λ'da da düştü (değişim 1/256'da −1,26, 4'te −0,68).
- *Yavruya belleği kopyalamak:* üremeli yarışta hiçbir λ'da sonuç bellekli lehine dönmedi (λ = 1 ve 4'te sınanamadı). İstilada 1/256 ve 4 ölçüldü: Δ = −1,23 [−1,34; −1,11] ve −2,69 [−2,83; −2,55]. Boş doğan yavru kaybı tek başına açıklamıyor.
- *Bellek neyi taşıyor?* Standart sınamada bölünmede iç durum silinince düşüşün 0,54–1,01'i gerçekleşiyor. Sıfır yerine genomun tipik "kal" değeri konunca bu pay en çok 0,07. Enerji değişiminin tek adımlık geçmişi λ ≤ 1/16'da ~0, λ ≥ 1/4'te 0,59–0,77 pay taşıyor; iki pay örtüşüyor.
- *Önceki bir deneyde* (başka bir ortam) evrimleşen bellek payının ortancası 0,006'ydı; aynı genomlarda yaşam içi ağırlık değişimi dondurulunca 0,128. Bu deneyin evriminde de yaşam içi ağırlık değişimi açık olacak, ΔF ölçümünde kapalı.

# 3. Maddeler

## A1. Öngörü hangi ölçüyle işlemselleştirilsin?

ΔF seyrek gölette ölçülüyor, evrim dolu gölette seçiyor. İlk ölçümde ΔF yedi λ'da da artı, Δ yedi λ'da da eksi.

| Seçenek | Ne olur |
|---|---|
| a | ΔF tek başına kalır. Ö ve koşul seçimi aynen; ek iş yok |
| b | Δ, ΔF'nin yerine geçer. Koşul seçim kuralı yeniden yazılır; Δ her λ'da eksiyse koşullar sıralanamaz |
| c | ΔF koşulları sıralar; Δ evrimden önce yazılan bir **rakip öngörü** olur. Birincil ölçümde istila koşusu ister (~6–16 hesap birimi; zincirin bütçesi 200, işlere ayrılan ~130–137) |
| d | Koşullar ΔF ve Δ ile birlikte, iki eksenli seçilir. Yeni kural, yeni eşikler, daha çok koşul |

Δ'nın sınırı: seyrek sınamada eniyilenmiş tek bir genomun istilasıdır; kalabalığa uygun başka bir bellekli genom farklı sonuç verebilir.

c seçilirse okuma tablosunun taslağı:

| Evrimde | Okuma |
|---|---|
| M_zaman ΔF ile artıyor; Δ < 0 olan koşullarda da > 0 | Ö tuttu; ES genomunun istilası evrimi öngörmüyor |
| M_zaman artmıyor; Δ < 0 olan koşullarda sınır içinde ~0 | Ö desteklenmedi, rakip tuttu |
| M_zaman ΔF ile değil Δ ile sıralı | Rakip tuttu |
| ΔF ve Δ koşulları aynı sıraya diziyor, işaretleri aynı | Ayrım yapılamaz; evrimden önce bilinir |

## A2. Ön koşul evrimi durdurmalı mı?

Birincil ölçümde yarış da ilk ölçümdeki gibi çıkarsa bugünkü kural evrimi başlatmaz.

| Seçenek | Ne olur |
|---|---|
| a | Kural kalır. Geçmezse durum incelenir, yeni kayıt yazılır; bu karar sonuç görülmüşken verilir |
| b | Durdurucu olmaktan çıkar; yarış ve Δ evrimden önce raporlanır. Evrim bütçesi, ΔF'nin öngörüsünün tutmayabileceği bilinerek harcanır |
| b+ | b, üç koşulla: (1) A1 tablosunun ikinci satırında rakip için "tuttu" yerine "uyumlu, ama desteklenmiş sayılmaz" yazılır; (2) bellekli genomla başlatılan nüfusta belleğin korunup korunmadığı sınaması, ölçütü ve bütçesiyle evrimden önce yazılır; (3) "eski kurala göre evrim başlamazdı" cümlesi sonuçla birlikte raporlanır |
| c | Geçmezse önce iki koşullu küçük bir evrim koşusu. M_zaman'a bakılırsa ana öngörünün körlüğü o koşullarda bozulur |

## A3. Geçilemeyen gölet

Kendisiyle yarışta bir etiket erken tükenirse ya da yarış çok uzun sürerse e, ölçülebilecek en büyük v'yi aşıyor. Bir tanıda λ = 4'ün altı göletinden beşi, λ = 1'in altısı böyleydi.

| Seçenek | Ne olur |
|---|---|
| a | Böyle bir gölet varsa sonuç "geçmedi" değil "sınanamadı"; aynı λ'nın Δ'sı okunur, ölçülmediyse sınırlılık yazılır, yineleme yok |
| b | Kural kalır; geçilebilirlik gölet gölet raporlanır |
| c | Gölet sayısı artırılır; kural bütün göletlerin geçmesini istemeyi sürdürür |

Ölçüt adayı: e > ln((N − 10)/10) / (t*/1000). N: ölçüm anı t*'daki toplam canlı; 10: bir grubun sayılabildiği en küçük nüfus.

## A4. Üç göletli oybirliği kuralı

Üstünlük, sürüklenmenin standart sapması (ss) cinsinden; normal dağılımlı benzetim:

| Gerçek üstünlük | 0 | 1 ss | 2 ss | 3 ss | 4 ss |
|---|---|---|---|---|---|
| Geçme olasılığı | 0,006 | 0,10 | 0,44 | 0,81 | 0,97 |

Seçenekler: (a) kalır, güç tablosu rapora girer; (b) 12 gölet ve t aralığı, yarış başına ~4 kat süre; (c) kural kalır, ama kanıt olarak 48 dengeden ölçülen Δ esas alınır.

## A5. Üst koşul L3

λ = 4'ün iki sorunu var: ΔF orada en yüksek değil (tepe 1/64), ve bellekli genom orada duvarda takılıyor (aşağıda). L1 ve L2, tepenin 1/3'ünü ve 2/3'ünü hedeflediği için tepe λ hiç koşul olmayabilir. Sahte bir örnekte tepe koşullardayken eğilim testinin gücü 0,89, dışarıdayken 0,61.

| Seçenek | Ne olur |
|---|---|
| L3-1 | λ = 4 kalır, sınırlılık yazılır |
| L3-2 | λ = 4 kalır; ön koşul ayrıca tepe λ'da betimsel okunur. Ek bedel yok |
| L3-3 | L3 = birincil ölçümde ΔF'si en yüksek, izin verilen λ. En yüksek ölçüm seçildiği için değeri şişkin çıkar. L1 ve L2 "E3 ile L3 arasındaki" yerine "E3 ve L3 dışındaki" izinli λ'lardan seçilir |
| L3-4 | L3 = 1, sabit. Orada da geçilemeyen gölet sorunu var |

**L3-3 seçilirse L1 ve L2 için iki kural:** (p) bugünkü: aynı noktaya düşerlerse L1 bir alttakini alır; alttaki izinli değilse ne olacağı yazılı değil. (q) L1 önce seçilir; L2, kalan izinli λ'lardan 2/3'e en yakın olandır; aday kalmazsa koşul sayısı düşer. Rastgele tek tepeli profillerde çakışma ~%4, bunların yarısında "alttaki nokta" da kullanılamıyor.

## A6. Duvar sınamasının sonucuna koşullu L3 kararı

**Duvar.** Yürüyen canlının ileri hücresi göletin dışındaysa canlı yerinde kalır, yönü değişmez. λ = 4 bellekli genomu kalabalıkta bundan yararlanıyor: duvara çarpan canlının yönü rastgele yenilenince belleksize karşı kaybı 3–4 kat hızlandı, denge nüfusu 336'dan 138'e indi. Standart sınamada ΔF'ye etkisi üç λ'da ayırt edilmedi (4'te −0,008 ± 0,040).

**Sınama.** Aynı istila ölçümü iki duvarla (eski; çarpınca yüzeye paralel dönme) yedi λ'da yapılacak. D = Δ_öbür − Δ_eski. Her λ için: *yok* (D'nin %90 aralığı ±ln 1,5 içinde), *var* (yedi λ için düzeltilmiş aralık 0'ı dışlıyor), *ayırt edilemedi* (öbürleri). Ayrıca λ = 4 dışındaki altı λ'da D'nin λ ile eğilimi. λ = 4 olumlu denetimdir: orada bilinen etki (D < 0) görülmezse öbür λ'lar koşulmaz. **Bu metin, sınamanın hiçbir sonucu görülmeden yazıldı.** Sonuç geldiğinde yalnızca karşılık gelen satır uygulanacak.

Zincir eski duvarla koşulacak; "yeni duvarlı zincir" ayrı ve pahalı bir seçenek. "Pilot": bellek ölçülerine bakmadan, evrimde takılı payın artıp artmadığını izleyen küçük evrim koşusu.

| Sonuç | Biçim X | Biçim Y |
|---|---|---|
| 1. λ = 4 "var" değil | Zincir başlamaz; L3 kararı verilmez | aynı |
| 1a. λ = 4 "var", ama D > 0 | L3 ertelenir. Cümle: "etkinin yönü duvar kuralının ayrıntısına bağlı" | Zincir başlamaz, L3 ertelenir. Cümle: "duvar λ = 4'te önemli, ama bilinen yönün tersine; nedeni ayrılmadı" |
| 2. Yalnızca λ = 4 "var" | L3-3, λ = 4 dışındaki altı λ'dan; duvar sorunu gerekçeli sınırlılık olur | Aynı karar. Satırın koşulu açık yazılır: öbür altısı "yok" **ve** eğilim "yok" |
| 3. Başka bir λ ya da eğilim "var" | Sınırlılıkla kapanmaz; duvar değerlendirmesinden önce L3 kararı yok. Sonra: yeni duvarlı zincirse yedi λ'dan; eski duvarsa yalnızca "yok" λ'lardan, ikiden az kalırsa evrim tasarımı yazılmaz | Üç yol: (i) önce pilot; takılı pay artmıyorsa eski duvarla devam ve gerekçeli sınırlılık; (ii) yeni duvarlı zincir; (iii) eski duvar, yalnızca "yok" λ'lar. Yalnızca eğilim "var" ise (iii) kapalı |
| 4. "Var" yok, en az bir "ayırt edilemedi" | L3-3, λ = 4 dışından; "ayırt edilemedi" olan koşullar damgalanır; geniş sınırlılık, kapanışı pilotun sonucuna bağlı | Aynı; pilot koşulmazsa sınırlılık duvar değerlendirmesinde yazılır |
| 5. Eksik λ | "Ayırt edilemedi" sayılır; λ = 4 eksikse hiçbiri okunmaz | Aynı; ayrıca okunamayan eğilim "ayırt edilemedi" sayılır, bütünlük hatasında L3 kararı verilmez |
| Her satır | "En yüksek ΔF"nin hangi λ kümesinden alındığı yazılı değil | En yüksek ΔF izinli kümeden alınır; λ = 4 daha yüksekse yazılır. E3'ün %10'u da aynı kümeye göre |

Her satırda, birincil ölçümde seçilen bir koşulda bellekli genomun takılı payı ≥ 1/3 ise koşul "duvar duyarlı" diye işaretlenir.

## A7. λ = 4 koşullardan çıkarsa evrimde yine de koşulsun mu?

Projenin genel kuralı şöyle: ara sonuçlar görüldükten sonra bir ölçüm ya da seçim kuralı değişir ve koşul seçimi eski kuralla farklı çıkarsa, farkın olduğu koşul evrimde de koşulur, betimsel olarak. İlk ölçümün tablosunda yeni kural 1/1024, 1 ve 1/64'ü, eski kural 1/1024, 1 ve 4'ü seçiyor.

Seçenekler: (a) λ = 4 betimsel koşul olarak evrimde koşulur, öngörünün sınamasına girmez; evrim bütçesi ~%20–25 artar. (b) Koşulmaz; genel kurala bir istisna yazılır, istisna kendi kaydını ve incelemesini ister.

## A8. Eşdeğerlik sınırı ve beklenen etki

N ve E3'te "M_zaman sıfır sayılır" demek için TOST kullanılıyor. Sınır için: (a) bugünkü kural, evrimden önce ES ile bulunan genomun koşullar arasındaki en yüksek M_zaman'ının %10'u; ilk ölçümde ~0,10 ederdi, değeri birincil ölçüme kadar bilinmez. (b) Sabit 0,10. (c) ΔF'den türetmek; dönüştürme kuralı yok.

- Gerçek M = 0 iken güç, 20 / 24 / 30 koşu: koşular arası ss 0,12'de 0,95 / 0,98 / 0,995; ss 0,17'de 0,63 / 0,75 / 0,87.
- Koşuların %5'i belleği evrimleştirirse (M ~0,8), 24 koşuda "eşdeğer" çıkma olasılığı 0,52.
- Bellek hiçbir koşulda evrilmiyorsa üç λ koşulunun üçünün birden sınır içinde çıkma olasılığı, 24 koşuyla: ss 0,12'de 0,94, ss 0,17'de 0,42.

Tohum sayısı hesabındaki beklenen etki için: (a) bugünkü kural, en iyi genomun M_zaman'ının yarısı (ilk ölçümde 0,44–0,50); (b) 0,10. Beş koşulda, etki 0,10 ve ss 0,17 iken eğilim testinin gücü 20 / 24 / 30 koşuda 0,78 / 0,85 / 0,90.

## A9. Aralık yöntemi

12 tohumlu %90 aralıklar yüzdelik bootstrap'la hesaplanıyor; benzetimde gerçek kapsamı ~%85–86. Seçenekler: (a) 12 tohumlu her aralıkta jackknife-t (benzetimde ~%90–91), bootstrap yanında yazılır; ilk ölçümün aralıkları yeniden hesaplanır. (b) Bootstrap kalır, kapsamı sınırlılık olarak yazılır. İkisi de arama belirsizliğini (ES'in hangi genomu bulduğu) içermez.

## A10. M_h, M_zaman'ın yanında yazılsın mı?

Enerji değişimi girdisi yüksek λ'da daha çok pay taşıyor; M_zaman'ın λ ile artması kısmen bundan gelebilir. M_h zaten kayıtlı bir ikincil ölçü. Seçenekler: (a) her λ'da ikincil ölçü olarak yazılır, yanında M_zaman − M_h; (b) yalnızca sınırlılık yazılır.

## A11. "Bellek" mi, sabit bir iç durum mu?

M_zaman, h'yi genomun belki hiç uğramadığı bir değere (0) çekiyor.

| Seçenek | Neyi ayırır | Bedel |
|---|---|---|
| a | Hiçbirini; sınırlılık yazılır | yok |
| b | h her adım genomun tipik değerinde tutulur (birim birim ortanca): sabit bir durum yetiyor mu | yeni kip, genom başına bir ön koşu |
| c | Yalnızca iç birimler arası bağlantılar kesilir: zamanda taşıma ile anlık işlemeyi | yeni kip; ağırlık değişimi dondurulmalı |
| d | h başka bir bireyden alınır: dağılımı korur, zamanlamayı bozar | "kal / git" kararı her adım değişir |

## A12. Tohum sayısı

Yaşam içi ağırlık değişimi dondurularak yapılan duyarlılık ölçümü, koşul başına en az 20 okunabilir koşu istiyor. Beş koşulun beşinin de okunabilir olma olasılığı:

| Kaybedilen koşu oranı | 20 tohum | 22 | 24 | 26 | 30 |
|---|---|---|---|---|---|
| %2 | 0,13 | 0,96 | 1,00 | 1,00 | 1,00 |
| %5 | 0,01 | 0,61 | 0,97 | 1,00 | 1,00 |
| %10 | 0,00 | 0,09 | 0,64 | 0,94 | 1,00 |

Kayıp oranı bilinmiyor. Seçenekler: 20, 24 (+%20 bütçe), 30 (+%50) ya da alt sınırı 16'ya indirmek.

## A13. Sınama süresi ve başlangıç konumu

- *Süre.* Evrimleşen genomlar ölçülürken ağırlık değişimi açık; zararı uzun sınamada birikebilir. (a) sınırlılık; (b) değerler 500 adımlık dilimlerle de yazılır, ek koşu yok; (c) sınama kısaltılır, ama ΔF ile M_zaman farklı sürelerde ölçülmüş olur.
- *Konum.* Başlangıç konumları λ koşullarında ortak; N'de sıcak bölge olmadığı için tümüyle rastgele. (a) sınırlılık; (b) N'nin genomları λ = 1 göletinde de sınanır, betimsel, sınama süresi ~+%20.

## A14. İstila zincire girsin mi?

(i) Hayır. (ii) Yalnızca birincil ölçümde, yedi λ, belleksiz yerleşikle (~6–16 birim). (iii) Bütün ara ölçümlerde (~4 katı).

## B. Belleğin enerji bedeli yok

**Olgu.** Modelde ağırlık büyüklüğünün, iç durumu korumanın ve sinyal işlemenin enerji bedeli yok; iki aile aynı bedeli öder. İlk ölçümde bellekli genomların kararı, büyüklüğü 20 ile 8000 arasında değişen çıkış ağırlıklarına dayanıyordu. Birincil ölçümde ağırlıklar |θ| ≤ 8,59 ile sınırlı; evrimde sınır yok, ama mutasyonla o büyüklüğe ulaşmak beklenmiyor.

**Değişiklik sınıfı.** Projede "Sınıf 4", modele yeni bir mekanizma ya da kalibrasyon kuralından türetilemeyen bir serbest parametre ekleyen değişikliktir. Ancak ön kayıtlı bir öngörü tutmadığında, ekleme yeni ve sınanabilir bir öngörü getirdiğinde ve önceden kayda geçtiğinde yapılır.

**Kayıtlı sınırlılık metninin özü.**
1. ΔF belleğin brüt değeridir; metabolik bedeli düşülmemiştir. "ΔF > 0", belleğin kendi bedelini karşıladığı biçiminde okunamaz.
2. Koşul seçimi ve yorum ağacı brüt değere dayanır. Büyüklüğe bağlı bir bedel λ sırasını değiştirebilirdi; ağırlık sınırı bu etkiyi daraltır, kaldırmaz.
3. Evrim sonuçları "bedelsiz belleğin seçilim değeri" hakkındadır; öngörünün fayda–bedel okuması sınanmaz.
4. Bedel bellekli aileye belleksizden hafif düşmüyorsa, bedelin yokluğu belleğin lehine bir yanlılıktır; bu koşulla bellek aleyhine bulgular bu sınırlılığa dayanıklıdır, lehine bulgular değildir. Koşul, ölçülen genomlarda P1 ve P2 ile (aşağıda), bütün λ'larda sınanır; tutmazsa madde o kapsamda geri çekilir.

**Duyarlılık analizi (tanım hazır, hiçbir genoma uygulanmadı).** Göstergeler: P1 = Σ|θ|; P2 = Σθ²; P3 = birey ve adım başına ortalama Σ|h|. P3 belleksizde yapı gereği 0'dır; yalnızca hesap denetimi ve büyüklük için kullanılır. Adım başına κ·P'lik varsayımsal bir bedel birinci mertebede G'yi κ·P·a kadar düşürür; a, hayatta geçen birey-adım oranı, her aile için ölçülür. G_m ve P_m bellekli, G_n ve P_n belleksiz; d = P_m·a_m − P_n·a_n; κ_lin = (G_m − G_n)/d; κ_m0 = G_m/(P_m·a_m); κ_n0 = G_n/(P_n·a_n).
- "Sıfırlar": d > 0 ve κ_lin < min(κ_n0, κ_m0) ise κ* = κ_lin, ΔF bu bedelde 0.
- "Önce belleksiz yaşanamaz": κ_n0'dan sonra ΔF = 1, κ_m0'da tanımsız.
- "Azaltmaz": d ≤ 0 ve κ_n0 ≥ κ_m0.
- κ* bir eşik büyüklüğüdür, öngörü değil. Bedelin ölüm ve davranış üzerindeki geri etkisi ve bedel altında yeniden arama yok sayılır.

Sorular:
- **B1.** Sınırlılık metni yeterli mi? Öngörünün fayda–bedel okumasını sınırlama biçimi doğru mu?
- **B2.** 4. maddenin yargısı ve koşulu doğru kurulmuş mu?
- **B3.** Üç gösterge yeterli mi? Literatürle uyumlu başka bir biçim var mı (ör. bağlantı sayısı, etkinliğe bağlı bedel)?
- **B4.** κ*'ın birinci mertebe tanımı, dalları ve a düzeltmesi doğru mu? Yok sayılan geri etkinin yönü ne olur?
- **B5.** Bir bedel kolu motora ayrı bir sağlamlık kolu olarak eklenmeli mi, yoksa Sınıf 4 olarak dışarıda mı kalmalı?

# 4. Yanıt biçimi

- **A1–A14:** her madde için önce seçimini yaz (A5'te L3 seçeneği ve p/q ayrı; A6'da her satır için X, Y ya da kendi metnin; A8'de sınır ve beklenen etki ayrı; A13'te süre ve konum ayrı). Sonra en çok iki cümle gerekçe, sonra "kararımı şu bulgu değiştirirdi". Hiçbir seçenek uygun değilse kendi seçeneğini yaz.
- **B1–B5:** en çok üçer cümle.
- **C1.** Birlikte karara bağlanması gereken maddeler hangileri; hangi seçim çiftleri birbiriyle tutarsız?
- **C2.** Katalogda olmayan bir bağ var mı? (Katalog burada bu iletide yazılı ilişkilerdir. Kurallar, ölçümler ya da kararlar arasında yazılmamış bir bağımlılık görüyorsan yaz.)

Sonunda dayandığın kaynakları yazar, yıl ve dergiyle listele; emin olmadığın künyenin yanına "emin değilim" yaz.
