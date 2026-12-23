Aşağıda bilgisayarda yürütülmüş bir yapay yaşam deneyinin düzeni ve sayısal sonuçları var. Sonuçları yorumlamanı istiyorum. Bizim beklentilerimizi ya da yorumlarımızı bilerek yazmadım.

# 1. Düzen

**Ortam.** 128 × 128 × 32 hücrelik su kütlesi; son eksen derinlik. Bir gün 300 adım.
- Işık yalnızca gündüz var, bulutla değişir ve derinlikle azalır: exp(−0,1 · katman).
- Sıcaklık günlük döngü ile yavaş değişen rastgele havanın toplamıdır; dalgalanması derinlikle azalır.
- En alt katmanda, bir köşede yarıçapı 6 olan çeyrek daire ve bir kenar boyunca 64 × 2 hücrelik şerit biçiminde bir kaya var. Kaya sürekli kimyasal madde salar; madde yayılır ve yavaşça bozunur. Kayanın yeri ve salımı değişmez.
- Besin tuzu kapalı döngüdedir. Atık birikir, yayılır, bozunur ve maliyeti artırır. Gece su dikey olarak karışır.

**Canlılar.** Her birinin enerji deposu, konumu ve 101 sayılık bir genomu var. Her adımda bakım, sıcaklık, atık ve hareket maliyeti ödenir; enerji bitince ya da 4000 adımda ölünür. Enerji 10'u geçince bölünülür; yavru, genomun küçük rastgele değişiklikli (her sayıda SS 0,05) kopyasını alır. Üreme eşeysizdir. Başlangıç nüfusu 600, kapasite 3000.
- **Beslenme:** genom enerjiyi dört yola paylaştırır: ışık, kimyasal madde, organik madde (ölülerden), avlanma. Kazanç payın 1,2. kuvvetiyle orantılıdır. Işığa ayrılan pay hareket maliyetini en çok iki katına çıkarır. Başlangıçta kimyasal pay yüksek, ışık ve organik madde payı düşük, avlanma payı çok düşüktür. Canlılar kimyasal maddenin bulunduğu hücrelerde başlar.
- **Uyku:** uyuyan canlı beslenmez ve hareket etmez; bakım maliyeti beşte birine iner.
- **Denetleyici:** 8 girdili (bulunulan hücredeki organik madde, kimyasal, sıcaklık, ışık, atık; kendi enerji düzeyi, son enerji değişimi, sabit), 4 yinelemeli iç birimli, 3 çıkışlı küçük bir ağ. Dış girdiler gürültülüdür. İlk iki çıkış yön değiştirmeyi ve uykuyu belirler.
- **Yaşam içi ağırlık değişimi:** girdi–iç birim ağırlıkları yaşam boyunca a · m · (iç birim etkinliği × girdi) kadar değişir. a genomda bir sayıdır ve 0'dan başlar; m ağın üçüncü çıkışıdır (−1…1). Değişen ağırlıklar yavruya geçmez; yavru genomdaki değerlerle doğar.
- **Etkisiz sayı n:** genomda hiçbir şeyi etkilemeyen bir sayı; a gibi 0'dan başlar ve aynı büyüklükte rastgele değişir.
- **Tahmin birimi:** her canlı bir sonraki kazancını tahmin eden basit bir birim taşır ve bunun için küçük bir enerji öder (üç koşulda da).

**Üç koşul** (her birinde 30 bağımsız koşu, 1 000 000 adım). Üç koşulun ortamı ve başlangıç biçimi aynıdır.
- **X1:** tahmin biriminin çıktısı hiçbir yere bağlı değildir.
- **X2:** tahmin hatası azalıyorsa (yavaş ortalama hata − hızlı ortalama hata > 0) bu fark m'ye eklenir ve yön değiştirme isteğinden çıkarılır.
- **X3:** X1 ile aynı; ayrıca yavru genomunu yaşayan rastgele bir canlıdan alır ve her 10 adımda bir yaşayan canlıların genomları (o anki ağırlıklarıyla) aralarında rastgele karıştırılır.

**Standart test.** Her koşunun son nüfusundan 200 genom örneklenir, üç koşulda da aynı olan yeni bir ortama, alındıkları bireyin konumuna yerleştirilir ve üreme kapalı olarak 3000 adım izlenir (üç test tohumu; ortalama). Canlılar yeni doğmuş durumla başlar; X3'ün karıştırması testte yoktur. Test aynı rastgele sayılarla iki kez daha yinelenir: iç birimler her adım sıfırlanarak ve ağırlık değişimi dondurularak.

# 2. Sonuçlar

Tükenen koşu: X1 0/30, X2 0/30, X3 0/30 (planlı). Kapasite sınırına ulaşan koşu: 0/30, 0/30, 0/30. Son kayıtta nüfus ortalaması payı 0,5'i aşan yol (X1, X2, X3): kimyasal madde 30/30, 30/30, 30/30; ışık, organik madde ve avlanma her koşulda 0/30.

"Planlı" ölçüler veriden önce yazıldı, "planlı (keşif)" olanlar önceden yazıldı ama sınama sayılmadı, "sonradan" olanlar veriden sonra eklendi. Bütün p değerleri iki yönlüdür ve çoklu karşılaştırma için düzeltilmemiştir. GA'lar koşuların yeniden örneklenmesiyle (10 000 bootstrap) bulundu; n her koşulda 30.

**Tablo 1. Dağılımlar**

| Ölçü | Tür | Koşul | Medyan | Çeyrekler | En küçük – en büyük |
|---|---|---|---|---|---|
| K, standart testte birim-adım başına enerji kazancı | planlı | X1 | 0,1083 | 0,0891 … 0,1090 | 0,0369 … 0,1104 |
|  |  | X2 | 0,1015 | 0,0976 … 0,1053 | 0,0507 … 0,1122 |
|  |  | X3 | 0,0660 | 0,0404 … 0,0941 | 0,0195 … 0,1116 |
| Standart testte 3000. adımda hayatta kalan oranı | sonradan | X1 | 0,933 | 0,837 … 0,963 | 0,538 … 0,983 |
|  |  | X2 | 0,847 | 0,762 … 0,901 | 0,105 … 0,973 |
|  |  | X3 | 0,700 | 0,558 … 0,877 | 0,250 … 0,975 |
| P_iç = (K − K_iç durum sıfır) / K | planlı | X1 | 0,006 | −0,003 … 0,042 | −0,107 … 0,274 |
|  |  | X2 | −0,015 | −0,098 … 0,008 | −0,793 … 0,155 |
|  |  | X3 | 0,013 | −0,031 … 0,071 | −0,195 … 0,439 |
| P_ağırlık = (K − K_ağırlık donuk) / K | planlı (keşif) | X1 | −0,136 | −0,267 … −0,028 | −0,639 … 0,282 |
|  |  | X2 | −0,124 | −0,235 … −0,018 | −0,683 … 0,239 |
|  |  | X3 | 0,014 | −0,009 … 0,086 | −0,373 … 0,280 |
| \|a\| − \|n\|, son popülasyon ortalaması | planlı (keşif) | X1 | −0,226 | −1,245 … 0,147 | −5,072 … 1,440 |
|  |  | X2 | −0,315 | −0,623 … 0,118 | −1,796 … 1,611 |
|  |  | X3 | −0,023 | −0,488 … 0,282 | −1,403 … 1,831 |
| Uyuyan oranı, son kayıt | planlı (keşif) | X1 | 0,0071 | 0,0011 … 0,0107 | 0,0000 … 0,0255 |
|  |  | X2 | 0,0066 | 0,0022 … 0,0140 | 0,0000 … 0,0537 |
|  |  | X3 | 0,5728 | 0,4802 … 0,7422 | 0,2818 … 0,8209 |
| Işığa ayrılan enerji payı | planlı (keşif) | X1 | 0,0001 | 0,0001 … 0,0003 | 5,7e−06 … 0,0006 |
|  |  | X2 | 0,0002 | 0,0001 … 0,0003 | 7,7e−06 … 0,0009 |
|  |  | X3 | 0,0015 | 0,0007 … 0,0034 | 0,0002 … 0,0077 |
| Kimyasala ayrılan pay | sonradan | X1 | 0,9984 | 0,9973 … 0,9990 | 0,9692 … 0,9996 |
|  |  | X2 | 0,9986 | 0,9973 … 0,9992 | 0,9700 … 0,9998 |
|  |  | X3 | 0,9871 | 0,9798 … 0,9930 | 0,9282 … 0,9961 |
| Organik maddeye ayrılan pay | sonradan | X1 | 0,0005 | 0,0002 … 0,0012 | 4,6e−05 … 0,0233 |
|  |  | X2 | 0,0003 | 0,0001 … 0,0011 | 7,8e−06 … 0,0270 |
|  |  | X3 | 0,0023 | 0,0009 … 0,0075 | 0,0001 … 0,0416 |
| Avlanmaya ayrılan pay | sonradan | X1 | 0,00004 | 0,00002 … 0,00010 | 6,0e−07 … 0,00018 |
|  |  | X2 | 0,00004 | 0,00002 … 0,00013 | 2,5e−06 … 0,00080 |
|  |  | X3 | 0,00028 | 0,00012 … 0,00113 | 0,00005 … 0,00344 |
| En alttaki iki katmanda bulunan oranı | sonradan | X1 | 0,916 | 0,908 … 0,924 | 0,893 … 0,935 |
|  |  | X2 | 0,907 | 0,902 … 0,917 | 0,870 … 0,944 |
|  |  | X3 | 0,833 | 0,756 … 0,875 | 0,466 … 0,959 |
| Nüfus, son 100 000 adım ortalaması | sonradan | X1 | 945 | 938 … 949 | 933 … 965 |
|  |  | X2 | 946 | 939 … 953 | 910 … 968 |
|  |  | X3 | 1578 | 1434 … 1807 | 1148 … 1952 |
| Birey başına enerji, son 100 000 adım | sonradan | X1 | 4,70 | 4,62 … 4,82 | 4,59 … 4,98 |
|  |  | X2 | 4,83 | 4,72 … 4,94 | 4,64 … 5,05 |
|  |  | X3 | 4,56 | 4,53 … 4,58 | 4,35 … 4,66 |
| Birey başına doğum / 1000 adım, son 100 000 adım | sonradan | X1 | 1,93 | 1,88 … 2,00 | 1,79 … 2,25 |
|  |  | X2 | 1,95 | 1,87 … 2,01 | 1,73 … 2,14 |
|  |  | X3 | 1,17 | 1,09 … 1,27 | 0,89 … 1,39 |
| Birey başına avlanmayla öldürme / 1000 adım, son 100 000 adım | sonradan | X1 | 0 | 0 … 0 | 0 … 0,00001 |
|  |  | X2 | 0 | 0 … 0 | 0 … 0,00014 |
|  |  | X3 | 0,00005 | 0,00001 … 0,00028 | 0 … 0,00261 |
| Kuşak sayısı (toplam doğum / ortalama nüfus) | sonradan | X1 | 1880 | 1835 … 1903 | 1756 … 2033 |
|  |  | X2 | 1860 | 1829 … 1890 | 1729 … 1982 |
|  |  | X3 | 1097 | 1024 … 1185 | 952 … 1280 |

**Tablo 2. Koşul içinde sıfırdan fark**

| Ölçü | Koşul | Medyanın %90 GA’sı | p (sıfıra karşı, Wilcoxon) |
|---|---|---|---|
| P_iç | X1 | −0,001 … 0,029 | 0,1048 |
| P_iç | X2 | −0,072 … −0,001 | 0,0293 |
| P_iç | X3 | −0,011 … 0,041 | 0,2988 |
| P_ağırlık | X1 | −0,171 … −0,095 | 0,0002 |
| P_ağırlık | X2 | −0,196 … −0,050 | 0,0026 |
| P_ağırlık | X3 | −3,3e−04 … 0,048 | 0,2988 |
| \|a\| − \|n\| | X1 | −0,745 … −0,043 | 0,0234 |
| \|a\| − \|n\| | X2 | −0,440 … −0,079 | 0,0262 |
| \|a\| − \|n\| | X3 | −0,317 … 0,032 | 0,4400 |

**Tablo 3. Koşullar arası fark**

| Ölçü | Karşılaştırma | Ortalama farkı | %90 GA | p (Mann–Whitney) |
|---|---|---|---|---|
| K | X1 − X2 | 0,0017 | −0,0049 … 0,0079 | 0,0232 |
| K | X1 − X3 | 0,0327 | 0,0226 … 0,0426 | < 0,0001 |
| K | X2 − X3 | 0,0310 | 0,0213 … 0,0405 | < 0,0001 |
| Hayatta kalan oranı | X1 − X2 | 0,090 | 0,022 … 0,161 | 0,0085 |
| Hayatta kalan oranı | X1 − X3 | 0,176 | 0,108 … 0,246 | 0,0002 |
| Hayatta kalan oranı | X2 − X3 | 0,086 | 0,001 … 0,168 | 0,0546 |
| P_iç | X1 − X2 | 0,088 | 0,038 … 0,145 | 0,0112 |
| P_iç | X1 − X3 | −0,008 | −0,051 … 0,034 | 0,9941 |
| P_iç | X2 − X3 | −0,096 | −0,160 … −0,037 | 0,0327 |
| P_ağırlık | X1 − X2 | −0,006 | −0,097 … 0,086 | 0,8418 |
| P_ağırlık | X1 − X3 | −0,161 | −0,235 … −0,086 | 0,0005 |
| P_ağırlık | X2 − X3 | −0,155 | −0,238 … −0,074 | 0,0024 |
| \|a\| − \|n\| | X1 − X2 | −0,342 | −0,810 … 0,082 | 0,7062 |
| \|a\| − \|n\| | X1 − X3 | −0,547 | −1,018 … −0,113 | 0,1669 |
| \|a\| − \|n\| | X2 − X3 | −0,205 | −0,504 … 0,090 | 0,2458 |
| Uyuyan oranı | X1 − X2 | −0,003 | −0,007 … 0,001 | 0,4501 |
| Uyuyan oranı | X1 − X3 | −0,580 | −0,624 … −0,535 | < 0,0001 |
| Uyuyan oranı | X2 − X3 | −0,577 | −0,622 … −0,532 | < 0,0001 |
| En alttaki iki katman | X1 − X2 | 0,009 | 0,003 … 0,014 | 0,0215 |
| En alttaki iki katman | X1 − X3 | 0,120 | 0,086 … 0,157 | < 0,0001 |
| En alttaki iki katman | X2 − X3 | 0,111 | 0,076 … 0,149 | < 0,0001 |
| Nüfus | X1 − X2 | −1 | −5 … 3 | 0,4964 |
| Nüfus | X1 − X3 | −631 | −697 … −564 | < 0,0001 |
| Nüfus | X2 − X3 | −630 | −696 … −563 | < 0,0001 |
| Birey başına enerji | X1 − X2 | −0,10 | −0,16 … −0,05 | 0,0022 |
| Birey başına enerji | X1 − X3 | 0,18 | 0,14 … 0,22 | < 0,0001 |
| Birey başına enerji | X2 − X3 | 0,29 | 0,25 … 0,33 | < 0,0001 |

**Tablo 4. |a| ve |n|'nin nüfus ortalaması, zaman içinde (koşuların medyanı)**

| Adım | X1 \|a\| / \|n\| | X2 \|a\| / \|n\| | X3 \|a\| / \|n\| |
|---|---|---|---|
| 1 000 | 0,079 / 0,077 | 0,078 / 0,078 | 0,047 / 0,047 |
| 50 000 | 0,392 / 0,360 | 0,387 / 0,382 | 0,336 / 0,325 |
| 200 000 | 0,412 / 0,625 | 0,390 / 0,524 | 0,626 / 0,520 |
| 500 000 | 0,598 / 0,779 | 0,507 / 0,700 | 0,960 / 0,877 |
| 1 000 000 | 0,805 / 1,170 | 0,654 / 1,033 | 1,192 / 1,239 |

**Tablo 5. Koşular arasında K ile öbür ölçülerin sıra ilişkisi (Spearman ρ; ayraçta p; sonradan)**

| Ölçü | X1 | X2 | X3 |
|---|---|---|---|
| Hayatta kalan oranı | 0,19 (0,3172) | 0,27 (0,1451) | 0,15 (0,4345) |
| \|a\| − \|n\| | −0,41 (0,0253) | −0,05 (0,7730) | −0,12 (0,5172) |
| Uyuyan oranı | −0,17 (0,3795) | 0,14 (0,4492) | −0,46 (0,0099) |
| Işığa ayrılan pay | 0,10 (0,6093) | 0,11 (0,5752) | −0,30 (0,1110) |
| Kimyasala ayrılan pay | −0,21 (0,2669) | −0,29 (0,1220) | 0,37 (0,0415) |
| Organik maddeye ayrılan pay | 0,13 (0,4916) | 0,34 (0,0651) | −0,08 (0,6697) |
| Avlanmaya ayrılan pay | 0,24 (0,1929) | 0,09 (0,6476) | 0,06 (0,7357) |
| En alttaki iki katman | −0,32 (0,0823) | −0,05 (0,7928) | 0,35 (0,0570) |
| Nüfus | −0,08 (0,6765) | 0,14 (0,4451) | −0,51 (0,0037) |
| Birey başına enerji | 0,12 (0,5233) | 0,08 (0,6817) | −0,43 (0,0172) |
| Birey başına doğum | −0,41 (0,0234) | −0,32 (0,0892) | 0,57 (0,0010) |
| Birey başına öldürme | −0,10 (0,5867) | 0,22 (0,2414) | 0,25 (0,1804) |
| Kuşak sayısı | −0,31 (0,0966) | −0,33 (0,0729) | 0,54 (0,0023) |

P_iç ve P_ağırlık tabloda yok, çünkü paydalarında K var ve ilişki kısmen aritmetik olurdu. Hayatta kalan oranı K ile aynı testten gelir; öbür ölçüler evrim koşusunun kendisinden. p değerleri düzeltilmemiştir (39 sınama).

**Uzun koşu (sonradan, keşif).** X1'in ilk 10 koşusunun son nüfusları (genom ve konum) yeni kurulan bir ortamda 9 000 000 adım daha sürdürüldü (koşu başına ~16 800 kuşak).
- Işık payının koşu sonu değeri 10 koşuda da 0,000; koşu boyunca en yüksek değeri 0,000–0,001. Öbür payların özeti burada verilmiyor.
- |a| − |n|: medyan −2,28; en küçük −5,06, en büyük −0,44.
- Uyuyan oranı: medyan 0,000–0,001; en yüksek 0,023. Son nüfus: medyan 1081 (1065–1123).

# 3. Bilinen teknik sınırlar

- Standart test üremesizdir ve yeni doğmuş durumla başlar; yaşam içinde birikmiş ağırlık değişimi teste taşınmaz.
- P_iç için yapılan yinelemede iç birimlerin çıkışlara katkısı tümüyle kalkar; ağırlık değişimi iç birim etkinliğiyle çarpıldığından bu yinelemede ağırlıklar da değişmez. Enerji düzeyi ve uyku durumu sıfırlanmaz.
- Ekran kartında aynı tohum bayt düzeyinde tekrarlanmaz; tekrarlanabilirlik dağılım düzeyindedir.
- Uzun koşuda ortam yeniden kuruldu (kesintisiz devam değil) ve kayıt aralığı gün uzunluğunun katı değil; nüfus kayıtları günün farklı saatlerine düşüyor.

# 4. Sorular

Yalnızca yukarıdaki metne dayanarak yanıtla; web araması yapma.
(a) Bu sonuçlardan ne çıkar, ne çıkmaz?
(b) Her çıkarım için en güçlü alternatif açıklama nedir?
(c) Her çıkarımın kanıtı güçlü mü, orta mı, zayıf mı?
(d) Alternatifleri hangi ek ölçüm ayırır?
