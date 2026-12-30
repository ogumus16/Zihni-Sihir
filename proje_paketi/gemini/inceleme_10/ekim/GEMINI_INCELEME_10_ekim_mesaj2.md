Şimdi yürürlükteki tasarımı, iç denetimin önerdiği değişiklikleri ve ikisine yöneltilen itirazları yazıyorum. Yürürlükteki tasarımın ana maddeleri kabul edilmişti, ama kilitlenmedi; değişikliklerin hiçbiri henüz kabul edilmedi. Amacım onay almak değil; iki tarafın da nerede yıkıldığını bulmak. İlk iletideki kurallar geçerli: yalnızca metne ve kendi bilgine dayan, araç kullanma. İlk yanıtındaki bir seçimden vazgeçersen bunu ve nedenini açıkça yaz.

# 1. Yürürlükteki tasarım ve önerilen değişiklikler

| No | Konu | Yürürlükteki tasarım | Önerilen değişiklik | Önerinin gerekçesi |
|---|---|---|---|---|
| E1 | S1, S2, S9 | S1 a; S2 c; S9 a | S1 b; S2 c, ama yürüyüşün işi "mutasyon tek başına ne kadar bozar"ın ölçeği olmaya daralır; genom başına 12 yürüyüş; S9 b | M_zaman bağımlılığı ölçüyor, değeri değil; 1/256'da işlev üçte bire inerken 16 genomun 14–15'i "bellekli" sayılıyor |
| E2 | S4 | a: geç an | b: gen uzaklığı oranı < 0,5; geç an kalkar | Ölçüt doyduğu için geç an hiç gelmeyebilir; oran ek koşu istemiyor |
| E3 | S3 | a | b | Genomun kalanı sabitken belleği bozulan genom belleksiz yaşamaya geçemez, ölür; yürüyüş "kayboldu"yu seyrek verir (96 ölçümün 6'sı). Oysa kayıp, belleksiz yol iyileştiği için de olabilir |
| E4 | S5 (3. satır), S8 | S5 a; S8 a. "Belleksiz girer, bellekli giremez" ise: "bellek yerel tepede tutuluyor" | S5 b; S8 b. "Yerel tepede" yalnızca E2'nin oranı tutuyorsa; yoksa "henüz bozulmamış olabilir" | İstila bütün genomu ölçüyor |
| E5 | S5 (öbür satırlar) | a | b | Tanımsız M_zaman sessizce "yok" yazılabiliyor |
| E6 | S6 | a | b | Δ'nın her λ'da ölçüleceği kesin değil |
| E7 | S7 | belirtilmemiş | b | Karışık göletin M_zaman'ı, bireylerin M_zaman ortalaması değil |
| E8 | S8 | üçüncü kol yok | c, isteğe bağlı | Bağımlılığı ölçer, değeri kanıtlamaz |

Değişmeyenler: 12 koşu, eşik 9, 0,10, 40 birim, soy etiketi, on iki çiftli istila, rastgele vericili kolun kullanılmaması.

# 2. İtirazlar

| No | Neye | İtiraz |
|---|---|---|
| D1 | E1 | Ölçütün doyduğu söyleniyor, ama ölçüt yerinde bırakılıp yanına bir sayı ekleniyor. Hüküm hâlâ doyan ölçüyle veriliyor: işlevinin onda dokuzunu yitirmiş bir nüfus "korundu" sayılabilir |
| D2 | E1 | Doyma, iç durum olmadan neredeyse hiç üretemeyen başlangıç genomlarında gösterildi. Belleksiz yedek davranışı olan ES genomunda M_zaman doymayabilir. Yürüyüş "ne kadar bozar"ın ölçeği olarak da oynak: 1/16'da işlev artıyor |
| D3 | E2 | 0,5 eşiği yeni bir sayı ve K'ya doğrudan bağlı. K gerçekte olduğunun iki katı kestirilirse seçilim hiç yokken oran 0,5'e iner (altında çıkma olasılığı 0,51). Oysa K'nın denetimi üç kata kadar hatayı geçiriyor: iki kural birbirini tutmuyor |
| D4 | E2 | Oran, genlerin korunduğunu gösterir, belleğin korunduğunu değil. Bellek yolunun bir bölümü başka bir iş için korunuyor olabilir (örneğin sabit bir eğilim). Tersine, çok sayıda etkisiz gen oranı 1'e çeker ve gerçek korunmayı gizler: genlerin yarısı güçlü korunurken oran 0,44–0,66, yani eşiğin iki yanı |
| D5 | E2 | Kareli uzaklığın nasıl alınacağı yazılı değil: bireylerin ortalaması mı, nüfus ortalamasının uzaklığı mı? Nötr beklenti 0,0025·K birincisi içindir. Aynı koşudaki bireyler yakın akraba olduğu için koşu başına tek gözlem sayılmalı |
| D6 | E2 | Yönlü seçilim bazı genleri uzaklaştırıp öbürlerini korursa ortalama oran 1 dolayında kalabilir; "seçilim yok" gibi görünür |
| D7 | E3 | b'nin cümlesi de seçilimi varsayıyor. Nötr yürüyüş "kayboldu"yu yapı gereği seyrek veriyorsa, "mutasyonla açıklanamaz" demenin dayanağı da zayıflar: karşılaştırma ölümle sansürlü |
| D8 | E3 | "Doğrudan aleyhine" ile "başka yol iyileştiği için" ayrımı biyolojik olarak anlamlı mı? İkisinde de bellek taşıyan soy, taşımayandan az yavru bırakıyor |
| D9 | E4, E8 | Bellek yolu sıfırlanan nüfus, belleğe göre ayarlanmış öbür genleriyle kalır. Üçüncü kol belleğin değerini değil, sökülmenin zararını ölçer; bütçeye değmez |
| D10 | bütün tasarım | On iki koşu dört genomdan geliyor. Genomlar arası fark büyükse yanlış "korundu" 0,07'den 0,26'ya çıkıyor; eşik 9 buna göre seçilmedi |

# 3. Kendi gördüğümüz zayıf noktalar

- Yürüyüşün sayıları üç genom, iki λ ve küçük gölet; hiçbiri ES genomu değil.
- Gen uzaklığı oranının benzetimi iki tür gen varsayıyor: serbest ya da birikimi onda bire inmiş. Gerçek genler arada olabilir.
- Rastgele vericili kolu eleyen, yürüyüşü öneren ve denetleyen aynı projenin oturumlarıdır.

# 4. Bildiğimiz bağlar

(i) M_zaman'ın doyması ↔ nötr eğri ↔ "korundu / kayboldu". (ii) "Kalan sabit" varsayımı ↔ belleksiz yolun iyileşmesi ↔ "aleyhine" cümlesi. (iii) Dört ES genomu ↔ 12 koşuluk eşik. (iv) Δ'nın hangi λ'larda ölçüldüğü ↔ λ azaltma ve rakip cümleleri. (v) K'nın denetim penceresi ↔ gen uzaklığı oranının eşiği. (vi) Nötr gen hem K'nın denetimi hem soy etiketi olarak kullanılıyor; etiket okununca çıkarılmalı.

# 5. Sorular

1. **Nerede yıkılır?** E1–E8'in her biri için hem yürürlükteki tasarımı hem önerilen değişikliği geçersiz kılacak en somut durumu yaz: hangi veri örüntüsü, hangi varsayım, hangi hesap. Bulamıyorsan "bulamadım" de.
2. Her satır için hüküm: **tasarım kalsın / değişiklik kabul / değişiklik koşullu (koşulu yaz) / ikisi de değil (yerine ne).**
3. Her itiraz (D1–D10) için hüküm: **yerinde / kısmen / yersiz,** bir cümle gerekçeyle.
4. Bu sınama, 2. bölümdeki dört nedenden hangilerini gerçekten ayırabilir, hangilerini ayıramaz?
5. Bütçe aynı kalırken tek bir şey eklenecek ya da çıkarılacak olsa ne olurdu?
6. Katalogda olmayan bir bağ var mı? (Katalog: 4. bölümdeki altı bağ ile iki iletide yazılı ilişkiler.)
7. İlk yanıtından farklı düşündüğün her madde için: eski seçim, yeni seçim, seni döndüren cümle.

Dayandığın kaynakları yazar, yıl ve dergiyle listele; emin olmadığın künyenin yanına "emin değilim" yaz.
