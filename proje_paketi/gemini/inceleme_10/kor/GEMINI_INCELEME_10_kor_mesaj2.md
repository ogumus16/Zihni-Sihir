Şimdi yürürlükteki taslağı, iç denetimin önerdiği değişiklikleri ve ikisine yöneltilen itirazları yazıyorum. Değişikliklerin hiçbiri henüz kabul edilmedi. Amacım onay almak değil; iki tarafın da nerede yıkıldığını bulmak. İlk iletideki kurallar geçerli: yalnızca metne ve kendi bilgine dayan, araç kullanma. İlk yanıtındaki bir seçimden vazgeçersen bunu ve nedenini açıkça yaz.

# 1. Yürürlükteki taslak ve önerilen değişiklikler

| No | Konu | Yürürlükteki taslak | Önerilen değişiklik | Önerinin gerekçesi |
|---|---|---|---|---|
| Ö1 | S2 | a: dört ES, α = 0,05 | b: α = 0,03 | İlk ES seçimde kullanılıyor; 0,03 yanlış alarmı 0,05'e indiriyor, gücü taze ES'lerden yüksek |
| Ö2 | S3 | a: hepsi aynı 12 tohumda | b: her ES takımı kendi bloğunda | Ortak tohum etkisi varyansta görünmüyor; bedeli yok |
| Ö3 | S5 | a: yalnızca −∞ ayrılır | b: ΔF_özgün ≤ −1 ise koşul "geçmedi", varyansa girmez | Büyük sonlu değer aynı zararı veriyor |
| Ö4 | S6 | a: iki sınamadan çıkar; evrim yazılı değil | b: evrimden de düşer, yeniden seçim yok | Taslakta boşluk var |
| Ö5 | S7 | b: %95 üst sınır | a: ortalama karar verir, üst sınır yanında yazılır | b, gürültünün 3–5 katı yükseklikte gerçek E3'ü çoğu kez eliyor |
| Ö6 | S4 | a: ΔF; ΔF_özgün yanında | aynı | Kırpmanın etkisi küçük |
| Ö7 | S8, S9 | S8 b (N 48), S9 a | S9 b (L şartı) ve S8 c (L'ler 32) | N 48, L'ler eşitken hatta tersken bile "artıyor" dedirtiyor; öngörünün metni "sıralı" diyor |

Değişiklik önerilmeyen üç karar daha: **Ö8** (S1 a, ortak varyans), **Ö9** (S10 a, L koşullarında bağlı sıra yok), **Ö10** ("değişmiyor" hiç ilan edilmez). Ö8, Ö9 ve Ö7'nin N 48'i dışarıdan bir incelemeye ilk kez gösteriliyor.

Ö1, Ö3 ve Ö5 kabul edilirse "sağlamlık halkası görüldükten sonra" damgası taşıyacak. Ö7 kabul edilirse eski kuralın sonucu da yanında raporlanacak.

# 2. İtirazlar

| No | Neye | İtiraz |
|---|---|---|
| D1 | Ö1 | 0,03, tek bir benzetim düzeninde (üç koşul, bütün λ'larda gerçek ΔF 0, normal dağılım) tutturulmuş bir sayı. Seçim kuralı değişirse doğru α da değişir; E3 varken gereksiz sıkı. Taze ES'ler ayar istemez |
| D2 | Ö2 | Blok koşullar arasında ortak kalırsa koşulların ortalamaları bağımlı olur; Holm ve varyans çözümlemesi bağımsızlık varsayar |
| D3 | Ö3 | −1 yeni bir serbest sayı. −1 ile 0 arasındaki kayıp varyansı yine şişirir. Tek kötü ES'in iyi bir koşulu "geçmedi" yapması da bir güç kaybıdır: arama başarısızlığı, "bellek değersiz" gibi okunur |
| D4 | Ö5 | Ortalama kuralı, belleğin tepenin dörtte biri kadar değerli olduğu koşulu, tepe 3 sd iken 0,18 olasılıkla alt uç sayar. O koşulda M > 0 çıkarsa öngörü haksız yere çürütülür. Haksız çürütme, (d)'nin zayıflamasından ağır olabilir |
| D5 | Ö7 | L şartının gücü düşük: gerçek artış 0,05'ten 0,15'e iken bile 24 koşuda 0,62, 32 koşuda 0,73. Öngörü doğruyken üçte bir olasılıkla tam cümle kurulamaz |
| D6 | Ö7 | E3 kurulduğunda N ile E3 aynı sırada, yani alt sırada zaten 48 koşu var. L şartı yalnızca E3'süz durum için mi geçerli? Aynı kusur beş koşullu planda da duruyor olabilir |
| D7 | Ö8 | Ortak varyans, ES gürültüsünün bütün λ'larda eşit olduğunu varsayar. Oysa aramanın zorluğu λ ile değişebilir. Ö3'ün sorunu da ortak varyanstan doğuyor |
| D8 | Ö9 | Gerçekte eşit olan koşulları ES ortalamasıyla dizmek, rastgele bir sırayı öngörünün sırası yapar. Koşullar tepede birbirine yakınken bağlama daha güçlü (0,92'ye karşı 0,86) |
| D9 | Ö10 ve bütün düzen | "Değişiyor" sınaması uçlar arası 2 sd'lik gerçek farkı yalnızca 0,51 olasılıkla buluyor (3 sd: 0,87; dört koşul, eşit aralıklı). Kaçarsa evrim boş yere durur |

# 3. Kendi gördüğümüz zayıf noktalar

- Bütün hesaplar normal dağılımla. ES sonuçları iki tepeli olabilir (arama yerel bir çözümde takılabilir). ES gürültüsünün büyüklüğü, tohumların ortak payı ve koşullar arası varyans farkı ölçülmedi.
- Taslağı yazan, denetleyen ve değişiklikleri öneren aynı projenin oturumlarıdır.
- S7'nin iki seçeneğinde de E3'ün hangi değişkenle (ΔF mi, ΔF_özgün mü) ölçüleceği yazılı değil. Tepe ΔF ile, alt ucun eski kuralı ΔF_özgün ile tanımlı.
- c0, "değişiyor", E3 denetimi ve L şartı aynı dört ES'e ya da aynı evrim koşularına art arda uygulanıyor. Zincirin bütün yanlış alarmı ve bütün gücü birlikte hesaplanmadı.

# 4. Bildiğimiz bağlar

(i) İlk ES'in seçimdeki rolü ↔ c0'ın α'sı. (ii) Ortak sınama tohumları ↔ ES düzeyi varyans ↔ c0. (iii) Büyük eksi ΔF_özgün ↔ ortak varyans ↔ öbür koşulların sınaması. (iv) E3'ün elenmesi ↔ (d) dalının dayanağı ↔ N'nin farklı ekolojisi. (v) N'nin koşu sayısı ↔ eğilim testi ↔ "sıralı" sözünün anlamı.

# 5. Sorular

1. **Nerede yıkılır?** Ö1–Ö10'un her biri için hem yürürlükteki taslağı hem önerilen değişikliği geçersiz kılacak en somut durumu yaz: hangi veri örüntüsü, hangi varsayım, hangi hesap. Bulamıyorsan "bulamadım" de.
2. Her satır için hüküm: **taslak kalsın / değişiklik kabul / değişiklik koşullu (koşulu yaz) / ikisi de değil (yerine ne).** Ö6 ve Ö8–Ö10 için: **kabul / koşullu / ret.**
3. Her itiraz (D1–D9) için hüküm: **yerinde / kısmen / yersiz,** bir cümle gerekçeyle.
4. Önerilen değişikliklerden hangileri birbirine bağlı; biri reddedilirse öbürü anlamını yitirir mi?
5. Bu ölçütün, görülmüş olan sağlamlık halkasından bilgilenmiş olma riski metnin neresinde en yüksek?
6. Katalogda olmayan bir bağ var mı? (Katalog: 4. bölümdeki beş bağ ile iki iletide yazılı ilişkiler.)
7. İlk yanıtından farklı düşündüğün her madde için: eski seçim, yeni seçim, seni döndüren cümle.

Dayandığın kaynakları yazar, yıl ve dergiyle listele; emin olmadığın künyenin yanına "emin değilim" yaz.
