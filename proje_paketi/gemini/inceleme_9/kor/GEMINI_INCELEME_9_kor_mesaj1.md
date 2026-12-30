Aşağıda bir yapay yaşam deneyinin karar kuralında kapatılması gereken bir boşluk var. Senden seçenekleri değerlendirmeni istiyorum. Bizim önerimizi bilerek yazmadım; yanıtından sonra ikinci bir iletide göndereceğim. Yalnızca bu metne ve kendi bilgine dayan, araç kullanma. Metinde bulunmayan bir bilgiye ihtiyaç duyarsan tahmin etme, eksik olduğunu yaz.

# 1. Deney

**Canlılar ve eksen.** Izgara üzerinde yüzen, küçük bir yinelemeli ağla yönetilen canlılar, tek noktalı bir kimyasal kaynaktan besleniyor. Bağımsız değişken λ, algının sayım ölçeğidir: λ küçüldükçe canlının duyuları daha gürültülüdür. Izgara yedi değerli: 1/1024, 1/256, 1/64, 1/16, 1/4, 1, 4.

**Belleğin değeri, ΔF.** Evrimden önce, her λ'da ayrı ölçülür. İki genom ailesi var: bellekli (iç durumunu kullanabilen) ve belleksiz (iç durum bağlantıları yapısal olarak sıfır; bellekli uzayın alt kümesi). Her ailenin en iyi genomu bir evrim stratejisiyle (ES) aranır. ΔF = (G_bellekli − max(G_belleksiz, 0)) / G_bellekli; G, üremesiz standart sınamadaki net enerji üretimi.

**Öngörü.** Evrimleşen bellek kullanımı M, koşullar ΔF'ye göre sıralandığında artar (tek yönlü eğilim testi). M, belleği sıfırlanan canlının kazancındaki göreli düşüştür.

**Koşullar.** Evrim, yedi λ'nın hepsinde değil, ΔF ölçümünden sonra yazılı bir kuralla seçilen üç ya da dört λ'da koşulur:
- Alt uç: ΔF'sinin %90 üst sınırı, en yüksek ΔF'nin %10'unun altında kalan en yüksek λ. Böyle bir λ yoksa ızgara aşağı uzatılır; yine yoksa alt uç kurulamaz ve koşul sayısı üç olur.
- Üst uç: iki biçimi var. (i) önceden sabit λ = 4; (ii) ΔF'si en yüksek λ. Hangisinin kullanılacağı ayrı bir karardır, burada sorulmuyor.
- İki ara koşul: ΔF'si, en yüksek ΔF'nin 1/3'üne ve 2/3'üne en yakın λ'lar.
- Ayrıca bir denetim koşulu N: kimyasal bütün dipte eşit dağılır. ΔF orada ölçülmez.

**Belirsizliğin iki kaynağı.**
- Sınama: her genom 12 bağımsız tohumla ölçülür. Elimizdeki %90 aralıklar yalnızca bunu taşır.
- Arama: ES'in hangi genomu bulduğu. Aralıklarda yoktur. Yalnızca iki λ'da (1/256 ve 4) üç ayrı ES takımı koşulur. **T**, bu iki λ'daki "en büyük eksi en küçük" ΔF açıklıklarının büyüğüdür ve arama gürültüsünün ölçüsü olarak önceden kayda geçmiştir.

**Kayıtlı "ayırt edildi" kuralı.** İki ΔF'nin farkı T'den büyükse ve iki %90 aralık örtüşmüyorsa "ayırt edildi" denir. Bu kural, iki ölçüm biçimi arasındaki tek bir fark için yazılmıştı.

# 2. Sorun

Önceden yazılı yorum ağacı:
- (a) ΔF koşullar arasında değişiyor ve M onunla artıyor → öngörü tuttu.
- (b) ΔF > 0 olan koşullar var, ama M artmıyor → öngörü desteklenmedi.
- **(c) ΔF koşullar arasında değişmiyor → manipülasyon başarısız; evrim çalıştırılmaz, öngörü bu düzenekle sınanamaz.**
- (d) ΔF ≈ 0 olan koşulda ya da N'de M sıfırdan büyük → öngörüyü çürütür.

(c)'nin iki eksiği var:
1. "Değişmiyor"un sayısal tanımı yok. Farkın gösterilememesi ile farkın olmaması ayrılmamış.
2. ΔF hiçbir λ'da sıfırdan büyük çıkmazsa hangi dalın uygulanacağı yazılı değil.

**Zaman kaydı.** Bu ölçüt, sağlamlık halkası görüldükten sonra yazıldı. Sağlamlık halkası, aynı düzeneğin eski biçimiyle yapılmış bir ΔF ölçümüdür. Sonucu bu metinde yok ve bilerek yok. Ölçüt ona değil, henüz yapılmamış birincil ölçüme uygulanacak.

# 3. Dalların taslağı

Evrimden önce, seçilen koşullarda (N hariç), ilk uyan satır:

| Dal | Koşul | İzin verilen cümle |
|---|---|---|
| c0 | Hiçbir koşulda ΔF > 0 gösterilemedi | "Bu düzenekte belleğin uyum değeri gösterilemedi; öngörü sınanamaz." |
| (a), (b), (d)'ye geçiş | Koşullar arası fark gösterildi | — |
| c1 | Fark gösterilemedi; bütün çift farklarının aralığı [−T; T] içinde | "ΔF koşullar arasında T'den büyük değişmiyor." |
| c2 | Fark gösterilemedi, eşdeğerlik de gösterilemedi | "ΔF'nin değişip değişmediği ayırt edilemedi." |

# 4. "Fark gösterildi" nasıl ölçülsün?

| No | Seçenek | Ek bedel |
|---|---|---|
| 1 | Kayıtlı kural: en az bir çiftte fark > T ve aralıklar ayrık | yok |
| 2 | Bağ kuralı: %90 aralıkları örtüşen koşullar aynı sırada sayılır; en az iki sıra kalırsa "değişiyor" | yok |
| 3 | Seçilen koşul başına 3 ES takımı; ES düzeyinde tek yönlü varyans çözümlemesi, α = 0,05 | dört koşulda 8 ek takım: 13–26 hesap birimi; üç koşulda 6 ek takım: en çok ~20 |
| 4 | 3 ile aynı, 4 ES takımı | 3'ün üstüne ~13 birim |
| 5 | Sayı konmaz; yalnızca c0 yazılır, öbür her durumda evrim koşulur | evrimin bütçesi |

Ölçümün bütün bütçesi 200 birim; ~130–137'si başka işlere ayrılmış durumda.

**Benzetim.** Bütün sayılar normal dağılımlı sahte veriyle hesaplandı. Birim, ES'ler arası standart sapmadır. Sınama gürültüsü bunun 0,3'ü alındı; bu bir varsayımdır.

*Gerçekte hiç fark yokken "değişiyor" deme olasılığı:*

| Seçenek | Üç koşul | Dört koşul | Yedi λ |
|---|---|---|---|
| 1, koşullar rastgele | 0,30 | 0,44 | 0,69 |
| 1, üç koşul ΔF'ye göre seçilmiş, üst uç (i) | 0,19–0,29 | — | — |
| 1, üç koşul ΔF'ye göre seçilmiş, üst uç (ii) | 0,48–0,69 | — | — |
| 2 | — | 0,58 | — |
| 3 | 0,05 | 0,05 | — |
| 3, koşullar ilk ES'e göre seçilmiş | 0,07 | 0,06 | — |
| 3, aynı durum, yalnızca seçimden sonra koşulan iki ES ile | 0,05 | 0,05 | — |
| 4 | — | 0,05 | — |

Seçilmiş koşullardaki aralık, bütün λ'larda ortak olan gerçek ΔF'nin ES gürültüsünün 2 katı ile 20 katı arasında olmasına karşılık geliyor. Sınama gürültüsü ES gürültüsüne eşitse dört koşulda 1. seçenek 0,21, 2. seçenek 0,03 verir.

*Gerçek fark varken "değişiyor" deme olasılığı (dört koşul, eşit aralıklı; fark iki uç arasında):*

| Fark | 0 | 1 | 2 | 3 | 4 | 6 |
|---|---|---|---|---|---|---|
| 1. seçenek | 0,44 | 0,51 | 0,66 | 0,80 | 0,90 | 0,98 |
| 3. seçenek (3 ES) | 0,05 | 0,11 | 0,34 | 0,68 | 0,91 | 1,00 |
| 3. seçenek, yalnızca iki taze ES | 0,05 | 0,08 | 0,17 | 0,34 | 0,54 | 0,87 |
| 4. seçenek (4 ES) | 0,05 | 0,15 | 0,51 | 0,87 | 0,99 | 1,00 |
| 3 ES, α = 0,10 | 0,10 | 0,20 | 0,50 | 0,82 | 0,97 | — |

Üç katlık fark dört koşuldan yalnızca birinden geliyorsa 3 ES'in gücü 0,82.

*c1 ve c2'nin sıklığı.* 3. seçenekle ve gerçekte hiç fark yokken: dört koşulda c1 0,28, c2 0,67; üç koşulda c1 0,35, c2 0,60.

# 5. c0'ın eşiği

| No | "ΔF > 0 gösterildi" ne demek | Bellek gerçekte değersizken en az bir koşulda "gösterildi" çıkma olasılığı: üç / dört koşul |
|---|---|---|
| A | %90 aralığın alt ucu > 0; aralık yalnızca sınama tohumlarından | 0,66 / 0,76 |
| B | %90 aralığın alt ucu > 0,10; aralık yine sınama tohumlarından | hesaplanmadı; 0,10'un ES gürültüsüne oranı bilinmiyor |
| C | Koşul başına üç ES'in ΔF'sinden kurulan aralığın alt ucu > 0 | 0,14 / 0,18 |

Bu hesapta iki ailenin eşit güçle arandığı varsayıldı. Bellekli uzay daha zor aranıyorsa oranlar düşer.

# 6. Sorular

Her soru için **önce seçimini yaz**, sonra en çok üç cümle gerekçe, sonra "kararımı şu bulgu değiştirirdi". Hiçbir seçenek uygun değilse kendi seçeneğini yaz.

- **S1.** "Fark gösterildi" ölçüsü: 1, 2, 3, 4, 5 ya da başka?
- **S2.** α: 0,05, 0,10 ya da başka? (3 ya da 4 seçilirse)
- **S3.** Dal yapısı: c0, c1 ve c2 ayrı mı kalsın, birleştirilsin mi, eksik bir dal var mı?
- **S4.** c2'de evrim: çalıştırılmasın mı, sınırlılık yazılarak çalıştırılsın mı?
- **S5.** c0'ın eşiği: A, B, C ya da başka?
- **S6.** c1'de N ile λ koşullarının iki düzeyli karşılaştırması: yapılmasın mı, ayrı bir öngörüyle yapılsın mı?
- **S7.** Zaman kaydı cümlesi yeterli mi, raporda başka ne yazılmalı?
- **S8.** Katalogda olmayan bir bağ var mı? (Katalog burada bu iletide yazılı ilişkilerdir. Kurallar, eşikler ya da ölçümler arasında yazılmamış bir bağımlılık görüyorsan yaz.)

Sonunda dayandığın kaynakları yazar, yıl ve dergiyle listele; emin olmadığın künyenin yanına "emin değilim" yaz.
