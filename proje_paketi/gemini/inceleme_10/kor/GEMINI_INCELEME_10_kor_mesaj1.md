Aşağıda bir yapay yaşam deneyinin, evrim koşularından önce kilitlenecek karar kuralı var. Bazı yerlerinde birden çok yazım mümkün; seçenekleri yan yana yazdım. Hangisinin yürürlükte olduğunu ve hangisini önerdiğimizi bilerek söylemiyorum; yanıtından sonra ikinci bir iletide göndereceğim. Yalnızca bu metne ve kendi bilgine dayan, araç kullanma. Metinde bulunmayan bir bilgiye ihtiyaç duyarsan tahmin etme, eksik olduğunu yaz.

# 1. Deney

**Canlılar ve eksen.** Izgara üzerinde yüzen, küçük bir yinelemeli ağla yönetilen canlılar, tek noktalı bir kimyasal kaynaktan besleniyor. Bağımsız değişken λ, algının sayım ölçeğidir: λ küçüldükçe canlının duyuları daha gürültülüdür. Izgara: 1/1024, 1/256, 1/64, 1/16, 1/4, 1, 4.

**Belleğin değeri.** Evrimden önce, her λ'da ayrı ölçülür. İki genom ailesi var: bellekli (iç durumunu kullanabilen) ve belleksiz (iç durum bağlantıları yapısal olarak sıfır; bellekli uzayın alt kümesi). Her ailenin en iyi genomu bir evrim stratejisiyle (ES) aranır. G, üremesiz standart sınamadaki net enerji üretimidir ve eksi olabilir.
- **ΔF** = (G_bellekli − max(G_belleksiz, 0)) / G_bellekli. Bellekli ailenin adayları arasında belleksiz genomlar da bulunduğu için ΔF 0'ın altına pek inmez.
- **ΔF_özgün:** aynı formül, ama yalnızca bellekli ailenin kendi adaylarıyla. Eksi olabilir. En çok 1'dir, alttan sınırsızdır: G_bellekli çok küçük bir artı sayıysa −10 ya da −200 çıkabilir.
- G_bellekli ≤ 0 ve G_belleksiz > 0 ise ΔF_özgün = −∞. İkisi de ≤ 0 ise ikisi de tanımsızdır.

**Öngörü.** Evrimleşen bellek kullanımı M, koşullar ΔF'ye göre sıralandığında sıralı olarak artar; belleğin değeri olmayan koşullarda sıfırdır. M, belleği sıfırlanan canlının kazancındaki göreli düşüştür. Sınama: tek yönlü eğilim testi (Jonckheere–Terpstra, α = 0,05).

**Koşullar.** Evrim, ΔF ölçümünden sonra yazılı bir kuralla seçilen λ'larda koşulur:
- **E3, alt uç:** ΔF_özgün'ünün üst sınırı, en yüksek ΔF'nin %10'unun altında kalan en yüksek λ. Böyle bir λ yoksa ızgara aşağı uzatılır; yine yoksa E3 kurulamaz.
- **Üst uç:** önceden sabit λ = 4 ya da ΔF'si en yüksek λ. Hangisi olduğu ayrı bir karardır; aşağıdaki benzetimler ikincisini varsayar.
- **İki ara koşul:** ΔF'si, en yüksek ΔF'nin 1/3'üne ve 2/3'üne en yakın λ'lar. Üst uç ve ara koşullara birlikte **L koşulları** (L1, L2, L3) denir.
- **N, denetim:** kimyasal bütün dipte eşit dağılır. ΔF orada ölçülmez; "belleğin değeri yok" kuramsaldır ve ekolojisi öbür koşullardan farklıdır. Eğilim testinde N ile E3 aynı sırada sayılır.

**Yorum ağacı.** (a) M, ΔF ile sıralı artıyor: öngörü tuttu. (b) ΔF > 0 olan koşullar var, M artmıyor: desteklenmedi. (c) ΔF koşullar arasında ayrılmıyor: bu metnin konusu. (d) E3'te ya da N'de M sıfırdan büyük: öngörüyü çürütür.

**Zaman kaydı.** Bu ölçüt, sağlamlık halkası görüldükten sonra yazıldı. Sağlamlık halkası, aynı düzeneğin eski biçimiyle yapılmış bir ΔF ölçümüdür. Sonucu bu metinde yok ve bilerek yok. Ölçüt ona değil, henüz yapılmamış birincil ölçüme uygulanacak.

# 2. (c) dalının ortak kısmı

Bunlar bütün seçeneklerde aynı. Yanlış buluyorsan S11'de yaz.

- Seçilen her koşulda (N hariç) **dört ES takımı** koşulur; koşulları seçen ilk ES bunlardan biridir, öbür üçü ("taze ES") seçimden sonra koşulur. y_ij: i koşulunun j. takımının değeri.
- **c0 sınaması:** ΔF_özgün > 0 mı? Koşul başına tek yönlü t, koşullar üzerinden Holm. Hiçbir koşul geçmezse evrim yapılmaz: "Bu düzenekte belleğin uyum değeri gösterilemedi; öngörü sınanamaz."
- **"Değişiyor" sınaması:** tek etkenli varyans çözümlemesi, α = 0,05. Geçmezse evrim yapılmaz: "ΔF'nin koşullar arasında değişip değişmediği ayırt edilemedi." Yanına en büyük çift farkı ve %90 aralığı yazılır. "ΔF değişmiyor" hiçbir zaman ilan edilmez.
- İkisi de geçerse evrim yapılır ve (a), (b), (d) okunur.
- Ek ES'ler koşulları yeniden seçtirmez. Aynı veriye sonradan ES eklenmez.
- E3, dört ES'le alt uç sayılmıyorsa koşul olarak kalır ve kendi ortalamasıyla dizilir; ama (d) dalında ve sıfıra eşdeğerlik sınamasında kullanılmaz.

# 3. Açık noktalar ve seçenekler

Bütün sayılar normal dağılımlı sahte veriyle hesaplandı. Birim, ES'ler arası standart sapmadır (sd). Aksi yazılmadıkça sınama gürültüsü bunun 0,3'ü alındı (S3, S5, S7 ve S10'un sayılarında ayrıca eklenmedi). İkisinin de gerçek büyüklüğü ölçülmedi.

## S1. c0'da varyans

| Seçenek | |
|---|---|
| a | Koşulların ortak varyansı (koşul içi varyansların ortalaması; 3k serbestlik derecesi, k koşul sayısı) |
| b | Her koşulun kendi varyansı (3 serbestlik derecesi) |
| c | Başka |

| Üç koşul, dört ES | Ortak varyans | Kendi varyansı |
|---|---|---|
| Yanlış alarm, koşullar seçilmemiş | 0,05 | 0,05 |
| Yanlış alarm, koşullar ilk ES'e göre seçilmiş | 0,08 | 0,09 |
| Güç, tek λ'da gerçek ΔF 2 sd | 0,82 | 0,60 |
| Güç, tek λ'da gerçek ΔF 3 sd | 0,97 | 0,89 |

Bir koşulun sd'si öbürlerinin 3 katıysa ortak varyansla c0'ın ve "değişiyor"un yanlış alarmı 0,09; 10 katıysa 0,12.

## S2. İlk ES'in iki işte kullanılması

Koşulları seçen ES, c0'da da kullanılıyor. Gerçek ΔF her yerde 0 iken ilk ES'e göre seçilen koşulların ilk değeri yukarı yanlıdır.

| Seçenek | Yanlış alarm, üç koşul | Dört koşul (E3 var) † | Güç, 2 sd / 3 sd |
|---|---|---|---|
| a: dört ES, α = 0,05 | 0,082 | 0,052–0,059 | 0,82 / 0,97 |
| b: dört ES, α = 0,03 | 0,051 | 0,031–0,036 | 0,76 / 0,97 |
| c: yalnızca üç taze ES, α = 0,05 | 0,047 | 0,046 | 0,64 / 0,94 |
| d: başka | | | |

† Aralık, E3'ün nasıl seçildiğine bağlı (en düşük ilk değer ya da yazılı kural).

## S3. Sınama tohumları

Her genom 12 bağımsız tohumla ölçülür.

| Seçenek | |
|---|---|
| a | Bütün ES takımları aynı 12 tohumda |
| b | Her ES takımı kendi 12 tohumluk bloğunda; j. takımın bloğu bütün koşullarda aynı |
| c | Başka |

a'da tohumların ortak etkisi dört ES'in ortalamasında kalır, varyansta görünmez. Bu ortak pay koşul başına bağımsızsa ve ES sd'sinin 0,3'ü kadarsa seçilmiş üç koşulda c0'ın yanlış alarmı 0,15; 0,6'sı kadarsa 0,33 (α = 0,05). Gerçek pay ölçülmedi. b'nin ek hesap bedeli yok.

## S4. "Değişiyor" sınaması ve sıralama hangi değişkenle?

| Seçenek | |
|---|---|
| a | ΔF (koşulları seçen ve sıralayan değişken) |
| b | ΔF_özgün (c0'ın değişkeni) |
| c | Biri karar verir, öbürü yanında yazılır: hangisi? |

ΔF'nin 0 civarında kırpılması düşük koşulda yayılımı küçültür. Benzetimde bunun etkisi küçük: seçilmiş üç koşulda yanlış alarm 0,03–0,07 (kırpılmamışla aynı), dört koşulda güç en çok 0,03 düşüyor.

## S5. Tek bir ES'in büyük eksi değeri

Ortak varyans kullanılırsa tek bir ES, bütün koşulların sınamasını etkiler. Tek ES 20 sd saparsa denenen her durumda (gerçek ΔF'si 3 ya da 4 sd olan koşullar varken) c0'ın geçme olasılığı 0,00'a iniyor.

| Seçenek | |
|---|---|
| a | Yalnızca −∞ ayrılır: o koşul c0'da "geçmedi" sayılır, varyansa girmez. Sonlu değerler ne kadar büyük olursa olsun girer |
| b | ΔF_özgün ≤ −1 olan bir ES varsa (bellekli üretim, belleksizin yarısı ya da daha azı; −∞ dahil) koşul "geçmedi" sayılır, varyansa girmez |
| c | Eşik konmaz; ölçü değişir (sınırlı bir oran, sıra sayıları, dayanıklı kestirici …): hangisi? |
| d | Başka |

## S6. ΔF'nin tanımsız çıktığı koşul

Bir ES'te iki aile de üretemiyorsa ΔF tanımsızdır.

| Seçenek | |
|---|---|
| a | Koşul yaşanamaz sayılır, iki sınamadan çıkar; evrime girip girmeyeceği ayrıca kararlaştırılır |
| b | Koşul iki sınamadan ve evrimden düşer; yeniden seçim yapılmaz; serbestlik derecesi kalan koşullardan hesaplanır |
| c | Koşul düşer ve yerine yeni bir λ seçilir |
| d | Yalnızca o ES atılır, koşul üç ES'le kalır |

Bütün seçeneklerde: ikiden az koşul kalırsa evrim yapılmaz.

## S7. E3, dört ES'le hâlâ alt uç mu?

| Seçenek | |
|---|---|
| a | Dört ES'in ortalaması, tepe koşulun ortalamasının %10'undan küçükse evet |
| b | ES düzeyinde tek yönlü %95 üst sınır, tepenin %10'undan küçükse evet |
| c | Başka |

E3'ün "alt uç" sayılma olasılığı:

| Tepenin yüksekliği (sd) | E3'te gerçek değer 0: a / b | E3'te gerçek değer tepenin dörtte biri: a / b |
|---|---|---|
| 3 | 0,73 / 0,14 | 0,18 / 0,01 |
| 5 | 0,84 / 0,24 | 0,07 / 0,00 |
| 10 | 0,98 / 0,60 | 0,00 / 0,00 |

E3 elenirse (d) dalı yalnızca N'ye dayanır. E3 haksız yere tutulursa, belleğin gerçekte biraz değerli olduğu bir koşulda M > 0 çıkması öngörüyü çürütmüş gibi okunur.

## S8. E3 hiç kurulamazsa koşu sayıları

Koşullar N, L1, L2, L3 olur. Plan koşul başına 24 evrim koşusu. E3'ün boşta kalan 24 koşusu dağıtılabilir:

| Seçenek | N / her L |
|---|---|
| a | 24 / 24 (ek koşu yok) |
| b | 48 / 24 |
| c | 24 / 32 |
| d | Başka |

Eğilim testinin "artıyor" deme olasılığı (N'de gerçek M = 0; koşular arası sd 0,17, varsayım):

| L1, L2, L3'te gerçek M | a: bütün test | b: bütün test | c: bütün test | Yalnızca L'lerde eğilim, 24 / 32 koşu |
|---|---|---|---|---|
| 0,10 / 0,10 / 0,10 | 0,57 | 0,86 | 0,54 | 0,05 / 0,05 |
| 0,15 / 0,10 / 0,05 (ters sıra) | 0,13 | 0,54 | 0,06 | 0,00 / 0,00 |
| 0,05 / 0,10 / 0,15 | 0,93 | 0,98 | 0,96 | 0,62 / 0,73 |

## S9. (a) dalının cümlesi ne ister?

| Seçenek | |
|---|---|
| a | Bütün koşullardaki eğilim testi yeter: "M, ΔF ile sıralı artıyor" |
| b | Tam cümle ayrıca L koşulları arasında da eğilim ister (aynı test, α = 0,05). Yoksa: "Bellek L koşullarında N'dekinden yüksek; ΔF ile sıralı arttığı gösterilmedi" |
| c | Birincil test yalnızca L koşullarında yapılır |
| d | Başka |

## S10. Birbirine yakın koşulların sırası

| Seçenek | |
|---|---|
| a | L koşulları dört ES'in ortalamasıyla dizilir; hiçbir ikisi bağlı sayılmaz |
| b | %90 aralıkları örtüşen komşu koşullar aynı sırada sayılır (zincirleme) |
| c | Başka |

Eğilim testinin gücü (24 koşu, dört ES'li koşul, N en alt koşulla aynı sırada; M, ΔF ile doğrusal):

| Gerçek ΔF (sd) | Tepede M | Doğru sıra bilinse | a | b |
|---|---|---|---|---|
| 0 / 1 / 2 / 3 | 0,10 | 0,77 | 0,75 | 0,26 |
| 0 / 1 / 2 / 3 | 0,15 | 0,97 | 0,96 | 0,37 |
| 0 / 5 / 5 / 5 | 0,10 | 0,86 | 0,86 | 0,92 |

# 4. Yanıt biçimi

S1–S10'un her biri için **önce seçimini yaz**, sonra en çok üç cümle gerekçe, sonra "kararımı şu bulgu değiştirirdi". Hiçbir seçenek uygun değilse kendi seçeneğini yaz. Ayrıca şu dördünü açıkça yanıtla:

- **S2'de:** seçimde kullanılan ES için α'yı düşürmek mi, yalnızca taze ES'ler mi, başka bir düzeltme mi?
- **S5'te:** −1 eşiği savunulabilir mi, yoksa ölçü mü değişmeli?
- **S7'de:** yanlış tutmanın ve yanlış elemenin (d) dalındaki bedeli nedir?
- **S8 ve S9'da:** "sıralı artar" demek için L'ler arasında ayrı bir eğilim şartı gerekli mi; ek koşular N'ye mi L'lere mi?

- **S11.** Katalogda olmayan bir bağ var mı? (Katalog burada bu iletide yazılı ilişkilerdir. Kurallar, eşikler ya da ölçümler arasında yazılmamış bir bağımlılık görüyorsan yaz. 2. bölümün ortak kısmına itirazın varsa buraya yaz.)

Sonunda dayandığın kaynakları yazar, yıl ve dergiyle listele; emin olmadığın künyenin yanına "emin değilim" yaz.
