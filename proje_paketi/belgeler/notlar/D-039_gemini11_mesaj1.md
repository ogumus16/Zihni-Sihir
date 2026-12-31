Aşağıda bir yapay yaşam deneyinde, ana ölçümlerden önce fark edilen bir tasarım kusuru ve onunla ilgili bütün ölçümlerimiz var. Senden önce **kendi önerini** istiyorum. Bizim düşündüğümüz seçenekler var; seni yönlendirmemek için bu iletide yazmıyorum, yanıtından sonra ikinci bir iletide göndereceğim. Yalnızca bu metne ve kendi bilgine dayan, araç kullanma. Metinde bulunmayan bir bilgiye ihtiyaç duyarsan tahmin etme, eksik olduğunu yaz.

# 1. Deney

**Canlılar ve eksen.** Izgara üzerinde yüzen canlılar (128 × 128 × 8 hücre) tabandaki tek noktalı, durağan bir kimyasal kaynaktan besleniyor. Yön algıları yok. Koş–yuvarlan hareketi: canlı her adım ya yönünde bir hücre ilerler ya da yuvarlanıp altı eksen yönünden birini rastgele seçer. Her canlıyı küçük bir yinelemeli ağ yönetir (4 iç birim; çıkışlar yuvarlanma ve uyku). λ, algının sayım ölçeği: küçük λ daha gürültülü duyu demek. Izgara: 1/1024, 1/256, 1/64, 1/16, 1/4, 1, 4.

**ΔF, belleğin uyum değeri.** Evrimden önce ölçülür: bir evrim stratejisiyle (ES) bulunan en iyi bellekli genomun, en iyi belleksiz genoma göre kazanç üstünlüğü. Seyrek gölette, 100 klon, üreme yok.

**M_zaman.** Bir genomun kazancının, iç birimler ve enerji değişimi girdisi her adım sıfırlandığında kaybolan payı; en çok 1. Evrimin sonunda ölçülen budur.

**Δ, istila uygunluğu.** Belleksiz klonlarla dengeye gelmiş kalabalık gölete az sayıda bellekli birey konur; 1000 adımda soyunun, aynı yolla konan belleksiz soya oranının doğal logaritması.

**Ana öngörü.** Evrimleşen M_zaman, ΔF ile sıralı artar; belleğin değeri olmayan denetim koşulunda (N: kimyasal bütün dipte eşit) sıfırdır. **Rakip öngörü:** Δ < 0 olan λ'da evrimleşen M_zaman ~0'dır. Rakip, Δ'nın büyüklüğünü değil yalnızca işaretini kullanır.

**Koşullar.** N ve üç (en çok dört) λ koşulu; λ'lar, izin verilen λ'lar arasından ölçülen ΔF'ye göre seçilir: en yükseği, onun 2/3'üne ve 1/3'üne en yakın olanlar (kurulabilirse bir de ΔF'si ~0 olan bir λ). Evrim: koşu başına ≥ 1 milyon adım (~900–2200 kuşak), N'de 24, λ koşullarında 32 bağımsız koşu. Birincil sınama tek yönlü eğilim testi (Jonckheere–Terpstra, α = 0,05). Tam hüküm için eğilim yalnızca λ koşulları arasında da görülmeli; N ile birlikte görülüp λ'lar arasında görülmezse hüküm "kısmi"dir.

**Nerede duruyoruz?** *Eski biçim* ölçüldü (iç gürültü yok, ağırlık sınırı yok); aşağıdaki bütün sayılar onun genomlarıyladır. *Yeni biçim* (iç gürültü, sınırlı ağırlıklar, yavru iç durumu paylaşıyor) ana ölçümdür; hiç koşulmadı. İkisinin arasında tek etken değiştiren ara ölçümlerden oluşan bir zincir planlandı. Evrim hiç koşulmadı.

# 2. Kusur

**Eski duvar kuralı.** İlerleyeceği hücre göletin dışındaysa canlı yerinde kalır, yönü değişmez, hareket bedelini öder. Kod bu yazılı kurala uygun. Fark etmediğimiz şu: kaynak tabanda olduğu için, yönü tabana dönük bir canlı "yürürken" kaynağın üstünde durabiliyor. Doğada düz ve açık bir yüzeyde bunun karşılığını bulamadık. **Takılı pay:** yürürken duvar yüzünden yerinde kalan uyanık canlıların oranı.

**Yeni duvar kuralı.** Duvara çarpan canlı aynı adımda, yüzeye paralel ve gölet içinde kalan yönlerden rastgele birine döner ve ilerler. Yüzeye çarpınca yüzey boyunca yüzen bakterilere (ör. E. coli, Caulobacter) benzer; yeni sayısal parametre getirmez. Takılı pay bu kuralda yapı gereği 0.

# 3. Ölçümler (eski biçimin genomları; her λ'da ES'in bulduğu **tek** bellekli ve tek belleksiz genom)

Aynı istila ölçümü iki duvarla yapıldı. D = Δ(yeni duvar) − Δ(eski duvar). Sınıflar ve eşik ölçümden önce yazıldı: "yok" = D'nin %90 aralığı ±0,405 içinde (1000 adımda 1,5 kat); "var" = yedi karşılaştırma için düzeltilmiş aralık 0'ı dışlıyor ve "yok" değil.

| λ | ΔF | Δ, eski duvar [%90] | Δ, yeni duvar [%90] | D [%90] | Sınıf | Takılı pay, bellekli istilacı (eski duvar) |
|---|---|---|---|---|---|---|
| 1/1024 | 0,105 | −1,63 [−1,74; −1,52] | −1,83 [−1,93; −1,72] | −0,20 [−0,35; −0,05] | yok | 0,000 |
| 1/256 | 0,367 | −1,18 [−1,28; −1,08] | −1,58 [−1,70; −1,47] | −0,40 [−0,56; −0,25] | var | 0,064 |
| 1/64 | 0,423 | −3,44 [−3,57; −3,33] | −4,03 [−4,19; −3,87] | −0,58 [−0,79; −0,39] | var | 0,090 |
| 1/16 | 0,332 | −2,88 [−2,97; −2,79] | −3,25 [−3,37; −3,14] | −0,37 [−0,52; −0,23] | var | 0,173 |
| 1/4 | 0,252 | −1,46 [−1,57; −1,36] | −1,41 [−1,51; −1,31] | +0,06 [−0,09; +0,20] | yok | 0,157 |
| 1 | 0,261 | +0,20 [+0,11; +0,28] | −0,04 [−0,11; +0,02] | −0,24 [−0,35; −0,13] | yok | 0,200 |
| 4 | 0,238 | −2,57 [−2,69; −2,46] | istilacı hep tükendi | en az −6,4 | var | 0,63 |

- Belleksiz canlıların takılı payı her λ'da ≤ 0,01.
- λ = 4 dışındaki altı λ'da D'nin λ ile eğilimi önemsiz bulundu.
- Altı λ'da takılı pay ile D arasında r = +0,20 (%95 aralık −0,73 ile +0,87).
- **ΔF'ye etkisi:** üç λ'da (1/256, 1, 4), **başka** bir duvar kuralıyla (çarpınca yön rastgele yenilenir) ölçüldü: +0,005 ± 0,022; +0,002 ± 0,023; −0,008 ± 0,040. ΔF'nin ES'le yeniden arandığı bir ölçüm yok.
- **Ölçülmeyenler:** duvarın evrimin sonucuna (M_zaman) etkisi; yeni biçimin genomları; aynı λ'da genomdan genoma D'nin değişimi.

# 4. Kısıtlar

- **Bütçe.** 1 birim ≈ 45 dakika T4 ekran kartı. Eski duvarla planlanan zincir ~195–212 birim (sınırı 240): dört ölçüm halkası, gürültü tabanı, seçilen koşullarda dörder ek ES. Tek λ'da bir ES takımı ~3,25 birim. Evrimde 24 koşuluk bir koşul kabaca 2–8 birim; hiç ölçülmedi. İki duvarlı istila ölçümü λ başına ~1–10 birim.
- **Değişiklik kuralı.** Projede, sonuçlar görülmeden önce kilitlenmiş bir sınıflama ölçütü var. Sonuçları görmeyen bağımsız bir inceleyici, yeni duvar kuralını bu ölçüte göre "modele yeni yapı" saydı. Böyle bir değişiklik bu deneyin birincil modeline ancak önceden kaydedilmiş bir öngörü tutmadığında, yeni ve sınanabilir bir öngörü getirerek girebilir; bu şart sağlanmıyor. Kendi ön kaydıyla kurulan **ayrı** bir deneye kuralın nasıl uygulanacağı yazılı değil.
- **Körlük.** Ön kayıttan önce evrimin M_zaman'ına bakılmaz.
- **Zaman damgası.** Bu iletideki ölçümler görüldü; bundan sonra yazılan her kural "sonuç görüldükten sonra" damgası taşır.

# 5. Senden istenen

**S1. Teşhis.** Bu kusur ana öngörünün sınanmasını ne kadar tehdit ediyor? Hangi ölçüm bunu gösteriyor, hangisi göstermiyor?

**S2. Kendi önerin.** Bu noktadan sonra ne yapardın? Somut yaz: hangi duvar ya da duvarlar, hangi λ'lar, hangi ölçüm ve evrim koşuları, koşu uzunluğu ve sayısı, sıra, kaba bütçe, hangi sonuçta hangi cümle, önerini neyin yanlışlayacağı. Birden çok yol görüyorsan en iyi ikisini yaz ve sırala.

**S3. Taşınma.** "Yok" ve "var" sınıfları yeni biçimin genomlarına taşınır mı? Taşınmayacaksa ne ölçülmeli?

**S4. Ara gösterge.** Körlüğü bozmadan, kısa bir evrim koşusunda takılı payın artıp artmadığına bakmak duvar sorununu çözer mi? Daha iyi bir gösterge var mı?

**S5. Kural.** Değişiklik kuralı burada doğru sonucu mu veriyor? Yeni duvarı birincil yapmak için haklı bir yol var mı, yoksa bu sonuca göre kural değiştirmek mi olur?

**S6. Karşılaştırma.** Deney iki duvarla koşulsaydı, "duvar sonucu değiştirmiyor" ya da "değiştiriyor" demek için hangi ölçüt ve ne kadar koşu gerekirdi?

**S7.** Burada yazılı olmayan, gözden kaçırdığımız bir bağ ya da risk var mı?

Her yanıtta **önce sonucunu,** sonra gerekçeni (en çok beş cümle; S2 daha uzun olabilir), sonra "kararımı şu bulgu değiştirirdi"yi yaz. Sonunda dayandığın kaynakları yazar, yıl ve dergiyle listele; emin olmadığın künyenin yanına "emin değilim" yaz.
