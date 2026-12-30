Şimdi kendi önerilerimizi ve onlara içeriden yöneltilen itirazları yazıyorum. Amacım onay almak değil; önerilerin nerede yıkıldığını bulmak. İlk iletideki kurallar geçerli: yalnızca metne ve kendi bilgine dayan, araç kullanma. İlk yanıtındaki bir seçimden vazgeçersen bunu ve nedenini açıkça yaz.

# 1. Önerilerimiz

| Madde | Öneri | Gerekçemiz |
|---|---|---|
| A1 | c: ΔF sıralar, Δ rakip öngörü olur | Öngörü veriden sonra değişmez, modele yapı eklenmez; evrimin iki sonucu da bir şey öğretir |
| A2 | b: ön koşul durdurucu olmaktan çıkar | "Sınama gücü zayıflar" gerekçesi, rakip öngörü varken düşer: "bellek evrilmedi" sonucu da bir öngörüyü sınar |
| A3 | a: "sınanamadı", aynı λ'nın Δ'sı okunur | Farkı gösteremeyecek bir sınamanın olumsuz sonucu yorumlanamaz |
| A4 | c: kural kalır, asıl kanıt 48 dengeli Δ | A2'de a seçilirse öneri b'ye döner; o zaman evrimi bu zayıf kural durdurur |
| A5 | L3-3 | L3'ün gerekçesi ilk ölçümde tutmadı; tepe koşullara hiç girmeyebilir |
| A6 | Biçim X (tablo duvar sınamasının sonucundan önce yazıldı) | Sonuca göre seçim yapılmasını önler |
| A7 | b: λ = 4 ızgarada kalır, ΔF'si raporlanır, evrimde koşulmaz | Duvara duyarlı koşulu sınamadan çıkarmak, modele kural eklemekten iyi |
| A8 | Sınır b: sabit 0,10. Beklenen etki b: 0,10. Yanına bellek kullanan koşu sayısı yazılır | Değeri önceden bilinir; M_zaman en çok 1 olduğu için bugünkü kuraldan hiç dar değil |
| A9 | a: jackknife-t, bootstrap yanında | Kapsam |
| A10 | a: M_h ikincil ölçü olarak, M_zaman − M_h ile | Ek bedeli yok |
| A11 | b: h tipik değerinde tutulur, betimsel | Sabit bir durum mu, h'nin değişmesi mi sorusunu ayırır |
| A12 | 24 tohum | %5 kayıpta beş koşul 0,97 olasılıkla okunur |
| A13 | Süre b, konum a | Ek koşu yok; N zaten aynı ekolojinin denetimi değil |
| A14 | ii: yalnızca birincil ölçümde | Ara ölçümler ΔF ile okunuyor; Δ yalnızca rakip öngörü için gerekli |
| B5 | Bedel kolu eklenmez; sınırlılık metni ve κ* analizi yeterli | Katsayının değeri için veriden bağımsız bir kural yok; serbest parametre olurdu |

# 2. İç denetimin itirazları

**A1 ve A2 üzerine**
- **D1.** A2'nin gerekçesi kısmen düşüyor. Rakip, "Δ < 0 olan koşulda M_zaman ~0" diyor. Bellek başka bir nedenle hiç evrilmezse bu satır Δ'dan bağımsız olarak tutar. İki başka neden var: *erişilemezlik* (evrim belleğe ulaşamıyor) ve *örtülme* (yaşam içi ağırlık değişimi M_zaman'ı düşürüyor). Önceki deneyin iki ortancası (0,006 ve 0,128) ikisini de olası kılıyor. Yalnızca olumlu sonuç ayırt edici: Δ < 0 koşulda bellek evrilirse rakip düşer.
- **D2.** Bu yüzden A2'de b ancak üç koşulla (b+) savunulabilir; koşullar kabul edilmezse a kalmalı. a'nın bedeli göründüğünden küçük: evrimi yasaklamıyor, yeni kayıt istiyor.
- **D3.** A1'in tablosu rakibe iki ayrı öngörü veriyor: "Δ < 0'da sıfır" ve "Δ ile sıralı". Bütün Δ'lar eksiyse ikisi çelişir. Tek biçim gerekli: Δ < 0 ise ~0; sıra yalnızca Δ > 0 koşullar arasında.
- **D4.** Tabloda yazılmamış sonuçlar var: M_zaman > 0 ama sırasız; Δ > 0 iken M_zaman ~0; Δ'nın işareti ayırt edilemiyor.
- **D5.** A2'de c, M_zaman'ı okuduğu için ana öngörünün körlüğünü bozar; bu bedel ilk tablomuzda yazılı değildi.

**A5, A6 ve A7 üzerine**
- **D6.** A6'nın tablosu olduğu gibi kabul edilmemeli; Biçim Y'nin düzeltmeleri gerekli. En önemlileri: 1a'nın cümlesi duvar sınamasının izin verdiğinden fazlasını söylüyor; 3. satırda pilot yolu atlanmış ve yalnızca eğilim "var" ise "yok λ'lar" kümesi hiçbir şeyi elemiyor; 4. satırda pilot koşulmazsa sorun hiç kapanmıyor; en yüksek ΔF'nin hangi kümeden alındığı yazılmamış.
- **D7.** A7'de b, projenin kendi genel kuralını atlıyor. λ = 4 betimsel koşul olarak koşulmalı. Karşılığında duvara duyarlı koşul, öngörünün sınamasına girmeden görülür.
- **D8.** A5'te L1 ve L2 için q kuralı.

**Öbür maddeler**
- **D9.** A3: ">" yerine "≥" olmalı; kural v > e istiyor. Hız 20 000 adımlık dönemden alınıyorsa tavan ln(N/0,5)/20 olur; bu dal yazılmamış.
- **D10.** A8: 0,10 bir yargıdır ve öyle yazılmalı. TOST'la birlikte dışlanan en büyük M_zaman da yazılırsa okuyan kendi sınırını uygular.
- **D11.** A8: Ağırlık değişimi M_zaman'ı örterse sınır yerinde kalır, ölçülen değer 0'a yaklaşır; N ve E3 haksız yere "eşdeğer" çıkabilir ve (d) dalının çürütme gücü düşer.

# 3. Kendi gördüğümüz zayıf noktalar

- A2'nin b'si, "bellek kaybediyor" sonuçları görüldükten sonra önerildi; istenen sonuca yol açma şüphesine en açık yer burası.
- A6'yı yazanlar duvar sınamasının sonucunu bilmiyordu, ama ilk ölçümün takılı paylarını biliyordu.
- Δ, seyrek gölette eniyilenmiş tek bir genoma dayanıyor.
- Güç hesapları normal dağılımla.

# 4. Bildiğimiz bağlar

(i) Ön koşulun durdurması ↔ öngörünün sınanabilirliği ↔ (b) dalının bilgi değeri. (ii) L1 ve L2'nin 1/3–2/3 hedefi ↔ tepe λ'nın koşul olmaması ↔ eğilim testinin gücü. (iii) Duvar sınamasının sınıfları ↔ L3'ün izin verilen kümesi. (iv) Erişilemezlik ve örtülme ↔ rakibin olumsuz satırı ↔ ön koşulun kaldırılması. (v) L3'ün değişmesi ↔ eski kuralın seçtiği koşulun evrimde koşulması ↔ evrimin bütçesi. (vi) Örtülme ↔ eşdeğerlik ↔ (d) dalı. (vii) Bedelsizlik ↔ evrim sonuçlarının yorum sınırı.

# 5. Sorular

1. **Nerede yıkılır?** 1. bölümdeki her öneri için, onu geçersiz kılacak en somut durumu yaz: hangi veri örüntüsü, hangi varsayım, hangi hesap. Bulamıyorsan "bulamadım" de.
2. Her öneri için hüküm: **kabul / koşullu kabul (koşulu yaz) / ret.**
3. Her itiraz (D1–D11) için hüküm: **yerinde / kısmen / yersiz,** bir cümle gerekçeyle.
4. Üç karar için açık yanıt: (I) A2'de a mı, b+ mı? (II) A6'da X mi, Y mi, satır satır mı? (III) A7'de a mı, b mi?
5. Sonuçlar görüldükten sonra yazılmış olmak en çok hangi öneriyi zayıflatıyor?
6. Katalogda olmayan bir bağ var mı? (Katalog: 4. bölümdeki yedi bağ ile iki iletide yazılı ilişkiler.)
7. İlk yanıtından farklı düşündüğün her madde için: eski seçim, yeni seçim, seni döndüren cümle.

Dayandığın kaynakları yazar, yıl ve dergiyle listele; emin olmadığın künyenin yanına "emin değilim" yaz.
