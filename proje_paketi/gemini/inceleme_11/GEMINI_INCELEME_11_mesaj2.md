Şimdi düşündüğümüz yolları yazıyorum. Hiçbiri kabul edilmedi. Hangisinin kimin önerisi olduğunu ve hangisine yatkın olduğumuzu bilerek söylemiyorum; harf sırası bir tercih göstermez. Amacım onay almak değil, her yolun nerede yıkıldığını bulmak. İlk iletideki kurallar geçerli: yalnızca metne ve kendi bilgine dayan, araç kullanma.

# 1. Yollar

Hepsinde yeni biçim kullanılır. Eski duvarla koşulan hiçbir kolda λ = 4 koşul olmaz (yalnızca betimsel koşulur); yeni duvarda takılma olmadığı için D'nin yeni çalışmasında, F'nin ikinci zincirinde ve G'de olabilir. "Altı λ": λ = 4 dışındakiler. Bedeller kaba kestirimdir; evrim hariç yazıldı.

| Yol | Ne yapılır | Bedel (birim) |
|---|---|---|
| **A** | Eski duvarla devam; koşullar yalnızca "yok" çıkan λ'lardan: 1/1024, 1/4, 1. İsteğe bağlı ek: bu sınıflar yeni biçimin genomlarıyla, iki duvarda yeniden ölçülür ve küme ona göre belirlenir | ~182–199; ekle: altı λ ölçülürse +~24–57, yalnızca bu üç λ ölçülürse +~9–22 |
| **B** | Tek zincir, eski duvar, altı λ. Yalnızca **evrim** iki duvarda koşulur: eski duvar birincil, yeni duvar duyarlılık kolu | ~195–212; evrim iki kat |
| **C** | Önce kısa evrim pilotu (iki λ × üç gölet × 1 milyon adım, eski duvar): yalnızca takılı pay ve nüfus okunur. Pay bütün göletlerde 0,05'in altında kalırsa eski duvar ve altı λ ile devam | pilot ~3–15, sonra ~195–212 |
| **D** | Şimdiki kol eski duvarla sürer. Yanına, **baştan yeni duvarla, daha hedefe odaklı ayrı bir çalışma** kurulur: daha az halka, ölçümü net tutacak koşu uzunluğu, kendi tasarımı. İki çalışma ayrı değerlendirilir, sonunda karşılaştırılır | ~195–212, yeni çalışma tasarımına bağlı |
| **E** | D gibi, ama ortak çekirdekle: iki kolda aynı λ'lar, aynı evrim uzunluğu, koşu sayısı ve ölçüler; tek fark duvar. Yeni kolda ara halkalar yok, genomlar yeni duvarda baştan aranır. İki kolun ön kaydı evrimden önce, evrim sonuçları birlikte açılır | ~195–212 ve ~55–75; evrim iki kat |
| **F** | Eski duvarlı zincirin yanına aynı kapsamda ikinci, tam bir zincir yeni duvarla | ~195–212 ve ~220–240; evrim iki kat |
| **G** | Eski kol bırakılır; ana deney baştan yeni duvarla kurulur ve yeniden kaydedilir | ~220–240 |
| **H** | Eski duvarla, altı λ ile devam; duvar yalnızca raporda sınırlılık | ~195–212 |

**Önceden yazılmış karar tablosu.** İstila ölçümünün sonucu görülmeden, "λ = 4 dışında da var çıkarsa" için üç yol yazılmıştı: C (eşiği yazılmamıştı; yukarıdaki 0,05 sonuç görüldükten sonra seçildi), F (eskisinin yanına mı yerine mi olduğu yazılmamıştı) ve A. B, D, E, G ve H bu tabloda **yok;** sonuç görüldükten sonra yazıldı. D, E ve F'de eski kolun hangi λ kümesiyle süreceği açık: "yok" λ'lar mı, altı λ mı.

# 2. Hesaplar (sahte veri)

**Eğilim testinin gücü.** İlk sayı tam hükmün olasılığı; ikincisi, λ'lar arası şart aranmadan eğilimin görülme olasılığı (tam hükmü de içerir). Evrimleşen M_zaman'ın ΔF ile orantılı olduğu ve en yüksek ΔF'de (1/64) M = k olduğu varsayıldı; eski biçimin ΔF'leri; koşular arası sd 0,17. "İki tepeli": koşular 0 ya da 0,8 dolayında, ortalama aynı. Altı λ'dan kural 1/1024, 1 ve 1/64'ü seçer; bunlardan yalnızca 1/64 "var" sınıfındadır.

| k | Altı λ (1/1024, 1, 1/64): tam / şartsız eğilim | "Yok" λ'lar (1/1024, 1/4, 1): tam / şartsız eğilim |
|---|---|---|
| 0,10 | 0,49 / 0,74 | 0,17 / 0,41 |
| 0,20 | 0,96 / 1,00 | 0,51 / 0,90 |
| 0,30 | 1,00 / 1,00 | 0,79 / 1,00 |
| 0,20, iki tepeli | 0,33 / 0,55 | 0,12 / 0,29 |

**İki kolun hükmünü karşılaştırmak.** İki kol gerçekte **aynıyken** hükümlerin (tam / tam değil) ayrışma olasılığı, altı λ'lı kümede: k = 0,10 / 0,15 / 0,20 / 0,30 için 0,50 / 0,30 / 0,08 / 0,00; iki tepeli dağılımda 0,19 / 0,32 / 0,44 / 0,48.

**İki kolun M_zaman'ını doğrudan karşılaştırmak** (koşul başına kol başına 32 koşu). Gerçek fark 0 iken eşdeğerlik (±0,10, %90 aralık) gösterme olasılığı 0,50; iki tepeli dağılımda 0,00–0,32. Gerçek fark 0,10 / 0,20 iken farkı yakalama olasılığı (üç koşul için düzeltilmiş) 0,46 / 0,99; iki tepeli dağılımda 0,08–0,16 / 0,35–0,59.

**"Yok" λ'ların taşınması.** Üçünün de yeni genomlarla "yok" kalma olasılığı: gerçek D'ler aynıysa 0,57; λ bilgi taşımıyor ve D genomdan genoma değişiyorsa ~0,1. En az ikisinin kalması 0,94 ve ~0,4.

**Pilot.** Üç göletin hiçbirinde artış görülmezse, evrimin göletlerin en çok %63'ünde takılmayı artırdığı dışlanamaz (%95 sınır); altı gölette %39.

# 3. İtirazlar

| No | Neye | İtiraz |
|---|---|---|
| D1 | A | Belleğin en değerli olduğu üç λ (ΔF 0,42; 0,37; 0,33) dışarıda kalır; üç koşulun ikisi aynı ΔF'de (0,252 ve 0,261), eğilim fiilen iki düzeyle sınanır |
| D2 | A | Sınıflama etkinin büyüklüğüne bakıyor, rakip öngörü ise işarete. "Var" λ'larda işaret iki duvarda aynı; "yok" sayılan λ = 1'de eski duvarda artı, yeni duvarda ayırt edilmiyor |
| D3 | B, E, H (eski kolları altı λ ile sürerse D, F) | Önceden yazılmış tablo, duvara duyarlı λ'ların koşul olmasını önlemek içindi. Bu yasak, sonuç görüldükten sonra ve gücü artıran yönde kaldırılıyor. H'de yerine hiçbir ölçüm de konmuyor |
| D4 | B | Koşullar ve ΔF ekseni eski duvarın genomlarından geliyor. Yeni duvarın evrimi, kendi ortamında ölçülmemiş bir eksene karşı okunur |
| D5 | C | Takılı pay yeterli ölçü değil: 1/16 ile 1/4'ün payı benzer, D'leri ayrı (3,4 standart hata); "var" 0,064 payda bile çıktı |
| D6 | D | İki çalışma λ, koşu uzunluğu ya da ölçüde de ayrılırsa çıkan fark duvara bağlanamaz |
| D7 | E | Ortak çekirdek, yeni kolu eski kolun seçimlerine bağlar. Yeni duvarda en bilgilendirici λ'lar başka olabilir; "hedefe odaklı" olma yararı azalır |
| D8 | B, D, E, F | İki hükmün aynı çıkıp çıkmadığına bakmak yanlış ölçüttür: biri anlamlı öbürü değil diye iki kol farklı sayılamaz (2. bölümdeki ayrışma olasılıkları). Doğrudan karşılaştırmanın gücü de eşdeğerlik için yetersiz |
| D9 | B, D, E, F | İki kol, "tuttu" demek için iki şans verir; hangisinin asıl olduğu baştan yazılmazsa sonuç seçilebilir |
| D10 | F | Bedel yaklaşık iki kat; başka bir duvar kuralının ΔF'ye etkisi üç λ'da ayırt edilmedi, ikinci zincir az şey öğretebilir |
| D11 | G | Kilitli değişiklik kuralını sonuç görüldükten sonra dolanır. Eski duvarla alınmış ölçümler yeni zincirin tabanı olamaz; en az bir halka daha gerekir (~26 birim) |
| D12 | A, B, C, H | Bilinen bir kusurla ana deneyi yürütmek: sonuç tutsa bile "gerçekçi duvarda da tutar mıydı?" sorusu açık kalır ya da yalnızca betimsel yanıtlanır |

# 4. Sorular

1. **Nerede yıkılır?** A–H'nin her biri için onu geçersiz ya da gereksiz kılacak en somut durumu yaz. Bulamıyorsan "bulamadım" de.
2. **Sıralama.** Sekiz yolu ve ilk yanıtındaki kendi önerini birlikte, en iyiden en kötüye sırala. İlk üç için birer cümle gerekçe, sonuncu için neden sonuncu olduğunu yaz. İki yolun birleşimi daha iyiyse onu da sıraya koy.
3. **D ile E.** Yeni çalışma kendi en iyi tasarımıyla mı kurulmalı (D), yoksa karşılaştırılabilirlik için ortak çekirdekle mi (E)? Arada bir biçim varsa yaz.
4. **Küme.** D, E ya da F seçilirse eski kol hangi λ'larla sürmeli: "yok" λ'lar mı, altı λ mı?
5. **Karşılaştırma ölçütü.** D8'e karşı iki kol neyle karşılaştırılmalı? Birincil ölçü, sınır, koşu sayısı ve üç sonuçta (aynı, farklı, ayırt edilemedi) yazılacak cümleler.
6. **İtirazlar.** D1–D12'nin her biri için: yerinde / kısmen / yersiz, bir cümle gerekçeyle.
7. **Pilot.** Kısa bir evrim koşusunda takılı payın artıp artmadığına bakmak duvar sorununu çözer mi; körlüğü bozmayan daha iyi bir gösterge var mı? Ayrıca evrim pilotu, seçilen yoldan bağımsız olarak, evrimden önce başka bir iş için gerekli mi (koşu kaybı oranı, dağılım, hız)?
8. **Kural.** Değişiklik kuralı (ilk ileti, 4. bölüm) burada doğru sonucu mu veriyor? Yeni duvarı birincil yapmak için haklı bir yol var mı, yoksa bu sonuca göre kural değiştirmek mi olur?
9. **Dönüş.** İlk yanıtından farklı düşündüğün her madde için: eski görüş, yeni görüş, seni döndüren cümle. Kendi önerin hâlâ geçerliyse nedenini yaz.
10. Burada yazılı olmayan bir bağ ya da risk var mı?

Dayandığın kaynakları yazar, yıl ve dergiyle listele; emin olmadığın künyenin yanına "emin değilim" yaz.
