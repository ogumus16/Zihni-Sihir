# Güncel durum (3 Aralık 2026, 02:50)

Bu dosya her oturum sonunda güncellenir. Ayrıntı: deney günlüğü iki cilt: proje_paketi/belgeler/o6_deney_tasarimi_2.md (güncel; §24.39'dan itibaren) ve o6_deney_tasarimi.md (proje kökünde; §1–§24.38, arşiv, değiştirilmez), zeka_modeli.md (model; Ö17 üçüncü yazım), 04_DRIVE_DUZENI.md (Colab klasörleri), gemini/ (bağımsız inceleme paketi).

## Sıradaki adım (en güncel)

**3 Aralık 02:26–02:46 (planlama; kullanıcıyla).** Bilgisayar arızalı. Geriye dönük inceleme haftalık kotanın %17'sini kullandı. Karar: belge düzeni sadeleşecek (araştırma ve sonuç belgelerine dokunmadan). (1) 02_GUNCEL_DURUM en çok 3 KB, tarihçe ayrı arşivde. (2) Ekleme yerine yeni küçük dosya (günlük bölümleri, dayanak notları). (3) Katalog: katalog_ortak.md (motor, model, ortak araçlar; "kullanan deneyler" sütunu) + deney başına katalog (katalog_1b.md …); her belge tek satır, ilgili kimliklerle. (4) Kimliklerde deney ön eki (1B:KAR-01, 1C:…); ön eksiz KAR/OLC = 1b; ortak düğümler ön eksiz; hiçbir dosya yeniden adlandırılmaz. (5) Her deney kendi motor sürümünü kilitler. (6) Tam red team ve Gemini yalnızca birincil veri üreten koda ve ön kayda. Reddedilen: 6 karakterlik raf kodu, ayrı bağlantı haritası ve betik, düğümleri dosyalara taşımak. Kurulum yeni bir çalışma oturumunda; başlangıç mesajı aşağıda ("Kurulum oturumu"). N-005, N-006 sonraki denetmen oturumuna kalır. Gemini 7 paketi diskte: YZ_Deney\özet\Gemini kontrolleri\gemini_paketi_7 (özetler doğrulandı).

**1 Aralık 08:20 (çalışma):** Veriye kör Gemini 7 paketi hazırlandı: proje_paketi/gemini/GEMINI_INCELEME_7.md (iki mesaj; ek: zeka_modeli_deney_ozeti.md, isteğe bağlı o6_jax_e.py sürüm 10). Mesaj 1: A1'de κ_h için (a) λ-ölçekli / (b) sabit, tarafsız çerçeveyle (eğilimim pakette yok). Mesaj 2: c kuralı, AS-39 zinciri, yavru durumu tablosu. **Uzun koşu çıktıları, Gemini yanıtı değerlendirilip §24.40'ta kurallar (A1 biçimi, c, AS-39) kilitlenene kadar açılmaz** (tek adımlık geçmiş kararı beklemek zorunda değil). Yanıt: GEMINI_INCELEME_7_yanit.md.

**1 Aralık 07:35–07:43 oturumu (çalışma; red team 17; §24.39). Kullanıcı bilgisayar fanı sorunu nedeniyle duraklattı; iş kaydedildi.**
- §24.38 B, C, D taslakları, sürüm 11 tasarımı ve Ek 2 (d) gereği üreme bölümünün tamamı denetlendi (R17-1…R17-25). Kod değişmedi. Yeni denetim betiği: kod/ortam_E/rt17_kontrol.py `a864eea7f4f39460` (veri okumaz). Uzun koşu çıktılarına bakılmadı.
- **Ana bulgu (Kritik, R17-13/14):** A1 şablonu κ_h'yi tek biçimde belirlemiyor: (a) κ_h = λ/sd² (taslak) ya da (b) κ_h = 1/sd² = 100 sabit; ikisi de parametresiz. (a)'da yavaş iç birim tek algı olayını 1/1024'te %0,5, 1/256'da %2, 1/16'da %27 olasılıkla kaydedebiliyor; ızgaranın alt yarısında bellek kapasitesi bilgiden bağımsız çöküyor, E3'te Ö17'nin (d) dalı yapı gereği tutuyor; (a) ayrıca G-4 ile (κ_u sabit) çelişiyor. A1 bu çözülmeden kilitlenemez.
- B (c kuralı): küçük düzeltmelerle uygulanabilir (10⁶ ile dondurma; 2c tetiği; Kademe 1 nötr geniyle ampirik denetim; "yönlü üst sınır" etiketi yanlış, gerçek ~390; W_in etkin sınırı 5; iki kanallı yeni el ızgarası). R17-2: aday ve θ kırpması uygun.
- D (AS-39 zinciri): kabul; eklenecekler: birebirlik sınamaları, üç halkada ortak tohumlar ve arama belirsizliği tabanı (A1B1 iki λ'da yeniden, ~5 saat), evrim düzeyinde ikinci biçimin yeniden yazımı (B evrime dokunmaz), KAR-06 kararını birincil biçim verir.
- Üreme denetimi: pe_f, pe_s wp ile Sınıf 1; pred_prev, z_prev, dE_prev, gp Sınıf 3; taslakta dE_prev/gp tutarsızlığı (öneri: hepsi kopyalanır). S koşulunda yavru_durum yasak. Yeni durum anahtarları için bütünlük sınaması. §24.35 Ek 1'deki "kuşak" demografik kuşak (ebeveynin doğumdan beri yaşı).
- Dayanak notu N-006 (bekliyor; bekleyen 2: N-005, N-006).
- Bilgisayar (Windows yansısı YZ_Deney\özet\<tarih>) bu oturumda bağlı klasör olmadığı için yazılmadı.
- **Kullanıcı kararı bekleyenler (§24.39 F):** (1) A1 biçimi (a)/(b) ya da ikisi Gemini 7'ye (öneri: Gemini 7; eğilim (b)); (2) c'nin dondurulması, 2c tetiği, nötr gen denetimi; (3) tek adımlık geçmişin kopyalanması; (4) AS-39 yeniden yazımı.
- **Sıradaki:** kararlar → veriye kör Gemini 7 paketi (R17-13 dahil) → sürüm 11 ve aşama C sürüm 7 kodu → ΔF zinciri. İstenirse uzun koşu çıktıları açılabilir (L3 ön koşulu o6_onkosul.py ile). Aşama kapısı değişmedi (AS-13, AS-20, AS-25, AS-32 açık).

## Önceki kayıtlar (07:35 sürümünden, değiştirilmeden)

## Neredeyiz (tek paragraf)
Kademe 1 ve uzun koşu tamamlandı (ışıkla üretime geçiş 0/10). 1b-bellek: hız ve duyu gürültüsü eksenleri geçersiz çıktı (RT-8; gürültüsüz dEin kanalı). Düzeltme: alımda Poisson gürültüsü (κ_u ≈ 259, sabit) ve algısal sayım ölçeği λ (kimyasal, sıcaklık ve algılanan enerji değişimi aynı ölçekle gürültülü). o6_jax_e.py sürüm 6. λ ekseni ΔI'yı besine ve ömre dokunmadan derecelendiriyor: ΔI(T=32) λ = 1/256'da 0,017 → λ = 4'te 0,052 (§24.25). Gemini incelemesinden sonra Ö17 üçüncü kez yazıldı (§24.26; veriden önce, önceki hâller korunuyor): M_zaman, λ ekseni boyunca ΔF sırasıyla artar; N ve E3'te ≈ 0. Koşullar ΔF'ye göre kuralla seçilecek (E3, L1, L2, L3). Aşama C (ΔF ölçümü) tasarlandı (§24.27, red team 8) ve kodlandı (§24.28, red team 9). Gemini kodu inceledi (red team 10, §24.29): λ atık ve organik madde gürültüsünü ölçeklemiyordu (düzeltildi, motor sürüm 7); E3 kuralı artık ΔF_özgün'e dayanıyor; ES Adam kullanıyor; 12 bağımsız tohum; rekabet her λ'da, sürüklenme denetimiyle; evrimden önce L3 rekabet ön koşulu. Colab hız ölçümü bir performans hatası gösterdi (Poisson bütün ızgarada; ~7 kat yavaş); düzeltildi. Aşama C'nin ilk koşusu (Colab L4, 15:00–18:10) λ = 1/1024'te standart testin bir kusurunu gösterdi ve durduruldu (red team 11, §24.30): üremesiz testte enerji sınırsız birikiyor, enerji düzeyi girdisi yapay bir yavaş belleğe dönüşüyordu (seçilen belleksiz genomda M_zamanE = 0,77). Düzeltme: bölünme benzetimi (motor sürüm 8); rekabette ince gözlem (o6_degerC.py sürüm 3). Üçüncü Gemini incelemesi (red team 12, §24.31) ve kendi denetimim (red team 13) standart testte üç sorun daha buldu: brüt kazanç ölçülüyordu (bedeller ve ölüm dışarıda), Gauss algı gürültüsü varyans üzerinden bilgi sızdırıyordu, klonlar kaynağın üstünde başlıyordu. Düzeltmeler (motor sürüm 9, aşama C sürüm 4): ölçü net üretim (Ö17'nin birincil ölçüsü M_zaman da; birim değişikliği veriden önce), alım ve algı gerçek Poisson sayımı, enerji düzeyi algısı da λ ile gürültülü, karışık başlangıç (yarısı kaynakta, yarısı 10–30 hücre uzakta), bölünme benzetiminde tuz geri dönüşü, ES'te azalan σ ve yeni başlangıçlar. Dördüncü Gemini incelemesi (red team 14, §24.32) sürüm 9'da bir kritik sızıntı daha buldu: enerji değişimi algısında bedel (sıcaklık stresi) gürültüsüz sızıyordu; düzeltildi (sürüm 10: kazanç ve bedel ayrı sayılıyor; sızıntı sınaması sürüm 9'da kalıyor, sürüm 10'da geçiyor). Ayrıca goreli_kayip kırpması ve yaşanabilirlik bayrağı. Kullanıcının isteğiyle bir red team turu daha (red team 15, §24.33): algı kanalları tek tek denetlendi (sızıntı yok); ΔF'nin tanımsız durumları kapatıldı (aşama C sürüm 6, 41/41). Beşinci Gemini incelemesi (red team 16, §24.34): "kritik bir engel görmüyorum"; kod değişikliği yok; seçim kurallarının üç uç durumu (ara nokta kıtlığı, aşağı uzatma ile yaşanamazlık, rekabet ön koşulunda r ölçütü) koşudan önce kilitlendi. Öbür sınamalar: 26 + 8 + 11 + 22 + 62 + 16.

## Sıradaki adım (07:35 sürümü)
**1 Aralık 06:50–07:15 oturumu (çalışma; uzun koşu çıktıları açılmadan yazılacaklar; §24.38):**
- Denetmen D-001'i yaptı (N-001…N-004 işlendi; bekleyen not yoktu). Aşama kapısı: Kritik AS-13, AS-20, AS-25, AS-32 açık.
- **AS-28 kodu yazıldı ve kilitlendi:** kod/ortam_E/o6_onkosul.py sürüm 1 `e1a44d6fb09a7e41`; test_o6_onkosul.py `29f3fe8df1e42a2d` (11/11, sentetik). Yalnızca rekabet_<λ>.json okur. §24.37 D'nin iki tanımsız uç durumu kullanıcı kararıyla kapandı: t* = bellekli–belleksiz değerinin ölçüldüğü an ('ilke'); eşik gölet başına ('golet'). Eski kural (R16-3) ve metnin harfi harfine biçimi de raporlanıyor. **L3 rekabet çıktısı artık açılabilir.**
- **Taslaklar (red team bekliyor):** c ≈ 8,59 (c = 3·init_sd + 3·mut_sd·√K, K = 10⁶/447; el ızgarası sınır içinde yeniden kurulacak; T4(b)'nin 10'u c'ye bağlandı); A1: κ_h = λ/sensor_sd², iki havuzlu üretim–yıkım (λ ≤ 1/256'da iç durum ayrık); AS-39: ΔF zinciri A0B0 → A0B1 → A1B1, rekabette yalnızca yavru durumu değişir. Red team soruları R17-1…R17-5.
- Uzun koşunun öbür çıktılarına bakılmadı. Bunlar açıldıktan sonra taslaklarda yapılacak değişiklik "pilot sonrası" damgası alır.
- Dayanak ağı notu: N-005 (bekliyor).
- **Proje düzeni (07:00–07:35, kullanıcıyla):** Proje talimatları kesikti ("Kaynak gösterilemeyen"den sonrası yoktu: körlük, tutumluluk, gizlilik ve güvenlik, teknik bağlam). Tam ve kısaltılmış metin yapıştırıldı; sonunda "— Talimatların sonu —" işareti var; yedeği 01_PROJE_TALIMATLARI.md. Yeni oturum sonu kuralı: Claude dosyaları proje bilgisine kendisi yazar, kullanıcı yüklemez. Deney günlüğü iki cilde ayrıldı: o6_deney_tasarimi.md (kökte, §1–§24.38, arşiv) ve proje_paketi/belgeler/o6_deney_tasarimi_2.md (§24.39'dan itibaren). 00_BENI_OKU.md ve o6_deney_tasarimi_ek_24_18.md kaldırıldı.
- **Sıradaki:** (1) İstenirse uzun koşu çıktılarının açılması (sağlamlık analizinin yarısı; L3 ön koşulu o6_onkosul.py ile). (2) Red team: §24.38 B–D, sürüm 11 tasarımı, Ek 2 (d) gereği üreme bölümünün tamamının D denetimi (pe_f, pe_s, pred_prev, z_prev, uyku, bst, yaş). (3) Veriye kör Gemini 7. (4) Sürüm 11 ve aşama C sürüm 7 kodu. (5) ΔF zinciri. AS-25'in hâlâ planı yok.

**1 Aralık 06:05–06:45 oturumu (çalışma; AS-34 ölçütü):**
- Gemini 6'nın üç yanıtı alındı (gemini/GEMINI_INCELEME_6_yanit.md). Mesaj 3'te Gemini kendi dört sınıflı ölçütünü projenin ikili ölçütüyle birleştirdi ve "ön kayıtlı biçim birincil" önerisini, ön kayıt olmadığı düzeltilince geri aldı.
- **§24.37:** birleşik ölçüt (sınıflar 1 uygulama hatası, 2 ölçüm aracı düzeltmesi, 4 yeni model yapısı, 3 idealleştirme düzeltmesi; sıra 1 → 2 → 4 → 3; varsayılan Sınıf 4; usul katmanı) üç ekle kilitlendi: Sınıf 1 zaman şerhi, veri sonrası Sınıf 1 usulü, D için rekabet düzeyinde çift raporlama.
- Sınıflamalar: AS-28 → 2; A1 → 3 (kalibrasyon kuralı veriden önce tam biçimiyle yazılırsa; yoksa A2 → 4); B → 2 (c veriden bağımsız kuralla, duyarlılık zorunlu); D-Wl, wp → 1 (D notu 27 Kasım kopyasında var; zaman şerhinden geçiyor; aşama C verisini pratikte etkilemiyor); D-h → 3 (kör hakem; bağımsız κ_h olursa 4); D-benzetim → 2 (§24.36'nın Sınıf 3 önerisinden farklı; gerekçe §24.37 D). A2 ve C → 4 (kayıt için).
- Aşama C'nin kalan λ'larının çıktılarına bakılmadı.
- Dayanak ağı notu: N-003. Bekleyen not sayısı 3 (N-001…N-003): **denetmen oturumu önerildi.**

**Onaylanan kararlar (§24.37 G; kullanıcı, 06:24, aşama C'nin kalan çıktıları açılmadan):** (1) A1 birincil (kural yazılamazsa düşer); (2) ΔF tanımı (ii), sınırlı ES birincil; (3) 1b evriminin birincil motoru sürüm 11, yavru durumu aktarılır (A1 geçerse 'paylas', geçmezse 'kopya'); sürüm 10 sağlamlık; (4) AS-28'in yeni kuralı birincil, eski kural da raporlanır.
**Sonucu:** Uzun koşunun çıktıları (sürüm 10, gürültüsüz h, sınırsız ES) birincil analiz değil, sağlamlık analizinin yarısı. Koşul seçimi, birincil biçimle yeniden ölçülen ΔF'den yapılacak; mevcut çıktılardan yapılan seçim yalnızca ön bilgi.
**Sıra (§24.37 G):** kalibrasyon kuralı (A1, κ_h), c kuralı, AS-28 kodu, sürüm 11 tasarımı → red team → veriye kör Gemini incelemesi 7 → sürüm 11 kodu ve sınamaları → ΔF'nin iki biçimle yeniden ölçümü → koşul seçimi. Uzun koşunun çıktıları bu sırayı beklemeden açılabilir; Gemini 7 paketine konmaz.

**29 Kasım 08:00 – 1 Aralık oturumu (çalışma; dayanak ağı oluşturulduktan sonra):**
- Dayanak ağı okundu (37 açık sorun; kritik: AS-13, AS-20, AS-25, AS-32). AS-28'in (rekabet ön koşulunda pencere uyuşmazlığı) L3 verisinden önce kilitlenmesi önerildi; yapılmadı.
- AS-34 (model yapısı ile simülasyon düzeltmesi arasında ölçüt yok) için veriye kör altıncı Gemini incelemesi hazırlandı (gemini/GEMINI_INCELEME_6.md; üç mesaj, sırayla). İlk iki yanıt alındı (dört sınıflı ölçüt; özet §24.36). Üçüncü mesaj (benim ölçütümle karşılaştırma ve "ön kayıtlı biçim" öncülünün düzeltilmesi) gönderilmedi ya da yanıtı bu oturuma gelmedi.
- Kod denetimi: yavru, öğrenilmiş Wl'yi ve wp'yi ebeveynden almıyor (genomdan başlıyor); h = 0. Kademe 1 motorunda da aynı. Model (D notu) aktarım diyor.
- Literatür taraması (Huh ve Paulsson 2011; Kaufmann 2007; Lambert ve Kussell 2014; Zacharioudakis 2007; Spudich ve Koshland 1976; Pleška 2021): hücre içi durum bölünmede sıfırlanmıyor, paylaştırılıyor.
- **zeka_modeli.md düzeltildi:** §5.2 hafıza katmanları tablosu (son sütun) ve D notu, §6 D satırı, §9 Kademe 1 sınırlılık eki, §12 kaynaklar.
- **§24.36:** bulgu, literatür, kararlar, açık sorular, sürüm 11 tasarım taslağı.
- Dayanak ağı notları: N-001, N-002 (bekliyor).
- Bu oturumda aşama C'nin 29 Kasım öğleden sonraki sonucu görülmedi; proje bilgisinde kaydı yok. Bir sonraki oturum önce onu bu dosyaya eklemeli.

**Bu oturumda tamamlanan (10:43 "devam edelim"den sonra):**
- §24.26: Ö17 üçüncü yazım, koşul seçim kuralı, yorum ağacı (a)–(d) ve rekabet denetimi. zeka_modeli.md Ö17 satırı güncellendi.
- §24.27: aşama C tasarımı ve red team 8.
- §24.28: o6_degerC.py sürüm 1, test_o6_degerC.py (18/18), o6_colab_C.ipynb; red team 9 (R9-1…R9-8). Küçük gölette uçtan uca deneme geçti (sayıları veri değil).

**Aşama C koşusu sürüyor** (28 Kasım 23:58'de başladı; TOPLU 32; her λ ~2,5 saat; bitiş tahmini 29 Kasım ~17:00). İlk iki λ'nın ara gözlemi §24.35: ΔF 1/1024'te 0,105, 1/256'da 0,367 (Ö17 yönünde) ama **rekabette bellekli strateji iki λ'da da kaybediyor** (6/6 gölet). İki aday açıklama (yoğunluk; yavrunun boş belleği) ve üç tanı koşusu (T1–T3) veriden önce kayda geçti.

**Sıradaki (29 Kasım 05:45 listesi; 1 Aralık ekleriyle):**
0. **Dayanak ağı** (yeni sohbet; `dayanak_agi.md`): her kavram, ölçü ve karar için tanım, koddaki formül, parametre, varsayım, bağlar ve denetim soruları. Ardından tasarımın iki adım geriden gözden geçirilmesi. Gerekçe: §24.35 Ek 2'deki iki açık (gürültüsüz iç durum, sınırsız ağırlık) düzenli bir varsayım denetimiyle önceden görülebilirdi.
0a. ~~(1 Aralık) Gemini 6'nın üçüncü mesajı; ardından AS-34 ölçütünün kabulü.~~ Yapıldı (§24.37). Kalan: yukarıdaki dört kararın onayı; ardından AS-28 kuralının kodu (rekabet analizinde t* eşleştirmesi), **L3 rekabet çıktısı açılmadan**.
0c. (1 Aralık) Uygulamadan önce red team ile yazılacaklar: A1 ve κ_h kalibrasyon kuralı (tam matematiksel biçim, λ dışında serbest sayı yok); B için c kuralı (yalnızca evrim motorunun parametrelerinden) ve el yazımı başlangıçların sınırla ilişkisi.
0b. (1 Aralık) §24.36'daki açık kararlar: 1b evriminde birincil biçim (sürüm 11, yavruya durum aktarımı, öneri), 'kopya' ya da 'paylas', κ_h (AS-13 ile birlikte). Sonra o6_jax_e.py sürüm 11 kodu, sınamalar, red team.
1. Aşama C'nin bitmesi; kalan λ'larda rekabet işareti ve ΔF–r ilişkisi.
2. T1–T4 tanı koşuları (§24.35 ve Ek 2; kod: bölünmede bellek sıfırlama seçeneği, istila sınaması, yavruya bellek kopyalama).
3. Koşul seçim ölçütünün yeniden değerlendirilmesi (red team + Gemini), sonra koşul seçimi (§24.26; R10-2; §24.33; R16-1…R16-3). λ = 1/1024 yaşanabilir: E3 kurulamazsa ızgaranın aşağı uzatılması (R16-2).
4. ΔI'nın yeni algı modeliyle yeniden ölçümü (R13-3).
5. Aşama D kör pilot, aşama E güç, aşama F ön kayıt. K1-R'den önce R16-7.

## Colab (28 Kasım; NVIDIA L4, 2,33 birim/saat, ~600 birim)
1b evrimli koşu 0,152 ms/adım (toplu 8); ES değerlendirmesi 0,084 ms/adım; K1-R 0,51 ms/adım. Ağır işler Colab'da, kayıt noktalı defterlerle (§24.19). Aşama C çıktıları: YZDeney/sonuclar/es. İlk hız ölçümü (sürüm 6 ile) aday başına 0,68 s idi; neden Poisson örneklemesi (R10-8). Sürüm 7 ile L4'te aday başına 0,156 s (toplu 32). İlk koşu yaklaşık 7,5 birim harcadı; kalan ~588 birim. Colab'da GPU kapasitesi zaman zaman doluyor (14:00'te L4, A100 ve T4 bulunamadı).

## Verilen kararlar (1 Aralık)
- AS-28 kodunun iki uç durumu (kullanıcı, L3 çıktısı açılmadan): t* 'ilke', eşik 'golet' birincil (§24.38 A).
- zeka_modeli.md §5.2 tablosu ve D notu literatüre göre düzeltildi (kullanıcı: "tablodaki durum uygun görünüyor"; "kararları gerekçeleriyle güncelleyelim").
- D notu Wl'yi ve wp'yi kapsar; evrim motoru bu noktada modelden sapıyor. Sürüm 11'de yavru durumu seçeneği (varsayılan kapalı) eklenecek.
- Kademe 1 raporuna sınırlılık: öğrenilen ağırlık değişimleri soya geçmiyordu.
- T3 modele uygun varsayılanın sınaması; T1 karşıolgusal tanı (AS-35).
- Değişiklik sınıflama ölçütü (AS-34) üç ekle kilitlendi (kullanıcı: "§24.37'ye kilitleyelim"; §24.37 A–C). Kilitli ölçüt yalnızca kendi red team'i ve yeni kayıtla değişir.
- Tutumluluk kuralının kapsamı: simülasyon katmanı için deneysel yalıtım, ölçüte 4(b) olarak girdi. Proje talimatlarındaki metin değişmedi.

## Verilen kararlar (29 Kasım öncesi oturum)
- §24.23 kararları onaylandı (kullanıcı: "onaylıyorum").
- Belleksiz aile yapısal maskeyle tanımlanır; aynı motorda yarışabilir (§24.27).
- R9-1: ΔF'de bellekli ailenin en iyisi belleksiz adayları da kapsar (eniyileyici başarısızlığı ΔF'yi negatif yapmasın).
- R9-4: E3 kuralı ızgarada sağlanmazsa ızgara aşağı uzatılır (1/4096, 1/16 384). Bağımsız tohumlar baştan 12 (R10-6).
- Red team 16 (§24.34): seçim kuralı uç durumları (R16-1…R16-3) kilitlendi; bootstrap kapsaması ve rekabet dağıtımı sınırlılık olarak kayıtlı.
- Red team 15 (§24.33): ΔF_özgün tanımı (bellekli yaşayamıyor, belleksiz yaşıyorsa −∞); seçim kurallarının bütün durumları tanımlı.
- Red team 14 (§24.32): enerji değişimi algısında kazanç ve bedel ayrı sayılır; goreli_kayip kısıtlı değeri 0'da kırpar; yaşanabilirlik bayrağı kodda.
- Red team 12–13 (§24.31): standart test ölçüsü net üretim; gerçek Poisson algı; enerji düzeyi algısı λ'lı; karışık başlangıç; tuz geri dönüşü; ES σ 0,25→0,05; yaşanamaz λ kuralı.
- Red team 11 (§24.30): standart testte bölünme benzetimi (params_1b'de açık); ilk koşunun sonuçları keşif olarak saklanıyor.
- Red team 10 kararları (§24.29): E3 kuralı ΔF_özgün'e dayanır; ES Adam ve dönen seçim tohumu; rekabet her λ'da + kendisiyle denetim; L3 rekabet ön koşulu; enerji algısındaki tanh doyması korunur (raporda yazılır).
- Gemini'ye zeka_modeli.md'nin tamamı değil, deneyle ilgili bölümleri verilir.

## Açık sorular ve riskler
- ES'in bellekli çözümü bulup bulamayacağı (elle yazılmış EMA filtresi alt sınır).
- ΔF_özgün eniyileyicinin bulduğu bellekli çözüme bağlı (arama kaynaklı belirsizlik).
- Gürültülü gerçek alımın hayatta kalmaya etkisi (yaşanabilirlik pilotu).
- Evrimin bellekli çözüme erişip erişemeyeceği (yorum ağacında ayrıldı).
- Kademe 1 raporuna eklenecek sınırlılıklar: enerji kanalı gürültüsüzdü; öğrenilen ağırlık değişimleri yavruya geçmiyordu (§24.36).
- 1b'de birincil biçim kararı veri sonrası damgalı (§24.35'ten sonra); iki biçim birlikte raporlanacak (D-h için rekabet düzeyinde de: §24.37 Ek 3).
- A1 ve B pilot sonrası kararlar: ΔF ızgarada iki biçimle yeniden ölçülecek (L4'te λ başına ~2,5 saat). AS-13 ve AS-20 Kritik; aşama D'den ve ön kayıttan önce kapatılmalı ya da gerekçeli sınırlılık olmalı.

## Kesinleşen kararlar (1b-bellek)
- Ortam: karanlık mağara, 128 × 128 × 8; c_decay 0,002, src_R 6; Poisson alım κ_u = kappa_ref (≈ 259).
- Eksen: algısal sayım ölçeği λ; ızgara {1/1024, 1/256, 1/64, 1/16, 1/4, 1, 4}.
- Koşullar: N, E3, L1, L2, L3 (L3 = λ 4); her biri en az 20 tohum; E3, L1, L2 ΔF'den kuralla.
- Ö17 (üçüncü yazım): M_zaman, ΔF sırasıyla artar; N ve E3'te ≈ 0 (TOST). Jonckheere–Terpstra eğilim testi; ömür ortak değişken.

## Sonraki deneyler
K1-R → 1b-bellek → 1c-karar (Ö19) → 1b-öğrenme. Ö18 (rampa) ayrı. Isıl niş: aday.

## Yayın ve dış inceleme
ALIFE 2027 hedefi; katkı beyanı; alan uzmanları; Gemini ile ikinci görüş (bağımsız denetimin yerini tutmaz); künye doğrulaması (Berg ve Purcell 1977; Wadhams ve Armitage 2004; Taylor, Zhulin ve Johnson 1999; Alexandre; Stocker 2012; Beer 2003; Izquierdo ve Bührmann 2008; Strong ve ark. 1998); İngilizce tasarım özeti; bağımsız güvenlik denetimi (AI aşamasından önce).

## Dosya sürümleri
Bkz. KOD_LISTESI.md. Yeni (07:43): kod/ortam_E/rt17_kontrol.py `a864eea7f4f39460` (red team 17 denetim betiği; KOD_LISTESI.md'ye sonraki oturumda eklenecek). o6_onkosul.py sürüm 1 `e1a44d6fb09a7e41`, test_o6_onkosul.py `29f3fe8df1e42a2d`. o6_jax_e.py sürüm 10 `feddeaec49eec69c`; o6_degerC.py sürüm 6 `3e72c2be3898b961`; test_o6_degerC.py `1cb5c0579b1d51d6`; test_o6_e9.py `94f3a3e8831ff532`; o6_colab_C.ipynb (çıktı es_v3). İlk koşunun sonuçları YZDeney/sonuclar/es (keşif). Gemini paketleri: özet\gemini_paketi … özet\gemini_paketi_5; inceleme 6 yalnızca proje bilgisinde (gemini/GEMINI_INCELEME_6.md ve _yanit.md). YZ_Deney\dayanak_agi yansısı denetmen tarafından 1 Aralık 06:45'te yenilendi; N-005 ve N-006 yansıda yok (sonraki denetmen oturumu yeniler). Sonuç dosyaları: bilgi_A.json, bilgi_B.json, bilgi_B_sicrama.json (kullanıcıda), bilgi_eksen_gurultu.json, bilgi_lambda.json (bulutta).

## Bilgisayar
Turbo Boost yeniden açık (işlemci en yüksek durumu %100; 28 Kasım 16:19). Ekran kartı varsayılan güç sınırında (50 W). Uyku kapalı (Colab koşusu süresince; sonra açılacak). Windows 11 Insider (beta) derlemesi: WSL2/CUDA desteği güncellemelerle bozulabilir; dizüstünde uzun koşu olursa güncellemeler duraklatılmalı. Windows Update 5 Aralık'a kadar duraklatılmış. **1 Aralık 07:43: fandan tuhaf ses; kullanıcı yeniden başlatıyor.** Fan sorunu sürerse dizüstünde uzun iş çalıştırılmamalı (ağır işler zaten Colab'da); sıcaklık izlenmeli.

## Paylaşılan belgeler
- "Yapay yaşam deneyi: ne iddia ettik, ne bulduk" (Claude dokümanı).
- "Doğada zekânın ortaya çıkışı: model, deneyler ve güncel durum" (Claude dokümanı).
