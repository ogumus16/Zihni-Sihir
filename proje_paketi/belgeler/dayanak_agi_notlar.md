# Dayanak ağı notları (denetmene)

Bu dosya, dayanak_agi.md'yi değiştiremeyen oturumların denetmene not bıraktığı yerdir. Kurallar dayanak_agi.md'nin başındaki "Erişim kuralı"ndadır.

**Not bırakma kuralları (denetmen dışındaki oturumlar):**
- Yalnızca yeni not ekle; var olan notları silme, değiştirme, sıralarını bozma.
- Her not aşağıdaki biçimde, dosyanın sonuna eklenir. Numara bir öncekinin bir fazlası.
- Etkilenen düğümleri ve açık sorunları kimlikleriyle yaz (ör. CAN-10, AS-13). Bilmiyorsan "düğüm: belirsiz" yaz; denetmen eşler.
- Kod değiştiyse dosya adı, sürüm ve SHA-256'nın ilk 16 karakterini yaz.
- Kararın ya da ölçümün kaydını (o6_deney_tasarimi.md §…) göster; içeriği buraya kopyalama.

**Biçim:**

```
### N-xxx (tarih saat, oturumun kısa adı)
- Ne oldu: tek cümle
- Kayıt: §… / dosya, sürüm, özet
- Etkilenen düğümler: …
- Etkilenen açık sorunlar: … (çözüyor / değiştiriyor / yeni sorun doğuruyor)
- Denetmenden istenen: (isteğe bağlı) ör. "AS-28'i yeniden değerlendir"
- Durum: bekliyor        ← bunu yalnızca denetmen "işlendi (tarih)" yapar
```

---

## Notlar

### N-001 (29 Kasım 2026 08:35, çalışma oturumu: AS-34 Gemini incelemesi sırasında yavru durumu denetimi)
- Ne oldu: Yavrunun plastik girdi ağırlıkları (Wl) ebeveynin öğrenilmiş Wl'sinden değil, mutasyonlu genomdaki W_in'den başlatılıyor; öğrenilen ağırlık değişimleri soya geçmiyor. B modülünün tahmin ağırlıkları (wp) da yavruda 0. Aynı kural Kademe 1 motorunda da var.
- Kayıt: o6_jax_e.py sürüm 10 (`feddeaec49eec69c`), `step` üreme bölümü: `Wl=setd(new['Wl'], Gc[:, a:b_].reshape(M, H, I_IN))`, `wp=setd(new['wp'], 0.0)`, `h=setd(new['h'], 0.0)`. o6_jax.py (Kademe 1, kilitli) aynı satırlar. Bölünme benzetiminde (CAN-19) Wl, wp ve h korunuyor. Model tarafı: zeka_modeli.md §5.2 "Hücrenin hafıza katmanları" tablosu (protein durumları: kalıtsal değil; düzenleyici ağ durumu: bölünmede kısmen; epigenetik: çoğunlukla evet) ve "D kuralına not". Kod değişmedi.
- Etkilenen düğümler: CAN-18, CAN-19, CAN-12, CAN-10, KAR-13; dolaylı OLC-06 (M_plast).
- Etkilenen açık sorunlar:
  - AS-24 (genişletiyor): Sorun yalnızca h ile sınırlı değil. §5.2 tablosuna göre h hızlı katmana (protein durumları) karşılık geliyor; kalıtılmaması modelle uyumlu sayılabilir, çünkü zaman sabiti (2–20 adım) kuşak süresinin (450–1070 adım) çok altında. Wl ise yavaş, deneyimle yazılan katman (düzenleyici ağ ya da epigenetik); kalıtılmaması modelin "bölünmede kısmen ya da çoğunlukla evet" varsayımıyla çelişiyor. Wl için de varsayımlar ayrışıyor: model (kısmen ya da çoğunlukla aktarılır), evrim motoru (genomdan yeniden başlar), ölçü (bölünme benzetiminde tamamen korunur).
  - AS-19 (değiştiriyor): Evrimde eta serbest, ama öğrenilen değişimler bireyle birlikte yok oluyor; plastisite yalnızca birey içinde değer üretebilir (Baldwin etkisi yolu açık, öğrenilen durumun aktarımı kapalı).
  - Yeni sorun adayı: Kademe 1'deki "plastisite bu ortamda zararlı; B ile bellek kullanımı daha düşük" sonucu, öğrenilen değişimlerin kalıtılmadığı bir motorda elde edildi. Bu, modelin D notundan sapan bir varsayım; Kademe 1 raporunda sınırlılık olarak yazılmalı mı, değerlendirilmeli.
  - KAR-13 (T3) tanımına not: Dayanak ağında "kopyalama belleği iki kat taşır, paylaştırma her biri yarı genlik" deniyor. h derişim türünden bir büyüklükse, bölünmede hücre hacmi ve molekül sayısı birlikte yarıya iner, derişim korunur. Fiziksel karşılık "yarı genlik" değil, "kopyalama + binom paylaştırma gürültüsü" olur.
- Denetmenden istenen: AS-24'ü Wl ve wp ile genişlet; KAR-13'teki paylaştırma tanımını değerlendir; Kademe 1 sınırlılığı için yeni açık sorun gerekip gerekmediğine karar ver.
- Durum: işlendi (1 Aralık 2026 06:45, denetmen; bkz. D-001)

### N-002 (1 Aralık 2026 06:00, çalışma oturumu: yavru durumu için literatür, model tablosu düzeltmesi, sürüm 11 kararı)
- Ne oldu: Bölünmede hücre içi durumun aktarımı literatürle denetlendi; zeka_modeli.md §5.2 tablosu ve D notu düzeltildi; motor için yavru durumu seçeneği (sürüm 11) karar olarak kaydedildi, kod yazılmadı.
- Kayıt: o6_deney_tasarimi.md §24.36; zeka_modeli.md §5.2 (tablo, D notu), §6 D satırı, §9 Kademe 1 sınırlılık eki, §12 "Bölünmede hücre içi durumun aktarımı" alt bölümü. Kod değişmedi (o6_jax_e.py sürüm 10, `feddeaec49eec69c`).
- Etkilenen düğümler: CAN-18, CAN-19, CAN-10, CAN-11, CAN-12, OLC-15, KAR-06, KAR-10, KAR-11, KAR-13.
- Etkilenen açık sorunlar:
  - AS-24 (değiştiriyor): Model tarafı netleşti. Wl ve wp'nin yavruya aktarılmaması yazılı belirtimden sapma; h'nin sıfırlanması bir idealleştirme. Çözüm sürüm 11'e ve birincil biçim kararına bağlı; açık kalır.
  - AS-35 (değiştiriyor): T1 ekolojinin benzetimi değil, karşıolgusal bir tanı. Model ve literatüre uygun varsayılan sıfırlama değil, aktarım.
  - AS-13 (bağ kuruyor): Bölünmede paylaştırma gürültüsü ile iç durum gürültüsü için tek bir kalibrasyon kuralı (κ_h) önerildi; karar yok.
  - AS-34 (değiştiriyor): Gemini incelemesi 6 iki mesajla ilerledi; dört sınıflı ölçüt önerildi (§24.36'da özet), kabul edilmedi. Gemini ayrıca tutumluluk kuralının simülasyon gerçekçiliği kararlarına uygulanmasını kapsam kayması saydı.
  - Kademe 1 sınırlılığı (N-001'deki aday): karar olarak kaydedildi (§24.36 karar 4).
- Denetmenden istenen: CAN-18'in "Varsayımlar" ve "Denetim (c)" alanlarını §24.36'ya göre güncelle (model tarafı artık tablo ve literatürle tanımlı). KAR-13 ve KAR-11 tanımlarını yeniden değerlendir. Kademe 1 sınırlılığı için ayrı bir açık sorun ya da sınırlılık kaydı gerekip gerekmediğine karar ver. N-001'deki "yarı genlik" notu bu notla birlikte işlenebilir.
- Durum: işlendi (1 Aralık 2026 06:45, denetmen; bkz. D-001)

### N-003 (1 Aralık 2026 06:30, çalışma oturumu: değişiklik sınıflama ölçütünün kilitlenmesi ve dört durumun sınıflanması)
- Ne oldu: Gemini incelemesi 6'nın birleşik ölçütü (dört sınıf, sıra 1 → 2 → 4 → 3, varsayılan Sınıf 4, usul katmanı) üç ekle (Sınıf 1 zaman şerhi, veri sonrası Sınıf 1 usulü, D için rekabet düzeyinde çift raporlama) kilitlendi; AS-28, A1, B ve D bu ölçütle sınıflandı. Kod değişmedi.
- Kayıt: o6_deney_tasarimi.md §24.37 (ayrı dosya: o6_deney_tasarimi_ek_24_37.md; §24.36'nın arkasına eklenecek). Gemini yanıtları: gemini/GEMINI_INCELEME_6_yanit.md. Kod: o6_jax_e.py sürüm 10 (`feddeaec49eec69c`), o6_degerC.py sürüm 6 (`3e72c2be3898b961`); ikisi de değişmedi.
- Etkilenen düğümler: KAR-10, KAR-06, OLC-16, OLC-17, CAN-01, CAN-10, CAN-11, CAN-12, CAN-18, CAN-19, OLC-09, OLC-10, OLC-12, KAR-13, KAR-14.
- Etkilenen açık sorunlar:
  - AS-34 (çözüyor, aday): Ölçüt artık yazılı ve kilitli (§24.37 A–C). Kapanış denetmenin kararı.
  - AS-28 (değiştiriyor): Sınıf 2. Düzeltme: kendisiyle yarışın r'si, aynı tohumdaki r_tukenme_oncesi'nin t* anında hesaplanır; eşik üç |r_kendi(t*)|'nin en büyüğü; yeni koşu ve serbest parametre yok. L3 rekabet çıktısı açılmadan kilitlenecek; eski ve yeni kural birlikte raporlanacak. Kod yazılmadı.
  - AS-13 (değiştiriyor): A1 Sınıf 3, kalibrasyon kuralının tam biçimiyle veriden önce yazılması koşuluyla; aksi hâlde A2 (Sınıf 4). Pilot sonrası karar; ΔF düzeyinde iki biçim bütün ızgarada. Birincil biçim onay bekliyor.
  - AS-20 ve AS-37 (değiştiriyor): B Sınıf 2 + parametre şerhi; c veriden bağımsız kuralla, iki aileye ve bütün genlere. ΔF tanımı (i)/(ii) Sınıf 2 işlemselleştirme kararı; onay bekliyor.
  - AS-24 (değiştiriyor): D üç parçaya ayrıldı. Wl ve wp: Sınıf 1 (D kuralı ve §5.2 D notu 27 Kasım kopyasında var, §24.35'ten önce; zaman şerhinden geçiyor; veri sonrası bulundu damgası; aşama C verisini pratikte etkilemiyor). h: Sınıf 1 değil (önceki belirtim h'nin aktarımını söylemiyordu; düzeltme ara gözlemden sonra); kör hakem kararı Sınıf 3 (kopyalama ya da A1 kuralıyla paylaştırma); bağımsız κ_h Sınıf 4. Bölünme benzetimi: Sınıf 2, seçilen motor kuralına uydurulur. D-h için ΔF ve rekabet düzeyinde çift raporlama zorunlu (Ek 3).
  - AS-32 (bağ kuruyor): B ve ΔF tanımı (ii), (b) dalının bilgisizliği sorununa doğrudan yanıt adayı.
- Denetmenden istenen: KAR-10'un Durum ve Denetim (c) alanını §24.37'ye göre güncelle; AS-34'ün kapanıp kapanmayacağına karar ver. KAR-06, OLC-16 ve OLC-17'ye AS-28 kuralını işle. CAN-18'de D'nin üç parçalı sınıflamasını N-002 ile birlikte işle. KAR-14'te T4(b) ile B'nin c kuralı arasındaki ilişkiyi not et.
- Durum: işlendi (1 Aralık 2026 06:45, denetmen; bkz. D-001)

### N-004 (1 Aralık 2026 06:50, çalışma oturumu: dört birincil biçim kararının onayı)
- Ne oldu: §24.37 F'deki dört öneri, aşama C'nin kalan çıktıları açılmadan kullanıcı tarafından onaylandı; uzun koşunun çıktıları (sürüm 10, gürültüsüz h, sınırsız ES) birincil analiz değil, sağlamlık analizinin yarısı oldu. Kod değişmedi.
- Kayıt: o6_deney_tasarimi.md §24.37 G (onay 06:24). Kod: o6_jax_e.py sürüm 10 (`feddeaec49eec69c`), o6_degerC.py sürüm 6 (`3e72c2be3898b961`); değişmedi.
- Etkilenen düğümler: KAR-01, KAR-02, KAR-03, KAR-06, KAR-13, KAR-14, CAN-10, CAN-11, CAN-18, CAN-19, OLC-10, OLC-12, OLC-16, OLC-17.
- Etkilenen açık sorunlar:
  - AS-13 (değiştiriyor): A1 birincil; kalibrasyon kuralı red team ve Gemini 7'den geçmezse düşer.
  - AS-20, AS-37 (değiştiriyor): ΔF tanımı (ii); |θ| ≤ c sınırlı ES birincil; c kuralı yazılacak.
  - AS-24 (değiştiriyor): 1b evriminin birincil motoru sürüm 11 (yavru durumu aktarılır; 'paylas' ya da 'kopya' A1'e bağlı); sürüm 10 sağlamlık.
  - AS-28 (değiştiriyor): yeni kural birincil; eski kural da raporlanır.
  - AS-32 (bağ kuruyor): koşul seçimi birincil biçimle yeniden ölçülen ΔF'den yapılacak; mevcut çıktılardan seçim yalnızca ön bilgi.
- Denetmenden istenen: KAR-01…KAR-03'ün Durum alanına, koşul seçiminin yeniden ölçülen ΔF'ye bağlandığını işle. N-003 ile birlikte işlenebilir.
- Durum: işlendi (1 Aralık 2026 06:45, denetmen; bkz. D-001)

### N-005 (1 Aralık 2026 07:10, çalışma oturumu: uzun koşu çıktıları açılmadan AS-28 kodu ve üç kural taslağı)
- Ne oldu: AS-28 kuralının kodu yazılıp kilitlendi (L3 rekabet çıktısı açılmadan). §24.37 D'nin tanımsız iki uç durumu kullanıcı kararıyla kapandı: t* her durumda bellekli–belleksiz değerinin ölçüldüğü an; eşik gölet başına (üç kendisiyle yarışının o göletin t*'ındaki |r| değerlerinin en büyüğü). c kuralı, A1/κ_h kalibrasyon kuralı ve AS-39 kuralı taslak olarak yazıldı; red team ve Gemini 7 bekliyor. Motor ve aşama C kodu değişmedi.
- Kayıt: o6_deney_tasarimi.md §24.38. Yeni kod: kod/ortam_E/o6_onkosul.py sürüm 1 `e1a44d6fb09a7e41`, test_o6_onkosul.py `29f3fe8df1e42a2d` (11/11, sentetik). Değişmeyen: o6_jax_e.py sürüm 10 `feddeaec49eec69c`, o6_degerC.py sürüm 6 `3e72c2be3898b961`.
- Etkilenen düğümler: KAR-06, OLC-16, OLC-17 (AS-28 kodu); CAN-10, CAN-01, CAN-18, CAN-19, KAR-13 (A1/κ_h taslağı); CAN-11, OLC-09, OLC-10, OLC-12, KAR-14 (c taslağı); KAR-01…KAR-03, OLC-12 (AS-39 taslağı).
- Etkilenen açık sorunlar:
  - AS-28 (çözüyor, aday): kod yazıldı ve kilitlendi; iki uç durum veriden önce kapandı. Eski kural (R16-3) ve §24.37 D'nin harfi harfine yazımı birlikte raporlanıyor. Kapanış denetmenin kararı.
  - AS-20, AS-37 (değiştiriyor): c taslağı c = 3·init_sd + 3·mut_sd·√K, K = 10⁶ / 447 ≈ 2237 → c ≈ 8,59 (kuşak süresi §24.35 Ek 1'den, ortam ölçüsü olarak). Kutu sınırı iki aileye ve bütün aranan genlere. El yazımı ızgarası sınır içinde yeniden kurulacak (kırpma değil). T4(b)'nin 10'u c'ye bağlandı. Red team soruları R17-1 (yönlü seçilim √K yerine K), R17-2 (sınırda kırpmanın ES gradyanına yanlılığı).
  - AS-13 (değiştiriyor): A1 taslağı κ_h = κ_c = λ/sensor_sd²; iki havuzlu üretim–yıkım (Bin yıkım, say() üretim). λ dışında serbest sayı yok. Sonuç: λ ≤ 1/256'da tek molekül > 1 h birimi (iç durum ayrık ve sıçramalı). Red team soruları R17-3 (döngüsellik: düşük λ'da ΔF'nin düşmesi kısmen yapı gereği; E3 ve R16-2'ye etkisi), R17-4 (tam ölçek eşlemesi; bir çarpan eklemek A1'i A2'ye düşürür), R17-5 (Wl, wp için paylaştırma yok).
  - AS-24 (değiştiriyor): 'paylas' biçimi iki havuz için tanımlandı (yavru 2B, ebeveyn 2(n − B)); işaretli h'nin paylaştırılması sorusuna yanıt adayı. Ek 2 (d) üreme bölümü denetimi hâlâ yapılmadı.
  - AS-39 (çözüyor, aday): ΔF düzeyinde zincir A0B0 → A0B1 → A1B1 (önce sınır, sonra iç gürültü; ek bir ızgara, ~17,5 saat L4). Rekabette genomlar sabit, yalnızca yavru durumu değişiyor (D tek başına). Evrimde ikinci biçim yalnızca değişen tek etkenle; "hepsi eski" biçim evrimde koşulmuyor. Taslak.
  - AS-32 (bağ kuruyor): c taslağı ve zincir, (b) dalının bilgisizliğine yanıtın uygulanabilir biçimi; (c) dalı olasılığı yorum ağacında hâlâ yazılı değil.
  - AS-25: dokunulmadı.
- Denetmenden istenen: AS-28'in kapanıp kapanmayacağına karar ver (KAR-06, OLC-16, OLC-17'ye kodu ve iki uç durum kararını işle). AS-39'u taslak zincire göre güncelle. AS-13, AS-20, AS-37 düğümlerine taslakları "red team bekliyor" olarak işle. R17-3'ün (A1 kuralının E3 ve aşağı uzatmaya etkisi) yeni bir açık sorun gerektirip gerektirmediğini değerlendir.
- Durum: işlendi (3 Aralık 2026, denetmen; bkz. notlar/D-002.md)

### N-006 (1 Aralık 2026 07:43, çalışma oturumu: red team 17, §24.38 taslakları ve üreme bölümünün D denetimi)
- Ne oldu: c kuralı (B), A1/κ_h kuralı (C) ve AS-39 zinciri (D) red team'den geçti; Ek 2 (d) gereği üreme bölümünün tamamı D belirtimine göre denetlendi; sürüm 11 taslağı güncellendi. Kod (motor, aşama C) değişmedi; yalnızca bir denetim betiği eklendi.
- Kayıt: o6_deney_tasarimi_2.md §24.39. Yeni betik: kod/ortam_E/rt17_kontrol.py `a864eea7f4f39460` (formül ve canlısız iki havuz benzetimi; veri okumaz). Değişmeyen: o6_jax_e.py sürüm 10 `feddeaec49eec69c`, o6_degerC.py sürüm 6 `3e72c2be3898b961`.
- Etkilenen düğümler: CAN-01, CAN-02, CAN-10, CAN-11, CAN-18, CAN-19, OLC-09, OLC-10, OLC-12, OLC-20, KAR-01, KAR-02, KAR-06, KAR-07, KAR-13, KAR-14.
- Etkilenen açık sorunlar:
  - AS-13 (yeni sorun doğuruyor; Kritik önerisi): Şablon κ_h'yi tek biçimde belirlemiyor: (a) κ_h = λ/sd², (b) κ_h = 1/sd² sabit; ikisi de parametresiz (R17-13). (a)'da yavaş iç birim tek algı olayını 1/1024'te %0,5, 1/256'da %2, 1/16'da %27 olasılıkla kaydedebiliyor; ızgaranın alt yarısında bellek kapasitesi bilgiden bağımsız çöküyor ve E3'te Ö17'nin (d) dalı yapı gereği tutuyor (R17-14). (a) ayrıca G-4 ile (κ_u sabit) çelişiyor (R17-15). Karar bekliyor; öneri Gemini 7.
  - AS-15 (değiştiriyor): A1 say() çağrılarını çoğaltıyor; kuyruk aykırı değerinin düzeltilmesi sürüm 11'e önerildi (R17-17).
  - AS-20, AS-37 (değiştiriyor): c kuralı küçük düzeltmelerle uygulanabilir: 10⁶ ile dondurma (R17-7), sınır tetiği 2c (R17-6), Kademe 1 nötr geniyle ampirik denetim (R17-10), "yönlü üst sınır" etiketi yanlış (~390, R17-1), W_in'de etkin sınır 5 (R17-11; AS-22), iki kanallı yeni el ızgarası (R17-12).
  - AS-24 (değiştiriyor): Üreme bölümü denetimi yapıldı (§24.39 D). pe_f, pe_s wp ile Sınıf 1; pred_prev, z_prev, dE_prev, gp Sınıf 3; taslakta dE_prev/gp ile z_prev/pred_prev arasında tutarsızlık, öneri hepsini kopyalamak. S koşulunda yavru_durum yasak; yeni durum anahtarları için bütünlük sınaması. 1b'de B modülü davranışa girmiyor.
  - AS-27 (bağ kuruyor): zincir halkaları arasında arama belirsizliği tabanı önerildi (R17-21).
  - AS-39 (değiştiriyor): zincir kabul; birebirlik sınamaları (R17-20), ortak tohumlar ve gürültü tabanı (R17-21), evrim düzeyinde ikinci biçimin yeniden yazımı (B evrime dokunmaz; R17-22), KAR-06 kararını birincil biçim verir (R17-24).
  - OLC-20 (not): §24.35 Ek 1'deki "kuşak" = ebeveynin doğumdan beri yaşı (demografik kuşak), bölünmeler arası süre değil (ebeveynin yaşı bölünmede sıfırlanmıyor).
  - AS-25: dokunulmadı.
- Denetmenden istenen: R17-13/14'ün AS-13'e yeni alt sorun olarak mı, ayrı bir açık sorun olarak mı işleneceğine karar ver; OLC-20 tanımına kuşak ölçüsünün anlamını ekle; CAN-18'e §24.39 D tablosunu işle.
- Durum: işlendi (3 Aralık 2026, denetmen; bkz. notlar/D-002.md)

---

## Denetmen kayıtları

### D-001 (1 Aralık 2026 06:45, denetmen oturumu)
- İşlenen notlar: N-001, N-002, N-003, N-004.
- Hash doğrulaması (bilgisayar bağlı, 06:37): özet\surum10 ve kilitli Kademe 1 dosyaları KOD_LISTESI.md ile aynı (o6_jax_e.py `feddeaec49eec69c`, o6_degerC.py `3e72c2be3898b961`). Yeni kod sürümü yok.
- Kaynak denetimi: §24.36 ve §24.37 (A–G) proje bilgisindeki o6_deney_tasarimi.md'de var; N-003'teki "ayrı dosya, eklenecek" notu artık geçersiz.
- Güncellenen düğümler: 0.1, CAN-10, CAN-11, CAN-12, CAN-18, CAN-19, OLC-09, OLC-10, OLC-12, OLC-16, OLC-17, KAR-01, KAR-02, KAR-03, KAR-06, KAR-10, KAR-11, KAR-13, KAR-14.
- Açık sorunlar: AS-34 kapandı (Kapanan bölümüne taşındı). AS-38 (Kademe 1: öğrenilen değişimler soya geçmiyordu) açıldı ve sınırlılık olarak kapanan bölümüne yazıldı. AS-39 yeni (üç değişiklik birlikte geçiyor; etkenler ayrılamıyor; Önemli). AS-35 Önemli → Küçük. AS-13, AS-20, AS-24, AS-28, AS-32, AS-37 güncellendi; kapanmadı.
- KAR-13: "yarı genlik" ifadesi fiziksel karşılık değil; kopyalama + binom paylaştırma gürültüsü (N-001). İşaretli durumların (h, wp) paylaştırılması red team sorusu olarak kayıtlı.
- Aşama kapısı: Kritik dört sorun (AS-13, AS-20, AS-25, AS-32) açık. Aşama D'ye ve ön kayda geçilemez.
- Zamana bağlı uyarılar: AS-28 kodu L3 rekabet çıktısı açılmadan; AS-39 ΔF yeniden ölçülmeden önce; sürüm 11 kodundan önce üreme bölümünün bütün D denetimi (§24.37 Ek 2 (d)).
- Yansı: YZ_Deney\dayanak_agi yenilendi. Klasörde ayrıca GEMINI_INCELEME_6.md var (yansının parçası değil; silinmedi).

