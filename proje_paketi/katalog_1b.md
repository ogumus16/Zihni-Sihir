# Katalog: 1b-bellek

11 Aralık 2026 (02:02'den: §24.64 D-012'nin kararları, R20-1 yuvarlaması, talimat sürümü 5, §24.63 düzeltmeleri, tanı koşulları, A0B0 T4 okuma kuralı, Gemini 8; olcum_A0B0_T4.py, test_olcum_A0B0_T4.py, colab_e11.py, GEMINI_INCELEME_8.md; önceki: 10 Aralık 2026 (15:38'den: §24.63 R20-2 kararı, gevşeme sınırlılığı, Gemini sorusu, Colab; 11:45'ten: §24.62 motor sürüm 11, sınamalar, red team 20; 11:40'tan: §24.61 B2 kararı, D1–D4; 09:20–09:45: §24.60 D-010'un bıraktıkları; 07:45–08:10: §24.59 §24.58 E1 kararları, iki basamaklı 2c tetiği, iş sırası; önceki: 9 Aralık 07:10–08:00: §24.55 §24.54 düzeltmeleri; §24.56 T2 × 'kopya' kilitleri; §24.57 genom inceleme planı; §24.58 A0B0 genom incelemesi, veri sonrası; inceleme_A0B0.py; önceki: §24.54 T2 açma: A0, D acma_T2.py, C0–C5; acma_T2.py ve test_acma_T2.py; §24.53 T2 açma usulü; colab_T2.py ve wsl_sinama.sh; 8 Aralık: §24.52 T2 koşusu başladı; §24.51 T2 λ kümesi kararı; 7 Aralık: §24.50 o6_istila.py sürüm 2; 4 Aralık: §24.49 T2 D1–D5 kararları, E = 48, (ii) ΔF_K çıktı; §24.48 o6_istila.py; §24.47 kararlar; §24.46 T1–T3 tasarımı ve red team 19, veri sonrası; önceki: §24.45 A0B0 değerlendirmesi ve rekabet serileri, §24.43, §24.44). 1b'ye özgü belgeler ve günlük bölümleri; her belge ya da bölüm tek satır. Yollar proje_paketi/'ne göredir; o6_deney_tasarimi.md proje kökündedir. Motor, model ve ortak araçlar: katalog_ortak.md. Düğümlerin tanımı dayanak_agi.md'de (OLC, KAR = 1b).

## Kimlik kuralı
- Deneye özgü kimlikler deney ön eki alır: 1B:, 1C:, K1R:, O18: (ör. 1C:KAR-01).
- Ön eksiz KAR ve OLC 1b'dir (KAR-06 = 1B:KAR-06).
- Ortak motor ve model düğümleri (ORT, CAN) ön eksizdir.
- Hiçbir dosya yeniden adlandırılmaz; eski belgelerdeki kimlikler olduğu gibi okunur.
- AS-, N-, D-, R- ve § numaraları proje boyunca tek sıradır; ön ek almaz (kurulumda eklendi).

## Dosya düzeni
- Yeni günlük bölümleri tek tek dosyaya: belgeler/gunluk/24_NN.md (§24.40 → 24_40.md).
- Yeni dayanak notları tek tek dosyaya: belgeler/notlar/N-NNN.md; denetmen kayıtları belgeler/notlar/D-NNN.md.
- Not biçimi: başlık `### N-NNN (tarih, oturum türü: konu)`, sonra maddeler: Ne oldu; Kayıt (§, dosya, kod sürümü ve özeti); Etkilenen düğümler; Etkilenen açık sorunlar; Denetmenden istenen; Durum (bekliyor / işlendi). Gerekirse ek madde (ör. Değişenler) Kayıt'tan sonra gelir. Numara vermeden önce notlar/ listelenir. (N-008 ile eklendi.)
- Var olan o6_deney_tasarimi_2.md ve dayanak_agi_notlar.md olduğu gibi kalır ve eklenmez. o6_deney_tasarimi.md (cilt 1) değiştirilmez.
- Yeni ya da değişen her dosya için bu kataloğa bir satır eklenir ya da satırı güncellenir.

## Satırlar: yol ya da § | konu | ilgili kimlikler

Günlük: §24.39 ve sonrası belgeler/o6_deney_tasarimi_2.md; §24.38'e kadar o6_deney_tasarimi.md (cilt 1); §24.40'tan sonra belgeler/gunluk/24_NN.md.

### Kritik yol

**Güncel kayıtlar (κ_h, c, yavru durumu, AS-39, açılış)**
| Yol ya da § | Konu | İlgili kimlikler |
|---|---|---|
| belgeler/gunluk/24_64.md (§24.64) | D-012 Ek kararları (A1–A6); **B R20-1 rastgele yuvarlama** (kullanıcı 02:02; `havuz_adim` ve `paylas_bol`'un B'si; Sınıf 1; ek varyans ≤ ¼, durağan payı ≲ %0,83; algı dalıyla ayrıklık sınırlılığı; kod `b9907bbd15b17ebc`, sınamalar 71/71; `paylas_bol` genişletmesi onay bekliyor); C talimat sürümü 5; D §24.63'ün dört düzeltmesi (KAR-06, T3 ve A0B0 genomlarında R20-2 etkisiz); E tanı koşulları (T4 sınaması, motor özeti künyede, Gemini 8 değişiklik isterse yeniden koşu), kart türü kuralı, TF32 (kısmen doğrulandı), G-a yeniden yazıldı, G-b ertelendi; **F A0B0 T4 yeniden ölçümü: ε = 0,05, eşleşmiş jackknife-t, Bonferroni, sınıflama ve karar, karşılıklar (onay bekliyor)**; yan bulgu: 12 tohumlu yüzdelik bootstrap kapsamı ~0,86; G Gemini 8; H Colab hücreleri; I R21-1…R21-4, katalogda olmayan bağlar | CAN-10, CAN-12, CAN-18, CAN-19, OLC-12, OLC-13, OLC-21, KAR-06, KAR-07, KAR-12, KAR-13; AS-15, AS-22, AS-27, AS-42, AS-43; N-035 |
| kod/ortam_E/olcum_A0B0_T4.py | A0B0 genomlarının sürüm 10 ile T4'te yeniden ölçümü ve §24.64 F okuma kuralı (yardımcı; `9e12e612c6dadccd`; `--asama olc` ekrana sayı yazmaz, `--asama oku` karar) | OLC-12, OLC-21, KAR-07; AS-27, AS-42; N-035 |
| kod/ortam_E/test_olcum_A0B0_T4.py | olcum_A0B0_T4.py sınamaları (26/26, sahte girdi; `5b15f6a6d1f93945`) | OLC-12; AS-27, AS-42; N-035 |
| kod/ortam_E/colab_e11.py | Colab hücreleri: sürüm 11 T4 sınaması, A0B0 T4 ölçümü (ONAY), okuma (yardımcı; `965e6f1357b1fe61`). Diskte özet\\e11_colab | AS-42, AS-43; N-035 |
| gemini/GEMINI_INCELEME_8.md | Veriye kör Gemini 8: Mesaj 1 motor sürüm 11 (S1 kod, S2 R20-1, S3 G-c R20-2, S4 G-a, S5 bağ); Mesaj 2 T1, T3, T2 × 'kopya' tasarımları ve kilitli okumaları, iki basamaklı tetik taslağı, kart türü ve A0B0 T4 kuralı, bootstrap kapsamı (S6–S10); gönderilmedi. Diskte özet\\Gemini kontrolleri\\gemini_paketi_8 | CAN-10, CAN-18, CAN-19, OLC-12, KAR-12, KAR-13; AS-22, AS-27, AS-42; N-035 |
| belgeler/gunluk/24_63.md (§24.63) | R20-2 kararı (kullanıcı 15:30; veriden önce): A 'kopya' Wl = clip(Wl_e + (clip(W_in(G_y)) − clip(W_in(G_e)))), literatür (Lambert ve Kussell 2014, Zacharioudakis 2007, Kacser ve Burns 1981), kod `9c935f1cab7be6ce`, sınamalar 62/62; B sınırlılıklar (anlık kaydırma, anne etkisi gecikmesi Kirkpatrick ve Lande 1989, çıkarılamayacak sonuç, nakil, kapsam); C Gemini sorusu G-a…G-c ve karar kuralı (tutumluluk); D GTX 1650 yerine Colab; E denetmene (§24.62 D1, R20-1) | CAN-18, KAR-06, KAR-13, OLC-21; AS-22, AS-24, AS-25, AS-38, AS-42; N-034, D-012 |
| belgeler/gunluk/24_62.md (§24.62) | Motor sürüm 11 (veri yok): A kod (ic_gurultu, yavru_durum, say_duzelt, benzetim_sifirla; binom, havuz_adim, paylas_bol, yavru_kopya; tani; say_duzelt k ≤ son düzeltmesi); B sınamalar (1)–(13) 60/60 (birebirlik bayt düzeyinde; ekran kartı bekliyor); C red team 20: R20-1 Gauss dalında tam sayı olmayan havuz, **R20-2 'kopya' Wl formülü kırpma kaybını taşıyor (soy içinde kayma; nakilde hata), düzeltme önerisi**, R20-3 F_son < 1 oranı %46, R20-4…R20-6; D kararlar (tanılarda kullanım, R20-2, R20-1) | CAN-02, CAN-10, CAN-12, CAN-18, CAN-19, KAR-11, KAR-13, OLC-20; AS-13, AS-15, AS-22, AS-24, AS-35, AS-38, AS-39, AS-42; N-033, D-012 |
| belgeler/gunluk/24_61.md (§24.61) | B2 kararı (kullanıcı 11:34; sınırlı ES verisinden ve T-ön'den önce): §24.60 C (a), D-011 D1–D4 ile. A1 R17-6'nın "değişti"si iki basamakta ayrı (tam: §24.40 C ayırt edilme kuralı, etiket T'yi bekler; ucuz: eşleşmiş bootstrap farkı 0'ı içerir, T varsa [−T, T] içinde, geriye dönük denetim, seçim değişmez); A2 R2 eşleşmiş G farkı 0'ı dışlar, R1 kalkar, yalnızca `tetik_ucuz`; A3 seçimin yeniden hesabı (E3 üst sınırı, yaşanabilirlik, R16-1/2, KAR-05, ortak yerine koyma; seçim kuralı sürüm 7'de işlev; "yürürlükteki"); A4 P2′ λ'ya göre (1/256'da gürültüye bağlı sık uyku). Kilit ölçüt tartışmasından sonra; T-ön önce. B gündem: istila ve "seçim değişirse". D KOD_LISTESI | CAN-08, CAN-11, OLC-12, OLC-13, KAR-01, KAR-02, KAR-03, KAR-05; R17-6, R17-21; AS-18, AS-42, AS-44; N-032; D-011, D-012 |
| belgeler/gunluk/24_60.md (§24.60) | D-010'un bıraktıkları (kullanıcı onayı 09:18): A iş sırası §24.47 m. 1'e döndü (§24.59 E'deki hata; sürüm 7 kodu tanı koşuları sürerken, kilitlenmez; red team ve Gemini ölçüt tartışmasından sonra); B §24.59 C düzeltmeleri (B1 damga: ε gerekçesi A0B0 ΔF'sinden; B3 alan içi pozitif denetimler P1′, P2′ 0,95c; T-ön aygıt türü; B4 red team sorusu); C B2 önerisi (ucuz basamak ΔF düzeyinde: GA90 örtüşmesi, varsa T, seçim değişmemesi; ε ve R1 kalkar; karar bekliyor, T-ön'den önce); D AS-22 kapanış planı (etkin sınır tablosu); E talimat sürümü 3 | KAR-01, KAR-02, KAR-03, KAR-05, OLC-10, OLC-12, CAN-08, CAN-11; R17-6, R17-21; AS-18, AS-22, AS-42, AS-44; N-030; D-010, AS-43, D-011 |
| belgeler/gunluk/24_59.md (§24.59) | §24.58 E1 kararları (kullanıcı, 10 Aralık 07:45–07:57; sınırlı ES verisinden önce): A damga (kırpma §24.38 B'de veriden önce kayıtlı; yeni olan 2c tetiği etkileşimi, planlama boşluğu); `baslangiclar` belge–kod uyuşmazlığı; yeni bağlar: sabit girdi sütunu W_out[:, 8] → eğilimlerin etkin sınırı 2c, el adaylarının b_out[1] = −c ↔ tetik. B sürüklenme sınaması planı ve ölçütü (A0B0 es dosyalarından yalnızca theta; sıfır dağılımı). C iki basamaklı 2c tetiği (§24.40 F2 değişikliği; ucuz denetim b_out[1] := −2c, ε = 0,01; T-ön ön sınaması, R1/R2 karar kuralı; anahtarlı kod). D 'kopya' tek işlev, o6_istila.py sürüm 3 çağırır. E iş sırası (sürüm 11 → tanılar → sürüm 7 bölüm 1 → B ve T-ön → bölüm 2 → red team/Gemini → ölçüt tartışması → zincir) | CAN-11, CAN-18, OLC-10, OLC-11, OLC-12, KAR-12; R17-6, R17-11, R17-21; AS-18, AS-20, AS-22, AS-42; N-028, CAN-08, OLC-09, AS-44, D-010, D-011 |
| belgeler/gunluk/24_58.md (§24.58) | VERİ SONRASI, BETİMSEL: A0B0 genom incelemesi (§24.57 planıyla; beş gerekçeli sapma). Bellekli genomlar 7/7 λ'da kanal 1 el başlangıcından (§24.45 B düzeltmesi); karar iki birimli doyan "kal/yürü" mandalı, en çok kendi enerji değişiminin düzeyiyle; 1/16 ve üstünde ikinci, uyumlu kimyasal yolu; λ₁ bellekli hiç yürümüyor; belleksiz anlık kimyasal kinezis. Kalabalıkta kaynakta dEin ≈ 0, bellekli mandal "yürü"ye dönüyor (λ = 4'te P(kal) 0,98 → 0,12), belleksiz kalıyor: r–K'nin mekanizma adayı, A1'in betimsel karşılığı (öngörü değil). Yeni bağ E1: taban uyku sapması (−10) ↔ c ↔ 2c tetiği (düzeltme ve damga §24.59 A). Disk: özet\\inceleme_A0B0 | KAR-01, KAR-07, KAR-12, OLC-12, OLC-15, CAN-06, CAN-18; R17-6; AS-17, AS-18, AS-20, AS-25, AS-32, AS-44; N-026, N-028, D-010, D-011, D-012 |
| belgeler/gunluk/24_57.md (§24.57) | A0B0 genom inceleme planı, genomlar açılmadan: genomlar (7 λ, özgün bellekli ve belleksiz, el başlangıçları), ölçüler B1 yapı, B2 dürtü yanıtı ve uyum indeksi, B3 karar öncülü sınıfları ve bellek payı, B4 seyrek / kalabalık / istilacı motor koşuları; süre önceliği; çıktı; yapılmayacaklar | KAR-01, KAR-12, CAN-06; AS-17, AS-18; N-026, D-010, D-011 |
| belgeler/gunluk/24_56.md (§24.56) | Genom incelemesinden önce kilitler: T2 × 'kopya'da istilacı yerine geçtiği yerleşiğin durumunun kopyasıyla (Wl 'kopya' formülü; uyanık, yaş 0); sürüm 11 'kopya', `say_duzelt` kapalı, T2 sürüm 2 `AYAR`'ı; üç satırlı okuma tablosu ("A2 yeterli mi"; R19-1'in okuma cümlesinin yerine); klasör yolu; el ızgarası, sürüm 11 bayrak tablosu, T1, T3 değişmez; etkilenebilecek kararlar (AS-32 (c), ölçüt tartışması, AS-44, KAR-09, AS-20 metni) | KAR-07, KAR-09, KAR-12, CAN-18; R19-1, R19-15; AS-20, AS-25, AS-32, AS-44; N-026, D-010, D-011 |
| belgeler/gunluk/24_55.md (§24.55) | §24.54'e düzeltmeler (D-009'dan): R19-15 cümlesi ters; e^Δ geometrik ortalama oran; 0,5 tabanı KAR-12'ye, tükenme tablosu, C5c kapsamı dar, kilitli hücrelerde W = 1000'de taban yok; OLC-16 bağı; C0'ın ilk denemesi | KAR-12, OLC-16, OLC-21; R19-3, R19-10, R19-15; AS-25; N-026 |
| kod/ortam_E/inceleme_A0B0.py | A0B0 genom incelemesi (yardımcı; birincil veri üretmez; `d1d503ceb8bf9f24`; §24.57, §24.58): `--adim` yapi, ekoloji, durtu, birebir, ozet. Motoru değiştirmez. Diskte özet\\inceleme_A0B0 (yapi.json, durtu.json, ozet.json, 14 npz) | KAR-01, KAR-12, CAN-06; N-026, D-010, D-011 |
| belgeler/gunluk/24_54.md (§24.54) | T2 açma (§24.53 usulüyle; bitti): A0 Hücre 3 metni; D acma_T2.py ve denetimi; C0 17/17 dosya (düzen `T2_A0B0\T2\`); C1 günlükler ayrıldı, sonuç satırı yok; C2 14/14 geçerli, tek başlatma; C3 λ₁ = 0.000976562 dosyadan doğrulandı; **C4 kilitli öngörü 1/256 ve 4'te öngörüyle uyumlu** (Δ < 0, GA90 üst uç < 0; R19-1, R19-4, R19-15 sınırları); C5 VERİ SONRASI: belleksiz iki yönde üstün, 0,5 tabanı sınırlılığı, bellekli yerleşikte yenidoğan bedeli, AS-41 ölçüleri | KAR-01, KAR-12, KAR-13, OLC-16, OLC-21, CAN-18; R19-1, R19-3, R19-4, R19-15; AS-03, AS-25, AS-41, AS-42, AS-43, AS-44; N-024, N-025; D-009 |
| belgeler/gunluk/24_53.md (§24.53) | T2 açma usulü, sonuç dosyaları açılmadan: Hücre 3 kaydı (A0); taşıma ve dosya listesi; günlüklerin sonuçlardan ayrılması; künye denetimi (kod, girdi, aygit, jax_surumu, surdurme, baslama_utc); λ eşlemesi göreli toleransla ve adla (λ₁ dalları); kilitli öngörü yalnızca 1/256 ve 4'te, belleksiz yerleşikte, W = 1000'de (karar tablosu, bağımsız yeniden hesap); betimsel açma; açma betiği önerisi; o6_istila.py sonraki sürümüne beş öneri | KAR-12, OLC-21; AS-25, AS-42, AS-43; N-023; D-009 |
| belgeler/gunluk/24_52.md (§24.52) | T2 ana koşusu başladı (~05:28, Colab T4, yedi λ; T4 sınamaları 50/50); talimat düzeltmesi: yeniden başlatmada önce Hücre 1; sonuç açılmadı | KAR-12, OLC-21; AS-25; D-008 |
| belgeler/gunluk/24_51.md (§24.51) | T2 koşudan önce: GTX 1650 sınamaları 50/50 (1a, 6b birebir); Colab girdisi `sonuclar/es_v3` = diskteki es_v3_A0B0 (özetler); `--hiz` Tesla T4'te: E = 48'de 7 λ 8,01 saat → yedi λ (usul notu: L4 yerine T4, L4 ≥ T4); koşu talimatı; sürdürmede aygıt denetimi yok (sınırlılık) | OLC-21, KAR-12; AS-25, AS-42; N-022; D-008 |
| belgeler/gunluk/24_50.md (§24.50) | o6_istila.py sürüm 2 ve sınamalar (50/50, CPU): E = 48 ve R = 8 kilidi, pilot yok, `--hiz` E = 48 ve D1–D2 önerisi (`lambda_kumesi`), denge düzeyinde kayıt noktası ve `--en_cok_denge` (D2 ↔ kayıt noktası bağı kapandı), `GA90_genislik`; disk özetleri doğrulandı (özet\T2_istila_v2); koşu yok; L4 ve GTX 1650 sınamaları bekliyor | OLC-21, KAR-12, KAR-13; AS-25, AS-36, AS-42, AS-43; N-021; D-008 |
| belgeler/gunluk/24_49.md (§24.49) | T2 D1–D5 kararları (kullanıcı, 08:20–08:25, veriden önce): D1 (a) kestirim E = 48 ile; D2 {1/256, 4}'e in, sonra parça parça; D3 eşit varyans dayanağı yok (varyans devir hızına bağlı) → E = 48 sabit, güç pilotu kalktı (§24.46 C6, §24.47 m. 4, R19-3 değişti; eski metin korunuyor); D4 konusuz; D5 R = 8 kilitli; o6_istila.py sürüm 2 kapsamı (E ve R kilidi, pilot yok, `--hiz` E = 48, denge düzeyinde kayıt noktası, sınama 6–7; yazılmadı); (ii) ΔF_K gündemden çıktı (sürüm 11'e üreme maskesi yok); katalogda olmayan bağ D2 ↔ kayıt noktası | OLC-21, KAR-12, KAR-13, CAN-18; R19-3; AS-25, AS-36, AS-44; N-020; D-008 |
| belgeler/gunluk/24_48.md (§24.48) | o6_istila.py sürüm 1 ve sınamalar (45/45, CPU); bir paragraflık denetim: D1 12 saat kuralının E'si, D2 dört λ da aşarsa, D3 pilotta birleştirilmiş s, D4 pilot dengeleri 801–804, D5 ana koşuda R; koşu yok. Kararlar §24.49'da | CAN-18, KAR-12, KAR-13, OLC-21; AS-25, AS-36, AS-41, AS-42, AS-43; N-016; D-006 |
| kod/ortam_E/o6_istila.py | T2 istila uygunluğu, sürüm 2 (§24.49 B; §24.50; `863504fb7d8eb381`): E = 48 ve R = 8 kilitli, güç pilotu yok, `--hiz` E = 48'de λ önerisi, denge düzeyinde kayıt noktası (`--en_cok_denge`), `kosul` (E, surdurme). Sürüm 1 (§24.46 C; §24.48): denge, yer değiştirmeli çatal, iki kol, havuzlanmış r̂, C5. Motoru değiştirmez. Diskte özet\T2_istila_v2. Ana koşu açıldı (§24.54); 0,5 tabanı sınırlılığı C5c. Sürüm 3 (yazılmadı): nakil kipi sürüm 11'in 'kopya' işlevini çağırır (§24.56 A, §24.59 D) | KAR-12, KAR-13, OLC-21; AS-25, AS-36, AS-41, AS-42, AS-43; R19-1…R19-15; N-016, N-020, N-021, N-022, N-025, N-028; D-006, D-008, D-009 |
| kod/ortam_E/test_o6_istila.py | o6_istila.py sürüm 2 sınamaları 1–7 (50/50, CPU; 6 kayıt noktası birebirliği, 7 E/R kilidi); GTX 1650'de 50/50 (§24.51), Colab T4'te 50/50 (§24.52) | KAR-12, OLC-21; AS-42, AS-43; N-016, N-021, N-022; D-008 |
| kod/ortam_E/colab_T2.py | T2 Colab hücreleri (yardımcı; veri üretmez; `809ba510934971b8`); bu kopyada LAMBDALAR boş, ana koşunun Hücre 3'ü §24.53 A'da; günlükleri sonuç klasörüne yazar | KAR-12, OLC-21; AS-42, AS-43; N-023, N-024; D-008, D-009 |
| kod/ortam_E/wsl_sinama.sh | T2 GTX 1650 sınama betiği (yardımcı; `a541fd80f402a8f0`; §24.51 A) | KAR-12; N-023; D-008, D-009 |
| kod/ortam_E/acma_T2.py | T2 basamaklı açma betiği, sürüm 1 (yardımcı; veri üretmez; `f39f876804a31c19`; §24.53 D, §24.54 D): C0–C5, her basamak kendi alanları; C4 bağımsız yeniden hesap. Beklenen değerler o6_istila.py sürüm 2'ye bağlı. Diskte özet\acilis_T2 (çıktı acma_cikti.txt) | KAR-12, OLC-21; AS-42, AS-43; N-025; D-009 |
| kod/ortam_E/test_acma_T2.py | acma_T2.py sınamaları (31/31, sahte dosyalar; `f4730526c4053fc6`) | KAR-12, OLC-21; AS-43; N-025; D-009 |
| belgeler/gunluk/24_47.md (§24.47) | §24.46 I kararları (kullanıcı, 06:15): sıra (T2 şimdi sürüm 10'da; T1, T3, T2 × 'kopya' sürüm 11'den sonra; ölçüt tartışması tanılardan sonra); 'yari' kipi ve iki yerleşik damgalı ekler; yedi λ, kilitli öngörü 1/256 ve 4'te; T2 için 12 saat geri çekilme kuralı; o6_istila.py yeni oturumda | KAR-01, KAR-11, KAR-12, KAR-13, OLC-21; AS-35, AS-36, AS-41, AS-44; N-015; D-006 |
| belgeler/gunluk/24_46.md (§24.46) | VERİ SONRASI: T1–T3 tasarımı. T1 ve T3 sürüm 11 ister, T2 sürüm 10'da analiz katmanında (sıra önerisi, kullanıcı kararı bekliyor). T2: yerleşik dengede yer değiştirmeli istila, ortak rastgele sayılı kontrol kolu, havuzlanmış soy büyümesi, iki yerleşik, kontrol kollarıyla güç pilotu, AS-41 ölçümü, o6_istila.py planı (yazılmadı). T1 bayrağı `benzetim_sifirla` ('hep', 'yari'), sınama (13), AS-35 yorum sınırı. T3: 'kopya', `say_duzelt` kapalı, A0B0 genomları. Red team 19 (R19-1…R19-15). Ölçüt tartışması gündemi (AS-44 G3). §24.45 düzeltmeleri; Berg ve Purcell atfı geçersiz (doğrulanacak) | KAR-01, KAR-04, KAR-06, KAR-07, KAR-11, KAR-12, KAR-13, OLC-15, OLC-17, OLC-20, OLC-21, CAN-18, CAN-19; R19-1…R19-15; AS-02, AS-04, AS-11, AS-25, AS-31, AS-32, AS-35, AS-36, AS-41, AS-42, AS-43, AS-44; N-014; D-006 |
| belgeler/gunluk/24_45.md (§24.45) | VERİ SONRASI: A0B0'ın veriden önceki beklentilerle karşılaştırması; el başlangıç kanalları; rekabet serileri: bellekli düşük yoğunlukta öne geçiyor, doyuma yaklaşınca geriliyor, kendi denge N'si ~200 (belleksiz ~500) → r–K ödünleşimi; ΔF r'yi ölçüyor. T2 en bilgilendirici tanı. Disk: özet\acilis_A0B0\seri_A0B0.py, seri_A0B0.txt | ORT-03, KAR-01, KAR-04, KAR-12, OLC-03, OLC-12, OLC-15, OLC-17, CAN-06, CAN-18; AS-03, AS-20, AS-25, AS-32, AS-33, AS-36, AS-41, AS-44; N-013; D-005 |
| belgeler/gunluk/24_44.md (§24.44) | 03 Adım 7A: A0B0 (uzun koşu) ve L3 açıldı. Künye tamam (kosu.log tek başlatma, `gpu`). L3 ön koşulu GEÇMEDİ (sağlamlık; KAR-06'yı vermez). ΔF 0,105–0,423, bütün λ yaşanabilir; rekabet 6/7 λ'da bellekli tükeniyor. §24.26 ön bilgi: E3 kurulamıyor (R16-2 koşulu), L1 = 1/1024, L2 = 1. 24_42.md sayı ve saat düzeltmeleri (F). Disk: sonuclar_C\es_v3_A0B0, özet\acilis_A0B0 | KAR-01, KAR-02, KAR-03, KAR-04, KAR-05, KAR-06, KAR-07, OLC-12, OLC-15…OLC-17; R16-1, R16-2; AS-20, AS-25, AS-27, AS-32, AS-42, AS-43, AS-44; N-012; D-005 |
| belgeler/gunluk/24_43.md (§24.43) | AS-32 kararı (b), açılıştan önce, değiştirilmez: (c) ölçütü sonra "veri sonrası" damgasıyla; incelemeye A0B0 sonuçları konmaz; A1B1'e uygulanır. İlk yazım 18:01:57 UTC | KAR-07; AS-32, AS-43; N-012; D-005 |
| belgeler/gunluk/24_42.md (§24.42) | Çıktılar açılmadan önceki işler: R17-10 (belirtim veriden önce; m = 1,497, geçti, c = 8,59 kilitli); R42-1 Kademe 1 `gen` int32 taşması; AS-15 kararı: A0B0' halkası ve sınama (12); sürüm 11 bayrak tablosu (A1B1'de yavru_durum 'paylas'); R18-4 açma adımı (03 Adım 7A) | R17-10, R42-1, R18-4; AS-15, AS-20, AS-24, AS-37, AS-39, AS-41, AS-42, AS-43; CAN-02, CAN-11, CAN-18, CAN-19, OLC-10, OLC-12, OLC-20, KAR-06, KAR-13, KAR-14; N-011; D-004 |
| kod/ortam_E/r17_10_notr.py | R17-10 denetimi: Kademe 1 sonuclar3b/0_<s>.json'dan 1 M adımda ortalama |nötr|; kod özeti ön denetimi, npz birebirlik, İ/S betimsel. Çıktı özet\3aralik\r17_10_sonuc.json `ddb3ada0464cba5b` | R17-10, R42-1; CAN-11, OLC-20, KAR-14; AS-20, AS-37, AS-41; N-011; D-004 |
| §24.39 (cilt 2) | Red team 17: A c kuralı; B A1/κ_h (a)/(b) belirsizliği; C AS-39 zinciri; D üreme bölümünün D denetimi; E sürüm 11 tasarımı; F bekleyen kararlar | R17-1…R17-25, R42-1; AS-13, AS-15, AS-20, AS-22, AS-24, AS-27, AS-37, AS-39, AS-40, AS-41; CAN-01, CAN-02, CAN-10, CAN-11, CAN-18, CAN-19, OLC-09, OLC-10, OLC-12, OLC-20, KAR-01, KAR-02, KAR-05, KAR-06, KAR-07, KAR-13, KAR-14; N-006 |
| §24.38 | Uzun koşu çıktıları açılmadan: AS-28 kodu (kilitli); c, A1/κ_h ve AS-39 taslakları; B: taban b_out[1] = −10 sınır dışında, −c'ye kırpılır (§24.59 A1) | AS-13, AS-20, AS-24, AS-28, AS-32, AS-37, AS-39, AS-40; CAN-01, CAN-10, CAN-11, CAN-18, CAN-19, OLC-09, OLC-10, OLC-12, OLC-16, OLC-17, KAR-01…KAR-03, KAR-05, KAR-06, KAR-13, KAR-14; N-005, N-028 |
| belgeler/gunluk/24_40.md (§24.40) | Gemini 7 değerlendirmesi ve kilitler: A1 (b) birincil, (a) sağlamlık; c = 8,59 (R17-10'a bağlı); tek adımlık geçmiş kopya; AS-39 ön kapı, taban, ayırt edilme kuralı; o6_onkosul.py sürüm 2. F2'nin 2c tetiği §24.59 C ile iki basamaklı oldu (eski metin burada) | AS-13, AS-15, AS-20, AS-22, AS-24, AS-27, AS-28, AS-37, AS-39, AS-40; CAN-01, CAN-02, CAN-10, CAN-11, CAN-18, CAN-19, OLC-09, OLC-10, OLC-12, OLC-16, OLC-17, KAR-01, KAR-02, KAR-05, KAR-06, KAR-07, KAR-13, KAR-14; N-010, N-028; D-003 |
| belgeler/gunluk/24_41.md (§24.41) | Red team 18: o6_onkosul.py sürüm 2 kabul ve kilit; R18-1 rekabet JSON'unda koşul künyesi yok (sürüm 3 ve aşama C sürüm 7'ye) | R18-1…R18-4; KAR-06, OLC-15, OLC-16, OLC-17; AS-28, AS-39, AS-42; N-010; D-003 |
| gemini/GEMINI_INCELEME_7_yanit.md | Gemini 7'nin üç yanıtı (değiştirilmeden) | AS-13, AS-15, AS-20, AS-24, AS-27, AS-28, AS-37, AS-39, AS-40; CAN-01, CAN-10, CAN-11, CAN-18, CAN-19, OLC-09, OLC-10, OLC-12, OLC-16, OLC-17, KAR-06, KAR-07, KAR-13; N-010 |
| gemini/GEMINI_INCELEME_7.md | Veriye kör Gemini 7: A1 (a)/(b), c kuralı, AS-39, yavru durumu tablosu; Mesaj 3 (3 Aralık): o6_onkosul.py incelemesi; yanıtlandı (§24.40) | AS-13, AS-20, AS-24, AS-27, AS-28, AS-37, AS-39, AS-40; CAN-10, CAN-11, CAN-18, OLC-10, OLC-12, OLC-16, OLC-17, OLC-20, KAR-06, KAR-07, KAR-13; R17-13, R42-1; N-009 |
| kod/ortam_E/rt17_kontrol.py | Red team 17 sayısal denetimi (formül, canlısız iki havuz; veri okumaz); KOD_LISTESI.md'de (3 Aralık) | R17-1, R17-8, R17-14; AS-13, AS-20, AS-40; CAN-10, CAN-11; N-008 |

**λ**
| Yol ya da § | Konu | İlgili kimlikler |
|---|---|---|
| §24.21 | Aday eksen: duyu gürültüsü | OLC-18 |
| §24.22 | Temellere dönüş: belleğin değeri, enerji kanalının gerçekçiliği, düzeltme | CAN-01, CAN-05, CAN-15 |
| §24.23 | Red team 7 (Gemini 1): G-1…G-12 (G-4: eksen alıma dokunmaz) | CAN-01, CAN-15, KAR-07; AS-40 |
| §24.24 | λ ekseninin tanımı ve kalibrasyon kuralları | CAN-01…CAN-07, OLC-07; AS-13, AS-40 |
| §24.25 | Sürüm 6 kodu; λ ekseninde ΔI | OLC-18; AS-29 |
| kod/ortam_E/o6_bilgi_lambda.py | λ ekseninde ΔI | OLC-18; AS-29 |
| kod/ortam_E/tani_alim.py | Poisson alım ve sıcaklık sızıntısı tanısı (§24.22) | CAN-04, CAN-15 |

**Yavru durumu**
| Yol ya da § | Konu | İlgili kimlikler |
|---|---|---|
| §24.36 | Yavrunun iç durumu: model–motor–ölçü uyumsuzluğu, literatür, kararlar, sürüm 11 taslağı | AS-13, AS-24, AS-35, AS-38; CAN-10, CAN-12, CAN-18, CAN-19, KAR-11, KAR-13; N-001, N-002 |

**ΔF**
| Yol ya da § | Konu | İlgili kimlikler |
|---|---|---|
| §24.37 | Sınıflama ölçütü (kilitli); AS-28, A1, B, D sınıfları; G onayı (ΔF tanımı (ii), sürüm 11 birincil) | AS-34, AS-13, AS-20, AS-24, AS-28, AS-32, AS-37, AS-39; CAN-10, CAN-11, CAN-18, CAN-19, KAR-06, KAR-10, OLC-12, OLC-16, OLC-17; N-003, N-004 |
| §24.35 | Aşama C ara gözlemi: ΔF ile rekabet ters; A1/A2; T1–T4; Ek 1 zaman ölçekleri, Ek 2 iki açık | AS-13, AS-20, AS-23, AS-24, AS-25, AS-30, AS-35, AS-36, AS-41; OLC-19, OLC-20, KAR-11…KAR-14; N-013; D-005 |
| §24.27 | Aşama C tasarımı ΔF(λ); red team 8 | OLC-01, OLC-08, OLC-12 |
| §24.28 | o6_degerC.py sürüm 1; red team 9 | OLC-10, OLC-11; R9-1…R9-8 |
| §24.29 | Red team 10 (Gemini 2): λ atık gürültüsü, ES Adam, 12 tohum, hız | CAN-07, OLC-10, OLC-21, KAR-02, KAR-06 |
| §24.30 | Red team 11: bölünme benzetimi; ilk koşu durduruldu | CAN-19, OLC-01 |
| §24.31 | Red team 12–13 (Gemini 3): net üretim, Poisson algı, karışık başlangıç | CAN-02, CAN-06, OLC-02, OLC-03 |
| §24.32 | Red team 14 (Gemini 4): dE algısında bedel sızıntısı; sürüm 10 | CAN-05, OLC-05, OLC-14 |
| §24.33 | Red team 15: kanal denetimi; ΔF'nin tanımsız durumları | CAN-03…CAN-07, OLC-12, KAR-08 |
| kod/ortam_E/o6_degerC.py | Aşama C sürüm 6: ΔF, ES, el yazımı, rekabet. `baslangiclar` belgesi ile kod uyuşmuyor (rastgele başlangıçta b_out[1] = −10 + N(0, 1); §24.59 A4; sürüm 6 değişmez) | OLC-01…OLC-17, OLC-21; AS-20, AS-27, AS-28, AS-31, AS-41, AS-42; R18-1, R19-9; D-004, D-006; N-028, D-011 |
| kod/ortam_E/test_o6_degerC.py | Aşama C sınamaları (41/41) | OLC-12 |
| kod/defterler/o6_colab_C.ipynb | Aşama C Colab defteri; KOD_LISTESI'nde iki özet (disk `6f9745cc4242e29d`, proje ve depo `b8b235345837dfd0`; satır sonu farkı) | OLC-10, OLC-15, D-011, N-032 |

**Koşul seçimi**
| Yol ya da § | Konu | İlgili kimlikler |
|---|---|---|
| §24.26 | Ö17 üçüncü yazım, koşul seçim kuralı, yorum ağacı | KAR-01…KAR-05, KAR-07, ORT-08; AS-12, AS-32, AS-44; N-012; D-005 |
| §24.34 | Red team 16 (Gemini 5): seçim kuralı uç durumları | R16-1…R16-3; KAR-02, KAR-03, KAR-05, KAR-06, OLC-13, OLC-16, OLC-17; AS-28; N-012; D-005 |

**Rekabet ön koşulu**
| Yol ya da § | Konu | İlgili kimlikler |
|---|---|---|
| kod/ortam_E/o6_onkosul.py | Rekabet ön koşulu, sürüm 2 (kilitli; §24.41). Okuduğu JSON'u yazan: o6_degerC.py asama_rekabet. Bağımsız inceleme tamam (Gemini 7 Mesaj 3, red team 18). Açma adımı: 03 Adım 7A | KAR-06, OLC-15, OLC-16, OLC-17; AS-28, AS-42; R18-1…R18-4; N-008…N-012; D-004, D-005 |
| kod/ortam_E/test_o6_onkosul.py | Ön koşul sınamaları (18/18, sentetik; kilitli) | KAR-06, OLC-16, OLC-17; AS-28; R18-3; N-010 |
| kod/ortam_E/o6_onkosul_v1.py | Ön koşul sürüm 1 (arşiv; birebirlik sınaması) | KAR-06, OLC-16, OLC-17; AS-28; N-010 |

### Geri kalanlar
| Yol ya da § | Konu | İlgili kimlikler |
|---|---|---|
| belgeler/o6_deney_tasarimi_2.md | Günlük cilt 2 (§24.39); eklenmez | — |
| o6_deney_tasarimi.md | Günlük cilt 1 (§1–§24.38; Kademe 1 dahil); değiştirilmez | OLC-20, AS-41; R42-1; D-004 |
| §24.20 | Aşama A ve B sonuçları; RT-8 | ORT-02, ORT-03, OLC-18 |
| gemini/GEMINI_INCELEME_6.md | Gemini 6: sınıflama ölçütü | AS-34; KAR-10 |
| gemini/GEMINI_INCELEME_6_yanit.md | Gemini 6 yanıtları | AS-34; KAR-10 |
| gemini/GEMINI_INCELEME_5.md | Gemini 5: ana koşu öncesi | R16 |
| gemini/GEMINI_INCELEME_4.md | Gemini 4: sürüm 9 | R14 |
| gemini/GEMINI_INCELEME_3.md | Gemini 3: standart sınamanın geçerliliği | R12 |
| gemini/GEMINI_INCELEME_2.md | Gemini 2: kod | R10 |
| gemini/GEMINI_INCELEME.md | Gemini 1: belgeler | G-1…G-12 |
| gemini/zeka_modeli_deney_ozeti.md | Gemini paketleri için model özeti | Ö17 |
| kod/ortam_E/o6_bilgi.py | ΔI ölçümü, sürüm 2 | OLC-18; AS-29 |
| kod/ortam_E/o6_bilgi_v1.py | ΔI sürüm 1 (arşiv; §24.20) | OLC-18 |
| kod/ortam_E/test_o6_bilgi.py | ΔI sınamaları (16/16) | OLC-18 |
| kod/ortam_E/o6_bilgi_eksen.py | Duyu gürültüsü ekseninde ΔI (§24.21); `00875fef842fe090`, yalnızca proje ve depo kopyası | OLC-18, D-011, N-032 |
| kod/ortam_E/o6_k1_guc.py | Kademe 1 bellek verisi ve güç hesabı (1b hazırlığı) | KAR-09; AS-33 |
