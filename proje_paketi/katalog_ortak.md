# Katalog: ortak (motor, model, ortak araçlar)

10 Aralık 2026 (11:42: N-031 (talimat sürümü 4), N-032, 01 sürüm 4 ve sürüm 3 arşivi, KOD_LISTESI, 02; 09:45: N-030, 01 sürüm 3 ve arşivi, 02; 09:25: N-029 (kod deposu), 02; 08:10: N-028, 02; önceki: 9 Aralık 13:15: N-027 (tartışma); 07:10–08:00: N-026, KOD_LISTESI inceleme_A0B0.py, 02, N-023 ve N-024 satırlarına dördüncü sütun; önceki: N-025, KOD_LISTESI acma_T2.py, 02; N-024, N-023, KOD_LISTESI, 02; 8 Aralık: N-022; 7 Aralık: N-021, KOD_LISTESI; 4 Aralık: N-020, 01 Durum satırı; N-019, N-018, N-017; önceki: D-006, N-016, N-015, N-014, talimat eki yedeği, D-005, N-013, N-012, 03 Adım 7A yapıldı). Her belge tek satır. Yollar proje_paketi/'ne göredir; o6_deney_tasarimi.md proje kökündedir. Deneye özgü belgeler deney kataloğundadır (katalog_1b.md …).

## Kimlik kuralı
- Deneye özgü kimlikler deney ön eki alır: 1B:, 1C:, K1R:, O18: (ör. 1C:KAR-01).
- Ön eksiz KAR ve OLC 1b'dir (KAR-06 = 1B:KAR-06).
- Ortak motor ve model düğümleri (ORT, CAN) ön eksizdir.
- Hiçbir dosya yeniden adlandırılmaz; eski belgelerdeki kimlikler olduğu gibi okunur.
- AS-, N-, D-, R- ve § numaraları proje boyunca tek sıradır; ön ek almaz (kurulumda eklendi).
- RK- (risk notu) de proje boyunca tek sıradır; R- (red team) ile karıştırılmaz (N-019 ile eklendi).

## Dosya düzeni
- Yeni günlük bölümleri tek tek dosyaya: belgeler/gunluk/24_NN.md (§24.40 → 24_40.md).
- Yeni dayanak notları tek tek dosyaya: belgeler/notlar/N-NNN.md; denetmen kayıtları belgeler/notlar/D-NNN.md.
- Not biçimi: başlık `### N-NNN (tarih, oturum türü: konu)`, sonra maddeler: Ne oldu; Kayıt (§, dosya, kod sürümü ve özeti); Etkilenen düğümler; Etkilenen açık sorunlar; Denetmenden istenen; Durum (bekliyor / işlendi). Gerekirse ek madde (ör. Değişenler) Kayıt'tan sonra gelir. Numara vermeden önce notlar/ listelenir. (N-008 ile eklendi; kaynak: dayanak_agi_notlar.md'nin başı ve dayanak_agi.md'nin erişim kuralı.)
- Var olan o6_deney_tasarimi_2.md ve dayanak_agi_notlar.md olduğu gibi kalır ve eklenmez. o6_deney_tasarimi.md (cilt 1) değiştirilmez.
- Yeni ya da değişen her dosya için ilgili kataloğa bir satır eklenir ya da satırı güncellenir.

## Satırlar: yol | konu | ilgili kimlikler | kullanan deneyler

### Kritik yol (λ, κ_h, c, yavru durumu, ΔF, koşul seçimi, rekabet ön koşulu)
| Yol | Konu | İlgili kimlikler | Kullanan deneyler |
|---|---|---|---|
| kod/ortam_E/o6_jax_e.py | Motor, sürüm 10: λ ve sayım ölçekleri, Poisson algı ve alım, üreme, bölünme benzetimi, standart sınama; sürüm 11 tasarımı §24.39 E ('kopya' durum aktarımı tek işlev, §24.59 D). Sabit girdi (x[8] = 1) sütunu W_out[:, 8] eğilimlerin etkin sınırını 2c yapar (§24.59 A5) | ORT-01…ORT-08, CAN-01…CAN-21; AS-01, AS-02, AS-09, AS-13, AS-15, AS-18, AS-20, AS-21, AS-22, AS-24, AS-40, AS-41; N-028 | 1B |
| belgeler/zeka_modeli.md | Model: kurallar, aşamalar, öngörüler Ö1–Ö19; §5.2 hafıza katmanları ve D notu (yavru durumu); §11 risk notları donduruldu (N-019; yeni maddeler risk_notlari.md'de) | Ö17, Ö18, Ö19; CAN-12, CAN-18, KAR-01, KAR-10; AS-24, AS-38 | tümü |
| belgeler/dayanak_agi.md | Varsayım denetimi: düğüm dizini, açık sorunlar, kapanan sorunlar, özet | ORT, CAN, OLC, KAR; AS-01…AS-44; D-001…D-011 | 1B |
| belgeler/notlar/ | Dayanak notları, tek dosya; N-007'den başlar | N-007…; D-002… | tümü |
| belgeler/dayanak_agi_notlar.md | Eski not dosyası; eklenmez. N-001…N-006 ve D-001; hepsi işlendi (N-005, N-006: D-002). Sonraki notlar ve kayıtlar notlar/'da | N-001…N-006, D-001, D-002; AS-13, AS-15, AS-20, AS-22, AS-24, AS-27, AS-28, AS-37, AS-39, AS-40, AS-41 | 1B |
| kod/ortam_E/test_o6_e9.py | Sürüm 9–10 sınamaları (26/26; R14-1 sızıntı) | CAN-05; R14-1 | 1B |
| kod/ortam_E/test_o6_e.py | Motor modül sınamaları (62/62) | ORT, CAN | 1B |
| kod/ortam_E/test_o6_e6.py | Sürüm 6 sınamaları (22/22) | CAN-01…CAN-06 | 1B |
| kod/ortam_E/o6_jax_e_v9.py | Motor sürüm 9 (arşiv) | CAN-05 | 1B |

### Geri kalanlar
| Yol | Konu | İlgili kimlikler | Kullanan deneyler |
|---|---|---|---|
| 02_GUNCEL_DURUM.md | Güncel durum (≤ 3 KB) | — | tümü |
| arsiv/02_GUNCEL_DURUM_arsiv_2026-12-03.md | 02'nin 3 Aralık öncesi tam hâli | — | tümü |
| arsiv/01_PROJE_TALIMATLARI_arsiv_2026-12-01.md | Talimatların 1 Aralık sürümü (geri dönüş için) | — | tümü |
| arsiv/01_PROJE_TALIMATLARI_arsiv_2026-12-03.md | Talimatların 3 Aralık sürümü (ayarlara 16:40'ta yapıştırılan; geri dönüş için) | — | tümü |
| belgeler/notlar/N-007.md | Belge düzeni değişti; denetmenin yeni okuma kuralı | N-007; D-002 | tümü |
| belgeler/notlar/D-002.md | Denetmen kaydı: N-005, N-006, N-007 işlendi (3 Aralık 2026) | D-002; N-005, N-006, N-007; AS-13, AS-15, AS-17, AS-20, AS-22, AS-24, AS-27, AS-28, AS-32, AS-35, AS-37, AS-39, AS-40, AS-41 | 1B |
| belgeler/notlar/N-008.md | D-002'nin çalışma oturumuna bıraktıkları: 02, katalog konusu, not biçimi, rt17_kontrol.py künyesi, o6_onkosul.py incelemesinin sıraya alınması | N-008; KAR-06, OLC-16; D-002, D-003 | 1B |
| belgeler/notlar/N-009.md | o6_onkosul.py incelemesi Gemini 7'ye Mesaj 3 olarak eklendi; yansılar yenilendi | N-009; KAR-06, OLC-16, OLC-17; D-003 | 1B |
| belgeler/notlar/D-003.md | Denetmen kaydı: N-008, N-009, N-010 işlendi (3 Aralık 2026 akşamı) | D-003; N-008, N-009, N-010; AS-13, AS-15, AS-20, AS-24, AS-27, AS-28, AS-37, AS-39, AS-40, AS-42; KAR-06, OLC-15, OLC-16, OLC-17 | 1B |
| belgeler/notlar/N-010.md | Gemini 7 yanıtı, §24.40 kilitleri, o6_onkosul.py sürüm 2 ve red team 18 | N-010; AS-13, AS-15, AS-20, AS-24, AS-27, AS-37, AS-39, AS-40, AS-42; KAR-06, OLC-16, OLC-17; R18-1; D-003 | 1B |
| belgeler/notlar/N-011.md | R17-10 geçti (c kilitli), R42-1, AS-15 kararı (A0B0' halkası), sürüm 11 bayrak tablosu, 03 Adım 7A; bekliyor | N-011; R17-10, R42-1, R18-4; AS-15, AS-20, AS-24, AS-37, AS-39, AS-41, AS-42; CAN-02, CAN-11, CAN-18, CAN-19, OLC-10, OLC-12, OLC-20, KAR-06, KAR-13, KAR-14; D-004 | 1B |
| belgeler/notlar/D-004.md | Denetmen kaydı: N-011 işlendi (3 Aralık 2026 gece): R17-10 bağımsız doğrulandı (yeniden koşu bayt bayt aynı; c kilidi geçerli); "~535" devir süresi; AS-37 kapandı; AS-39 yeniden açılmadı; AS-43 açıldı; açılış (03 Adım 7A) için engel yok | D-004; N-011; R17-10, R42-1, R18-4; AS-15, AS-20, AS-24, AS-32, AS-37, AS-39, AS-41, AS-42, AS-43; CAN-02, CAN-11, CAN-18, CAN-19, OLC-10, OLC-12, OLC-20, KAR-06, KAR-07, KAR-13, KAR-14 | 1B |
| belgeler/notlar/N-012.md | AS-32 zamanlama kararı (b) (24_43.md) ve 03 Adım 7A açılışı (24_44.md): L3 (A0B0) geçmedi, sağlamlık; ΔF profili; E3 kurulamıyor (ön bilgi); bekliyor | N-012; KAR-01, KAR-02, KAR-03, KAR-05, KAR-06, KAR-07, OLC-12, OLC-15…OLC-17; R16-1, R16-2; AS-20, AS-25, AS-27, AS-32, AS-42, AS-43; D-005 | 1B |
| belgeler/notlar/N-013.md | VERİ SONRASI değerlendirme ve rekabet serileri (24_45.md): r–K ödünleşimi, ΔF r'yi ölçüyor; A2 tek başına yetmiyor; T2 öncelikli; bekliyor | N-013; ORT-03, KAR-01, KAR-04, KAR-12, OLC-12, OLC-15, OLC-17, CAN-06, CAN-18; AS-03, AS-20, AS-25, AS-32, AS-33, AS-36, AS-41, AS-44; D-005 | 1B |
| belgeler/notlar/D-005.md | Denetmen kaydı: N-012, N-013 işlendi (4 Aralık 2026 gece): A0B0 açılışının sırası sunucu ve disk zamanlarıyla doğrulandı; r–K okuması işlendi, sayısal düzeltmeler (denge N kapsamı, t = 300 bandı); kendisiyle yarışta büyük sürüklenme; AS-44 açıldı; T2 AS-25'in kapanış yolu adayı | D-005; N-012, N-013; ORT-03, CAN-06, CAN-18, OLC-12, OLC-15, OLC-17, KAR-01…KAR-07, KAR-12; R16-1, R16-2; AS-03, AS-20, AS-25, AS-27, AS-32, AS-33, AS-36, AS-39, AS-41, AS-42, AS-43, AS-44 | 1B |
| belgeler/notlar/N-014.md | 02 (D-005 m. 1), talimat eki yedeğe (m. 9), T1–T3 tasarımı ve red team 19 (24_46.md): T1/T3 sürüm 11 ister, sıra önerisi; T2 sürüm 10'da; rekabet JSON'unda doğum yok (AS-41); AS-44 ölçüt tartışmasına; bekliyor | N-014; KAR-01, KAR-04, KAR-06, KAR-07, KAR-11, KAR-12, KAR-13, OLC-15, OLC-17, OLC-20, OLC-21, CAN-18, CAN-19; R19-1…R19-15; AS-02, AS-04, AS-11, AS-25, AS-31, AS-32, AS-35, AS-36, AS-41, AS-42, AS-43, AS-44; D-006 | 1B |
| belgeler/notlar/N-015.md | §24.46 I kararları (24_47.md): sıra, damgalı ekler, yedi λ ve 12 saat kuralı, o6_istila.py yeni oturumda; bekliyor | N-015; KAR-01, KAR-11, KAR-12, KAR-13, OLC-21; AS-35, AS-36, AS-41, AS-44; D-006 | 1B |
| belgeler/notlar/N-016.md | o6_istila.py sürüm 1, sınamalar (45/45) ve bir paragraflık denetim (24_48.md); D1–D5 kararları; bekliyor | N-016; KAR-12, KAR-13, OLC-21; AS-25, AS-36, AS-41, AS-42, AS-43; D-006 | 1B |
| belgeler/notlar/D-006.md | Denetmen kaydı: N-014, N-015, N-016 işlendi (4 Aralık 2026 sabah): sıra §24.35 ile uyumlu; (ii) ΔF_K ↔ sürüm 11 bağı; D1 bağı AS-36'ya bağlandı (açık sorun açılmadı); D5 R bağı; AS-35 sınırlılık; R19-9, R19-10 kabul; disk doğrulanmadı | D-006; N-014, N-015, N-016; CAN-18, CAN-19, OLC-15, OLC-21, KAR-01, KAR-04, KAR-06, KAR-11, KAR-12, KAR-13; R19-9, R19-10; AS-25, AS-31, AS-32, AS-35, AS-36, AS-41, AS-42, AS-43, AS-44 | 1B |
| belgeler/notlar/N-017.md | Tartışma (kod, tasarım, veri yok): kendini değiştiren genomlu sandbox için risk notu (sömürü yüzeyi, içsel uygunluk, operatör kanalı); literatür; aday öngörüler A–C (modele eklenmedi); risk notlarının yeri sorusu; bekliyor | N-017; KAR-04; RK-19; D-007 | tümü |
| belgeler/notlar/N-018.md | N-017'nin zeka_modeli.md ile karşılaştırılması: A = T12/Ö11/Ö19, B büyük ölçüde T12/Ö4/Ö5 (yeni yalnızca şiddet ekseni), C §10'da; risk notlarının yeri §11; KAR-04 eksen çekincesi; bekliyor | N-018; N-017; T12, Ö4, Ö5, Ö11, Ö19; KAR-04; D-007 | tümü |
| belgeler/notlar/N-019.md | Risk notları ayrı belgeye (dondur ve dizinle; zeka_modeli.md değişmedi), talimat satırı, RK- kimliği; bekliyor | N-019; N-017; RK-01…RK-19; D-007 | tümü |
| belgeler/notlar/D-007.md | Denetmen kaydı: N-017, N-018, N-019 işlendi (4 Aralık 2026 sabah): N-018 doğrulandı (iki küçük düzeltme); KAR-04 için Kussell ve Leibler ile Stephens dayanak sayılmadı (eksen farkı); risk_notlari.md denetmen için salt okunur önerisi; DGM ayrıntısı doğrulandı (RK-19); dayanak_agi.md yazılmadı (düğüm değişmedi; KAR-04 satırı bekletiliyor) | D-007; N-017, N-018, N-019; KAR-04; RK-19; AS-18, AS-25; D-008 | tümü |
| belgeler/notlar/N-020.md | T2 D1–D5 kararları (24_49.md): D1 (a), D2 {1/256, 4} ve parça parça, E = 48 sabit ve güç pilotu kalktı (D3; eşit varyans dayanağı yok), D4 konusuz, D5 R = 8; o6_istila.py sürüm 2 kapsamı; (ii) ΔF_K gündemden çıktı; D-007'nin bıraktıkları (02, 01 Durum); bekliyor | N-020; OLC-21, KAR-12, KAR-13, CAN-18; R19-3; AS-25, AS-36, AS-44; D-008 | 1B |
| belgeler/notlar/N-021.md | o6_istila.py sürüm 2 ve sınamalar (24_50.md; 50/50, CPU); disk özetleri doğrulandı (özet\T2_istila_v2); bekliyor | N-021; OLC-21, KAR-12, KAR-13; AS-25, AS-36, AS-42, AS-43; D-008 | 1B |
| belgeler/notlar/N-022.md | T2 ekran kartı sınamaları ve λ kümesi kararı (24_51.md): yedi λ, T4 ölçümü (usul notu); bekliyor | N-022; OLC-21, KAR-12; AS-25, AS-42; D-008 | 1B |
| belgeler/notlar/D-008.md | Denetmen kaydı: N-020, N-021, N-022 işlendi (8 Aralık 2026 sabah): disk ve proje özetleri aynı (özet\T2_istila_v2; colab_T2.py ve wsl_sinama.sh listede yok); AS-36 kapandı; (ii) ΔF_K bağı kapandı; E = 48 C6 ve R19-3 ile tutarlı; Var Z_t = 2bt doğrulandı; T4 → L4 usul notu kabul (gerekçe düzeltildi); λ₁ dizgesi sınırlılığı (OLC-21); KAR-04'e D-007 satırı | D-008; N-020, N-021, N-022, D-007; OLC-21, KAR-04, KAR-12, KAR-13, CAN-18; R19-3; AS-25, AS-36, AS-42, AS-43, AS-44 | 1B |
| belgeler/notlar/N-023.md | T2 açma usulü (24_53.md; dosyalar açılmadan) ve D-008'in bıraktıkları (02, KOD_LISTESI yardımcıları, Hücre 3, o6_istila.py önerileri); bekliyor | N-023; OLC-21, KAR-12; AS-25, AS-42, AS-43; D-008, D-009 | 1B |
| belgeler/notlar/N-024.md | T2 açma A0 (24_54.md): Hücre 3 metni, λ₁ = 0.000976562 (D-008 sınırlılığı gerçekleşti); ekran çıktısında sonuç yok; bekliyor | N-024; OLC-21, KAR-12; AS-42, AS-43; D-008, D-009 | 1B |
| belgeler/notlar/N-025.md | T2 açıldı (24_54.md D, C0–C5): acma_T2.py (31/31); 14/14 geçerli, tek başlatma; kilitli öngörü 1/256 ve 4'te öngörüyle uyumlu (Δ < 0, ayırt edildi); VERİ SONRASI: belleksiz iki yönde üstün, 0,5 tabanı sınırlılığı, AS-41 ölçüleri; bekliyor | N-025; KAR-01, KAR-12, KAR-13, OLC-16, OLC-21, CAN-18; R19-1, R19-3, R19-4, R19-15; AS-03, AS-25, AS-41, AS-42, AS-43, AS-44; D-009 | 1B |
| belgeler/notlar/D-009.md | Denetmen kaydı: N-023, N-024, N-025 işlendi (9 Aralık 2026 gece): disk ve proje özetleri aynı; C4 bağımsız yeniden hesapla doğrulandı; kilitli hücrelerde W = 1000'de taban yok, W ≥ 2000'de beş λ'da var; R19-15 cümlesi düzeltildi; 0,5 tabanı KAR-12'ye; AS-41 kapandı; T2 × 'kopya' için başlangıç durumu bağı ve üç satırlı okuma önerisi | D-009; N-023, N-024, N-025; KAR-01, KAR-12, OLC-16, OLC-21, CAN-18; R19-1, R19-3, R19-15; AS-03, AS-25, AS-35, AS-41, AS-42, AS-43, AS-44 | 1B |
| belgeler/notlar/N-026.md | D-009'un bıraktıkları (24_55.md), T2 × 'kopya' kilitleri (24_56.md: kopya nakil kuralı, üç satırlı okuma), genom inceleme planı (24_57.md) ve VERİ SONRASI A0B0 genom incelemesi (24_58.md: enerji değişimine bağlı mandal, kalabalıkta dönmesi); yeni bağ taban uyku ↔ c ↔ 2c tetiği; inceleme_A0B0.py; bekliyor | N-026; KAR-01, KAR-07, KAR-09, KAR-12, OLC-12, OLC-15, OLC-16, CAN-06, CAN-18; R17-6, R19-1, R19-15; AS-17, AS-18, AS-20, AS-25, AS-32, AS-44, D-010, D-011 | 1B |
| belgeler/notlar/N-027.md | Tartışma (kod, tasarım, veri yok): yetişkin nörogenezi (Dumitru ve ark. 2025), bölünmeyen nöronlarda mutasyon birikimi, beden–beyin döngüsü (allostaz, interosepsiyon), genom = kural / sinaps = içerik (genomik darboğaz; Zador 2019, Shuvaev ve ark. 2024); 1b-öğrenme için Najarro ve Risi 2020, Palm ve ark. 2021 uyarısı; modele ekleme yok; bekliyor | N-027; §3, §20.1, §22.3; zeka_modeli.md §5.2, CAN-12, D-010, D-011 | tümü |
| belgeler/notlar/N-028.md | §24.58 E1 kararları (24_59.md): damga (kırpma §24.38 B'de kayıtlı; planlama boşluğu); yeni bağlar sabit girdi sütunu (eğilimlerin etkin sınırı 2c) ve el adayları ↔ tetik; sürüklenme sınaması planı; iki basamaklı 2c tetiği (§24.40 F2 değişikliği, T-ön ve karar kuralı, anahtarlı); 'kopya' tek işlev; iş sırası; bekliyor | N-028; CAN-11, CAN-18, OLC-10, OLC-11, KAR-12; R17-6, R17-11; AS-18, AS-20, AS-22, AS-42, CAN-08, CAN-12, D-010, D-011 | 1B |
| belgeler/notlar/N-029.md | Kod deposu kuruldu: GitHub ogumus16/zihni-sihir (gizli), ilk commit 9e80aac (124 dosya, proje bilgisinin yollarıyla; ham sonuçlar dışarıda); 43 kod özeti KOD_LISTESI ile aynı, iki dosyanın listede özeti yok; talimat önerisi (kodun kaynağı depo, belgelerin kaynağı proje bilgisi); bekliyor | N-029; AS-42, AS-43, D-011 | tümü |
| belgeler/notlar/N-030.md | D-010'un bıraktıkları (24_60.md): iş sırası §24.47 m. 1'e döndü (sürüm 7 red team ve Gemini ölçüt tartışmasından sonra); §24.59 C düzeltmeleri (B1 damga, B3 alan içi pozitif denetimler, aygıt); B2 önerisi (ΔF düzeyinde, R17-6 ölçeği; karar bekliyor); AS-22 kapanış planı; talimat sürümü 3; bekliyor | N-030; KAR-01, KAR-02, KAR-03, KAR-05, OLC-10, OLC-12, CAN-08, CAN-11; R17-6; AS-18, AS-22, AS-42, AS-44; D-010, AS-43, D-011 | 1B |
| belgeler/notlar/D-010.md | Denetmen kaydı: N-026, N-027, N-028 denetlendi (10 Aralık 2026 sabah): 2c tetiği usule uygun, B1–B4; A5 bağı AS-22'ye (Küçük → Önemli); B'nin es dosyalarını açması üç koşulla kabul; §24.59 E sırası §24.47 ile tutarsız; Palm ve ark. 2021, Madabhushi ve ark. 2015 doğrulandı; dayanak_agi.md yazılmadı (satırları D-011'de) | D-010; N-026, N-027, N-028; CAN-06, CAN-08, CAN-11, CAN-12, CAN-18, OLC-09, OLC-10, OLC-11, KAR-01, KAR-12; R17-6; AS-18, AS-20, AS-22, AS-42, AS-44; D-011 | 1B |
| belgeler/notlar/D-011.md | Denetmen kaydı (10 Aralık 2026 sabah, ikinci): D-010'un satırları yazıldı; N-026…N-030 işlendi; B2 (a) görüşü (R17-6'nın "değişti"si tanımsız, eşleşmiş bootstrap, seçimin yeniden hesabı, P2′ 1/256'da gürültüyle uyuyor); P1′, P2′ alan içinde; inceleme_A0B0 disk özetleri; o6_colab_C.ipynb satır sonu farkı, o6_bilgi_eksen.py diskte yok; depo yolları proje bilgisiyle aynı; talimat sürümü 3 ayarlarla aynı; AS-43 saat bulgusu | D-011; D-010; N-026…N-030; CAN-06, CAN-08, CAN-11, CAN-12, CAN-18, OLC-09…OLC-12, KAR-01, KAR-02, KAR-03, KAR-05, KAR-12; R17-6; AS-18, AS-20, AS-22, AS-42, AS-43, AS-44 | 1B |
| belgeler/notlar/N-031.md | Talimat sürümü 4 (ayarlarda; denetmen 11:34'te doğruladı): koşulan kodun kanıtı künyedeki özet; depoya ve proje bilgisine birlikte yazma, kodda depo esas; saat maddesi; depo adı Zihni-Sihir (yeniden adlandırıldı); yedek ayar metninden, diff aynı; sürüm 3 arşivde; bekliyor | N-031; AS-42, AS-43 | tümü |
| belgeler/notlar/N-032.md | B2 kararı (24_61.md): §24.60 C (a), D1–D4 ile (iki basamak için ayrı "değişti", eşleşmiş bootstrap, seçimin yeniden hesabı işlev olarak ve ortak yerine koyma, P2′ λ'ya göre); C'nin kilidi ölçüt tartışmasından sonra; gündem: istila ve "seçim değişirse"; KOD_LISTESI o6_colab_C.ipynb ve o6_bilgi_eksen.py; bekliyor | N-032; CAN-08, CAN-11, OLC-12, OLC-13, KAR-01, KAR-02, KAR-03, KAR-05; R17-6; AS-18, AS-42, AS-44 | 1B |
| arsiv/01_PROJE_TALIMATLARI_arsiv_2026-12-10_s3.md | Talimatların 10 Aralık sürümü 3 (depo kopyasından birebir); sürüm 4'ten önce arşivlendi | N-031 | tümü |
| arsiv/01_PROJE_TALIMATLARI_arsiv_2026-12-10.md | Talimatların 4 Aralık sürümü 2 (ayarlarda görüldü, D-007); sürüm 3'ten önce arşivlendi | N-030, D-011 | tümü |
| README.md, .gitignore (yalnızca depoda) | Depo açıklaması ve dışarıda tutulanlar (sonuclar*, uzun_koşu, npz, pkl, log) | N-029, D-011 | tümü |
| belgeler/risk_notlari.md | Risk notları: RK-01…RK-18 zeka_modeli.md §11'in dizini (tam metin orada, §11 donduruldu), RK-19 (N-017) | RK-01…RK-19; N-017, N-019; D-007 | tümü |
| 01_PROJE_TALIMATLARI.md | Proje talimatlarının yedeği; 10 Aralık sürümü 4 (11:39): koşulan kodun kanıtı künyedeki özet, depo satırı (kodda depo, belgelerde proje bilgisi esas), saat maddesi (D-011 m. 4, m. 6; ayarlarda, denetmen 11:34'te doğruladı; yedek ayar metninden, diff aynı; N-031). 10 Aralık sürümü 3: kod deposu, depoya yazma, bilgisayar erişimi (N-029, N-030; ayarlara yapıştırıldı, 09:29 oturumunda görüldü). 4 Aralık sürümü 2: "Gizlilik ve güvenlik"e risk notları satırı (N-019; ayarlara yapıştırıldı, D-007'de görüldü; Durum satırı N-020 oturumunda güncellendi). Sürüm 1: Çalışma kurallarına "Öncelik bulgudur…" (D-005 Ek) | D-005, D-006, D-007; N-014, N-019, N-020, N-029, N-030, D-011, N-031 | tümü |
| KOD_LISTESI.md | Kod sürümleri ve SHA-256 özetleri (10 Aralık: satır sonu notu, o6_colab_C.ipynb iki özet, o6_bilgi_eksen.py yalnızca proje ve depo; 9 Aralık: inceleme_A0B0.py; acma_T2.py ve test_acma_T2.py; colab_T2.py ve wsl_sinama.sh yardımcı olarak; 7 Aralık: o6_istila.py sürüm 2 ve sınamaları; motor ve o6_degerC.py disk özetleri) | AS-09; N-008, N-010, N-011, N-021, N-025, N-026, N-032; D-003, D-004, D-008, D-009, D-011 | tümü |
| katalog_1b.md | 1b kataloğu | 1B | 1B |
| 03_CALISTIRMA_PLANI.md | Çalıştırma planı (§24.19 adımları); Adım 7A (3 Aralık): uzun koşu ve L3 çıktılarının açılması, A0B0 = sağlamlık, KAR-06'yı vermez (R18-4); tabloda 7B (zincir) | R18-4, R16-2; KAR-05, KAR-06, OLC-12, OLC-15; AS-32, AS-42; N-011, N-012; D-004, D-005 | 1B |
| 04_DRIVE_DUZENI.md | Colab ve Drive klasör düzeni | — | 1B |
| kod/ortam_E/o6_jax_e_v8.py | Motor sürüm 8 (arşiv; bölünme benzetimi) | CAN-19 | 1B |
| kod/ortam_E/o6_jax_e_v7.py | Motor sürüm 7 (arşiv; ilk aşama C koşusu) | CAN-07 | 1B |
| kod/ortam_E/o6_jax_e_v6.py | Motor sürüm 6 (arşiv; §24.25 ΔI) | CAN-01; OLC-18; AS-29 | 1B |
| kod/ortam_E/o6_jax_e_v5.py | Motor sürüm 5 (arşiv) | AS-09 | 1B |
| kod/ortam_E/test_o6_e8.py | Sürüm 8 sınamaları (8/8) | CAN-19 | 1B |
| kod/ortam_E/test_o6_e7.py | Sürüm 7 sınamaları (11/11) | CAN-07 | 1B |
| kod/ortam_E/o6_hiz_e.py | Motor hız ölçümü | — | 1B |
| kod/ortam_E/o6_kademe1.py | kod/kademe1/o6_kademe1.py'nin kilitli kopyası (motorun varsayılanları) | CAN-09 | Kademe 1, 1B |
| kod/kademe1/o6_kademe1.py | Ortak tanımlar: varsayılanlar, genom düzeni (kilitli) | CAN-09 | Kademe 1 |
| kod/kademe1/o6_jax.py | Kademe 1 motoru (kilitli). `rep_age_sum` int32; 1 M adımda `gen` alanı taşıyor (R42-1; ön kayıtlı analiz kullanmıyor) | CAN-12, CAN-18; AS-38, AS-41; OLC-20; R42-1; D-004 | Kademe 1 |
| kod/kademe1/o6_analiz.py | Kademe 1 ön kayıtlı analiz (kilitli) | — | Kademe 1 |
| kod/kademe1/o6_colab.py | Kademe 1 ana test çalıştırıcısı (kilitli) | — | Kademe 1 |
| kod/kademe1/o6_rekabet.py | Rekabet testi çalıştırıcısı (kilitli) | — | Kademe 1 |
| kod/kademe1/o6_rekabet_analiz.py | Rekabet testi analizi Y1–Y5 (kilitli) | — | Kademe 1 |
| kod/kademe1/o6_uzun.py | Kademe 1 uzun koşu (9 M adım; tamamlandı) | — | Kademe 1 |
| kod/ortam_E/o6_uzun_analiz.py | Kademe 1 uzun koşu analizi | — | Kademe 1 |
| kod/kademe1/o6_kesif.py | Kademe 1 keşif analizleri 1 | — | Kademe 1 |
| kod/kademe1/o6_kesif2.py | Kademe 1 keşif analizleri 2 | — | Kademe 1 |
| belgeler/osf_form_metinleri.md | Kademe 1 ana test OSF ön kayıt metinleri | — | Kademe 1 |
| belgeler/osf_rekabet_metinleri.md | Rekabet testi OSF ön kayıt metinleri | — | Kademe 1 |
