# Kod listesi ve özetler (11 Aralık 2026, 02:27: o6_jax_e.py sürüm 11 R20-1 yuvarlaması (§24.64), test_o6_e11.py 71/71, olcum_A0B0_T4.py ve sınamaları, colab_e11.py; 10 Aralık 2026, 15:40: o6_jax_e.py sürüm 11 düzeltilmiş hâl (R20-2, §24.63), test_o6_e11.py 62/62; 12:20: o6_jax_e.py sürüm 11, o6_jax_e_v10.py, test_o6_e11.py; 11:41: o6_colab_C.ipynb iki özet, o6_bilgi_eksen.py, satır sonu notu; 9 Aralık 07:58: inceleme_A0B0.py; 02:25: acma_T2.py; 02:00: T2 yardımcıları; 7 Aralık: o6_istila.py sürüm 2)

Özet: SHA-256, ilk 16 karakter. Kilitli dosyalar ön kayıtta beyan edilen özetlerle aynıdır ve değiştirilmez.

Satır sonu notu (10 Aralık, D-011 m. 3, §24.61 D): proje bilgisine yükleme dosya sonuna satır sonu ekleyebilir. Bir proje ya da depo kopyasının özeti koşulan kopyanınkinden yalnızca bu yüzden ayrılabilir (örnek: o6_colab_C.ipynb). Koşulan kodun kanıtı künyedeki özetin bu listeyle eşleşmesidir (talimat sürümü 4); iki özet varsa ikisi de yazılır.

| Dosya | Klasör | Grup | Görevi | Durum | SHA-256 (ilk 16) |
|---|---|---|---|---|---|
| o6_analiz.py | kod/kademe1 | Kademe 1 | Ön kayıtlı analiz (H1, H2, H3a, H3b; Holm, Wilcoxon, bootstrap) | Kilitli | `c0665e01984f2b19` |
| o6_colab.py | kod/kademe1 | Kademe 1 | Ana testin çalıştırıcısı (90 koşu, kaldığı yerden devam) | Kilitli | `4f4348e66e249c8b` |
| o6_jax.py | kod/kademe1 | Kademe 1 | JAX simülasyon motoru (3B gölet, canlılar, ağ, 0/İ/S koşulları, standart gölet testi). Not (§24.42 R42-1): `rep_age_sum` int32, log'daki `gen` 1 M adıma doğru taşıyor; ön kayıtlı analiz kullanmıyor | Kilitli | `3003edfee6bbb0a0` |
| o6_kademe1.py | kod/kademe1 | Kademe 1 | Ortak tanımlar: varsayılan parametreler, genom düzeni, beslenme yolları, yön tablosu (o6_jax.py bunu kullanır) | Kilitli | `1cbec5d3da7f0aa3` |
| o6_kesif.py | kod/kademe1 | Kademe 1 | Sonradan keşif analizleri 1 | Keşif | `b5b1393a3cbb4f71` |
| o6_kesif2.py | kod/kademe1 | Kademe 1 | Sonradan keşif analizleri 2 | Keşif | `3b90d963b21f7455` |
| o6_rekabet.py | kod/kademe1 | Rekabet testi | Lenski tipi rekabet deneyi çalıştırıcısı | Kilitli | `b2894b9c11610d3a` |
| o6_rekabet_analiz.py | kod/kademe1 | Rekabet testi | Ön kayıtlı rekabet analizi (Y1–Y5) | Kilitli | `02e2e273d5ff7cb2` |
| o6_uzun.py | kod/kademe1 | Uzun koşu | Kademe 1 popülasyonlarını 9 milyon adıma sürdürür (keşif; tamamlandı) | Tamamlandı | `6ac293b959f1b1a9` |
| o6_jax_e.py | kod/ortam_E | Ortam modülü E | **Sürüm 11** (§24.62, §24.63, §24.64; kilitlenmedi; Gemini 8'e gönderilecek; `yavru_kopya` R20-2 düzeltmesiyle; `havuz_adim` ve `paylas_bol` R20-1 rastgele yuvarlamasıyla (`rastgele_yuvarla`, 11 Aralık; tam dalda önceki hâlle birebir). Önceki hâller hiç sonuç üretmedi: ilk hâl `54d89c7c9bb56d1f` koşulmadı; R20-2 hâli `9c935f1cab7be6ce` yalnızca CPU sınamalarında): bayraklar `ic_gurultu` (None/'sabit'/'lam'; iki havuz a, b; `havuz_adim`, `binom`, `kappa_h`), `yavru_durum` (None/'kopya'/'paylas'; `yavru_kopya` tek kaynak, `paylas_bol`), `say_duzelt` (son anlamlı terimde kırpma), `benzetim_sifirla` (T1; None/'hep'/'yari'); `make_engine(tani=True)`. Bayraklar kapalıyken sürüm 10 ile birebir (sınama 1, 12). Yalnızca proje ve depo kopyası (özet\e11_colab'da disk kopyası); Colab T4'te ekran kartı sınaması bekliyor (GTX 1650 kullanılmıyor, §24.63 D; colab_e11.py Hücre 1). **Sürüm 10** (§24.32; arşivi o6_jax_e_v10.py): enerji değişimi algısında kazanç ve bedel ayrı sayılır (R14-1); goreli_kayip kırpması (R14-2). Sürüm 9 (§24.31): `say` sayım örnekleyicisi (alım ve algı gerçek Poisson; R12-2), enerji düzeyi algısında λ gürültüsü (R12-3), bölünme benzetiminde tuz geri dönüşü ve 'shed' (R12-5), standart test ölçüsü 'net' ve karışık başlangıç (params_1b; R12-1, R12-4). Diskte özet\surum10 ve özet\T2_istila_v2 (7 Aralık, özet aynı) | Geliştirme | `b9907bbd15b17ebc` |
| o6_jax_e_v10.py | kod/ortam_E | Ortam modülü E | Sürüm 10 (arşiv; sürüm 11'in birebirlik sınamaları (1) ve (12) için gerekli; A0B0 ve T2'nin motoru) | Arşiv | `feddeaec49eec69c` |
| test_o6_e11.py | kod/ortam_E | Ortam modülü E | Sürüm 11 sınamaları (1)–(14) (71/71, bulut CPU, jax 0.12.1, NumPy 2.5.3; (14) R20-1 yuvarlaması dokuz madde ve (7)'nin parite koşulu her dalda, §24.64; (4)'e eta = 0 ve doyum sınamaları, §24.63; `--hizli` geliştirme için). o6_jax_e_v10.py ve o6_degerC.py ister. Önceki hâl `8fe77027ebe2900a` (62/62) | Geliştirme | `b985401c9323cab8` |
| olcum_A0B0_T4.py | kod/ortam_E | 1b, AS-42 | A0B0 genomlarının ΔF'sinin sürüm 10 ile T4'te yeniden ölçümü (`--asama olc`: yalnızca standart sınama, BAG_TOHUM, ekrana sayı yazmaz, kayıt noktası, künyede device_kind) ve §24.64 F'nin okuma kuralı (`--asama oku`: eşleşmiş jackknife-t, ε = 0,05, Bonferroni, sınıflama ve karar; yüzdelik bootstrap betimsel). o6_jax_e_v10.py, o6_degerC.py sürüm 6, o6_kademe1.py özetlerini denetler; o6_degerC'yi değiştirmeden sürüm 10'a bağlar | Yardımcı | `9e12e612c6dadccd` |
| test_olcum_A0B0_T4.py | kod/ortam_E | 1b, AS-42 | olcum_A0B0_T4.py sınamaları (26/26, bulut CPU, SciPy 1.18.1; sahte girdi; yanlış alarm 0,110 ve kapsam jackknife-t 0,911 / bootstrap 0,865) | Yardımcı | `5b15f6a6d1f93945` |
| colab_e11.py | kod/ortam_E | 1b | Colab hücreleri (§24.64 H): Hücre 1 yedi dosyanın özeti, kart türü T4 değilse durur, künye, test_o6_e11.py ve test_olcum_A0B0_T4.py; Hücre 2 A0B0 T4 ölçümü (`ONAY`); Hücre 3 okuma. Veri üretmez | Yardımcı | `965e6f1357b1fe61` |
| o6_jax_e_v9.py | kod/ortam_E | Ortam modülü E | Sürüm 9 (arşiv) | Arşiv | `2517028e1143b465` |
| o6_jax_e_v8.py | kod/ortam_E | Ortam modülü E | Sürüm 8 (arşiv; test_o6_e9.py için gerekli) | Arşiv | `425f3b0857a23f99` |
| test_o6_e9.py | kod/ortam_E | Ortam modülü E | Sürüm 9–10 sınamaları (26/26; R14-1 sızıntı sınamaları dahil) | Geliştirme | `94f3a3e8831ff532` |
| o6_jax_e_v7.py | kod/ortam_E | Ortam modülü E | Sürüm 7 (arşiv; test_o6_e8.py için gerekli; aşama C'nin durdurulan ilk koşusunun motoru) | Arşiv | `0744fab0d15beb7b` |
| test_o6_e8.py | kod/ortam_E | Ortam modülü E | Sürüm 8 sınamaları (8/8; sürüm 9'da κ_u ve λ kapalı eşdeğerlik) | Geliştirme | `1a42718fa25e0fdc` |
| o6_jax_e_v6.py | kod/ortam_E | Ortam modülü E | Sürüm 6 (arşiv; test_o6_e7.py için gerekli; §24.25 ΔI ölçümünün motoru) | Arşiv | `cc25de31431756b0` |
| test_o6_e7.py | kod/ortam_E | Ortam modülü E | Sürüm 7 sınamaları (11/11; sürüm 9'da λ kapalı eşdeğerlik) | Geliştirme | `a54b67737837076f` |
| o6_jax_e_v5.py | kod/ortam_E | Ortam modülü E | Sürüm 5 (arşiv; test_o6_e6.py eşdeğerlik sınaması için gerekli) | Arşiv | `598c8d4246c87479` |
| test_o6_e.py | kod/ortam_E | Ortam modülü E | Modül sınamaları (62/62, sürüm 10 üzerinde de) | Geliştirme | `f50b991df75adbd7` |
| test_o6_e6.py | kod/ortam_E | Ortam modülü E | Sürüm 6 sınamaları (22/22; sürüm 10 üzerinde de; eşdeğerlik için yeni test ayarları kapalı; enerji algısı sınaması sürüm 10 modeline göre) | Geliştirme | `8db8e844e299e978` |
| o6_kademe1.py | kod/ortam_E | Ortam modülü E | kod/kademe1/o6_kademe1.py'nin kopyası | Kilitli (kopya) | `1cbec5d3da7f0aa3` |
| o6_bilgi.py | kod/ortam_E | 1b bilgi ölçümü | **Sürüm 2**: geçmişin bilgi değeri (ΔI); izleyiciler sürüm 6 kurallarını taşır; parametreler kapalıyken sürüm 1 ile birebir | Geliştirme | `72fc7c53d951d440` |
| o6_bilgi_v1.py | kod/ortam_E | 1b bilgi ölçümü | Sürüm 1 (arşiv; aşama A–B bununla çalıştırıldı, §24.20) | Arşiv | `7832c370a8a24cc4` |
| test_o6_bilgi.py | kod/ortam_E | 1b bilgi ölçümü | o6_bilgi.py sınamaları (16/16) | Geliştirme | `41d047515c771bde` |
| o6_bilgi_eksen.py | kod/ortam_E | 1b tanı | Duyu gürültüsü ekseninde ΔI (§24.21) | Tanı | `00875fef842fe090` (yalnızca proje ve depo kopyası; diskte yok, disk özeti doğrulanamaz; D-011, §24.61 D) |
| tani_alim.py | kod/ortam_E | 1b tanı | Poisson alım ve sıcaklık sızıntısı tanısı (§24.22) | Tanı | `442b1aab7c993f4b` |
| o6_bilgi_lambda.py | kod/ortam_E | 1b bilgi ölçümü | Algısal sayım ölçeği ekseninde ΔI (§24.25) | Tanı | `bc65c666a12d65b9` |
| o6_degerC.py | kod/ortam_E | 1b aşama C | **Sürüm 6** (§24.33): ΔF'nin tanımsız durumları (_df; −∞; 'nearest' yüzdelik bootstrap), ozgun_yasanabilir (R15-1). Sürüm 5 (§24.32): yaşanabilirlik bayrağı (R14-3), giriş kazancı 0,01 (R14-4). Sürüm 4 (§24.31): net üretim ve karışık başlangıçla değerlendirme, σ 0,25→0,05, üç başlangıç (rastgele, en iyi el yazımı, öbür kanaldaki en iyi el yazımı). Önceki sürümlerin özellikleri: ΔF ve ΔF_özgün, Adam'lı ES, 12 bağımsız tohum, her λ'da rekabet + kendisiyle denetim, ince gözlem. Diskte özet\surum10 ve özet\T2_istila_v2 (7 Aralık, özet aynı) | Geliştirme | `3e72c2be3898b961` |
| o6_degerC_v5.py | kod/ortam_E | 1b aşama C | Sürüm 5 (arşiv) | Arşiv | `ac99429a6a4834b1` |
| o6_degerC_v4.py | kod/ortam_E | 1b aşama C | Sürüm 4 (arşiv) | Arşiv | `15d3fcdcb999c761` |
| o6_degerC_v3.py | kod/ortam_E | 1b aşama C | Sürüm 3 (arşiv) | Arşiv | `4c8330db7e7c37bb` |
| o6_degerC_v2.py | kod/ortam_E | 1b aşama C | Sürüm 2 (arşiv; durdurulan ilk koşu) | Arşiv | `2c571b3953b16e24` |
| o6_degerC_v1.py | kod/ortam_E | 1b aşama C | Sürüm 1 (arşiv; Gemini'nin incelediği) | Arşiv | `86a5a7bae9ed5d74` |
| test_o6_degerC.py | kod/ortam_E | 1b aşama C | o6_degerC.py sınamaları (41/41) | Geliştirme | `1cb5c0579b1d51d6` |
| o6_onkosul.py | kod/ortam_E | 1b aşama C | **Sürüm 2** (§24.40 E, §24.41): kendisiyle yarışın kayıtları da seriden doğrulanır; eski kuralın eşiği seriden. Karar mantığı sürüm 1 ile aynı (geçerli girdide birebir, sınanıyor). Sürüm 1 (§24.38 A): rekabet ön koşulu (KAR-06), eski kural (R16-3) ve AS-28 kuralı (birincil 'ilke'/'golet'). Bağımsız inceleme tamam: Gemini 7 Mesaj 3 + red team 18. L3 çıktısı açılmadan kilitlendi. Açma adımı: 03 Adım 7A | Kilitli | `15c9961d3ddf5dd1` |
| test_o6_onkosul.py | kod/ortam_E | 1b aşama C | o6_onkosul.py sınamaları (18/18; sentetik; sürüm 1 ile birebirlik ve mutasyon sınaması dahil; o6_onkosul_v1.py gerekir) | Kilitli | `aa291dff4c50fdae` |
| o6_onkosul_v1.py | kod/ortam_E | 1b aşama C | o6_onkosul.py sürüm 1 (arşiv; test_o6_onkosul.py birebirlik sınaması için gerekli) | Arşiv | `e1a44d6fb09a7e41` |
| rt17_kontrol.py | kod/ortam_E | 1b tanı | Red team 17 sayısal denetimi (§24.39 B, C): c numaraları, iki havuz süreci, (a)/(b) κ_h karşılaştırması; veri okumaz, NumPy, tohum 1. Özet N-006 ile aynı; diskte özet\3aralik (3 Aralık, özet aynı) | Tanı | `a864eea7f4f39460` |
| r17_10_notr.py | kod/ortam_E | 1b tanı | R17-10 denetimi (§24.42 A): Kademe 1 sonuclar3b/0_<s>.json'dan 1 M adımda ortalama |nötr|, [0,85; 3,4] kararı; kod özeti ön denetimi, npz birebirlik, İ/S betimsel. Standart kütüphane ve NumPy. Diskte özet\3aralik (özet aynı); çıktı r17_10_sonuc.json `ddb3ada0464cba5b` | Tanı | `7650f9575c313732` |
| o6_istila.py | kod/ortam_E | 1b tanı T2 | **Sürüm 2** (§24.49 B, §24.50): E = 48 ve R = 8 kilitli (yalnızca --kucuk ile değişir), güç pilotu kaldırıldı, `--hiz` E = 48'de 7/4/2 λ süresi ve D1–D2 λ önerisi, denge düzeyinde kayıt noktası (`<ad>.parca.json`, `--en_cok_denge`, sürdürmeler `kosul['surdurme']`'de), özette `GA90_genislik`. Sürüm 1 (§24.46 C, §24.48; `edff747f8db9d65c`; hiç koşulmadı, arşivlenmedi): denge, yer değiştirmeli çatal, ortak rastgele sayılı iki kol, havuzlanmış r̂, C5, `kosul`. o6_jax_e.py sürüm 10 ve o6_degerC.py sürüm 6'yı değiştirmeden kullanır; özetleri tutmazsa durur. T2 ana koşusu Colab T4'te (§24.52; 14/14, tek başlatma, D-008 Ek); açma usulü §24.53, açma §24.54 (C0–C5). Diskte özet\T2_istila_v2 (7 Aralık, özet aynı) | Geliştirme | `863504fb7d8eb381` |
| test_o6_istila.py | kod/ortam_E | 1b tanı T2 | o6_istila.py sürüm 2 sınamaları 1–7 (50/50, CPU, jax 0.12.1; 6: kesilip sürdürülen koşu kesintisizle birebir; 7: E ve R kilidi). GTX 1650'de 50/50 (§24.51), Colab T4'te 50/50 (§24.52, kullanıcı beyanı). Diskte özet\T2_istila_v2 | Geliştirme | `e254df3ad74a3f68` |
| colab_T2.py | kod/ortam_E | 1b tanı T2 | Colab hücreleri: Hücre 1 özetler ve sınamalar, Hücre 2 `--hiz`, Hücre 3 ana koşu. Veri üretmez; o6_istila.py'yi çağırır. Bu kopyada `LAMBDALAR` boş (`assert`); ana koşuda kullanılan Hücre 3 §24.53 A'da. Günlükleri sonuç klasörüne yazar (adlarda "L4", koşu T4'te; §24.53 C1). Diskte özet\T2_istila_v2 (özet aynı, 9 Aralık) | Yardımcı | `809ba510934971b8` |
| wsl_sinama.sh | kod/ortam_E | 1b tanı T2 | GTX 1650 (WSL) sınama betiği: kodu ~/o6/T2_istila_v2'ye kopyalar, özetleri ve test_o6_istila.py'yi çalıştırır (§24.51 A). Diskte özet\T2_istila_v2 (özet aynı, 9 Aralık) | Yardımcı | `a541fd80f402a8f0` |
| acma_T2.py | kod/ortam_E | 1b tanı T2 | **Sürüm 1** (§24.53 D, §24.54 D): T2 sonuçlarının basamaklı açılması (`--basamak` C0–C5); her basamak yalnızca kendi alanlarını yazdırır (AS-43). C0 liste ve özet, C1 günlükleri gunluk/'e taşır ve satır türlerini sayar, C2 künye, C3 λ eşlemesi (10⁻⁵), C4 kilitli öngörü ve bağımsız yeniden hesap (seriden r̂, bootstrap), C5 betimsel. Beklenen değerler o6_istila.py sürüm 2'ye bağlı (T2 × 'kopya' için yeni sürüm gerekir). Standart kütüphane ve NumPy; veri üretmez. Diskte özet\acilis_T2 (özet aynı, 9 Aralık); çıktı acma_cikti.txt `fd0a043b2345bd24` | Yardımcı | `f39f876804a31c19` |
| test_acma_T2.py | kod/ortam_E | 1b tanı T2 | acma_T2.py sınamaları (31/31; sahte dosyalar o6_istila.py'nin `r_hat`, `r_istila`, `bootstrap_ga`, `ozet` kopyasıyla). Kapsayıcıda ve kullanıcının makinesinde (Python 3.10.12, NumPy 2.2.6). Diskte özet\acilis_T2 | Yardımcı | `f4730526c4053fc6` |
| inceleme_A0B0.py | kod/ortam_E | 1b tanı | A0B0 genom incelemesi (§24.57 planı, §24.58 sonuçları; VERİ SONRASI, BETİMSEL): `--adim` yapi (genom yapısı, zaman sabitleri, ağırlık büyüklüğü, ES yer değiştirmesi), ekoloji (seyrek / kalabalık / istilacı motor koşuları, kayıtlar), durtu (NumPy denetleyicisiyle dürtü yanıtı, logit biriminde), birebir, ozet. df_lam özetlerini §24.54 C0 ile denetler. o6_jax_e.py sürüm 10, o6_degerC.py sürüm 6, o6_istila.py sürüm 2'yi değiştirmeden kullanır. Bulutta CPU, jax 0.12.1, NumPy 2.5.3. Diskte özet\inceleme_A0B0 (özet aynı, 9 Aralık); çıktılar yapi.json `292780a77df30078`, durtu.json `83a36d7f7890b085`, ozet.json `0bdae774790e5d37` | Yardımcı | `d1d503ceb8bf9f24` |
| o6_colab_C.ipynb | defterler | 1b aşama C | Aşama C'nin Colab defteri (L4; kayıt noktalı; çıktılar YZDeney/sonuclar/es). İki özet, içerik aynı; fark yalnızca dosya sonundaki satır sonu (D-011 m. 3; disk özeti 10 Aralık'ta yeniden hesaplandı). Diskteki eski sürümler: asamaC `6756dbf96da895c5`, surum7 `c5f471f36d4b9dc4`, surum8 `cd8f87b01c02c85c`, surum9 `925c5d292a3dd4c0` | Geliştirme | disk (özet\surum10) `6f9745cc4242e29d`; proje ve depo `b8b235345837dfd0` |
| o6_hiz_e.py | kod/ortam_E | Ortam modülü E | Hız ölçümü | Kullanıldı | `1f7e7e91768c7bd8` |
| o6_k1_guc.py | kod/ortam_E | 1b hazırlık | Kademe 1 ham bellek verisi ve güç hesabı | Kullanıldı | `0531ba0a26f5d670` |
| o6_uzun_analiz.py | kod/ortam_E | Uzun koşu | Uzun koşu analizi | Kullanıldı | `b867beefdfa6d21a` |

## Bağımlılıklar

Python 3.11+, JAX (ekran kartı için CUDA sürümü), NumPy, SciPy. Ekran kartında `XLA_PYTHON_CLIENT_PREALLOCATE=false` önerilir. o6_bilgi*.py ve o6_onkosul.py ekran kartı gerektirmez (o6_onkosul.py yalnızca standart kütüphane; rt17_kontrol.py, r17_10_notr.py ve acma_T2.py yalnızca NumPy). Colab düzeni: 04_DRIVE_DUZENI.md.

## Belgeler

| Dosya | İçerik |
|---|---|
| belgeler/zeka_modeli.md | Model: kurallar, ilkeler, aşamalar, kanıt haritası, öngörüler (Ö1–Ö19), kaynaklar |
| belgeler/gunluk/24_NN.md | Deney günlüğü, §24.40'tan başlayarak bölüm başına bir dosya |
| belgeler/o6_deney_tasarimi_2.md | Deney günlüğü, cilt 2: §24.39; değiştirilmez ve eklenmez |
| o6_deney_tasarimi.md (proje bilgisinin kökünde) | Deney günlüğü, cilt 1: §1–§24.38 ve Kaynaklar; arşiv, değiştirilmez (`d82151392b5218b3`) |
| 01_PROJE_TALIMATLARI.md | Proje ayarlarındaki talimat metninin yedeği (bitiş işaretli) |
| belgeler/dayanak_agi.md | Varsayım denetimi (yalnızca denetmen yazar) |
| belgeler/notlar/N-NNN.md, belgeler/notlar/D-NNN.md | Çalışma oturumlarının notları (N-007'den) ve denetmen kayıtları (D-002'den) |
| belgeler/dayanak_agi_notlar.md | Eski not dosyası (N-001…N-006, D-001); eklenmez |
| katalog_ortak.md, katalog_1b.md | Belge katalogları; kimlik kuralı ve dosya düzeni başlarında |
| gemini/GEMINI_INCELEME.md … gemini/GEMINI_INCELEME_8.md (+ _yanit), gemini/zeka_modeli_deney_ozeti.md | Bağımsız inceleme istemleri (1: belgeler; 2: kod; 3: standart testin geçerliliği; 4: sürüm 9 denetimi; 5: ana koşu öncesi son denetim; 6: değişiklik sınıflama ölçütü; 7: A1/κ_h, c kuralı, AS-39, yavru durumu; 8: motor sürüm 11, tanı tasarımları, tetik taslağı, kart türü ve A0B0 T4 kuralı) ve modelin deneyle ilgili özeti |
| belgeler/osf_form_metinleri.md | Ana testin OSF ön kayıt metinleri |
| belgeler/osf_rekabet_metinleri.md | Rekabet testinin OSF ön kayıt metinleri |
