# Güncel durum (15 Aralık 2026, 16:41; saat araçtan)

En çok 3 KB; tarihçe yazılmaz. Belgeler: katalog_ortak.md, katalog_1b.md. Son denetim: D-016. Bekleyen not 1 (N-060).
Depo GitHub ogumus16/Zihni-Sihir (gizli); yedek YZ_Deney\yedek\<depo yolu>; disk düzeni belgeler/disk_duzeni.md. Talimat sürüm 9 ayarlarda (diff boş). 15 Şubat 2027 GTX hatırlatması.

## Neredeyiz
1b-bellek, aşama C'den sonra. Kilitli: A1 (b) κ_h = 100 birincil; c = 8,59; zincir A0B0 → A0B0' → A0B1 → A1B1 (+ A1aB1, taban); sürüm 11 birincilde 'paylas'.
A0B0 sağlamlık, L3 GEÇMEDİ; r–K (§24.45). T2 kilitli öngörüyle uyumlu (§24.54). Okuma kuralları veriden önce: T1 §24.83, T3 §24.85 A, A1 §24.78 A2, T2 × 'kopya' §24.71 K1.
T1 yeniden tabanlama dalı §24.87 (tani_T1.py s3). Zincir kaydı bölüm 1 §24.89. σ_ek / k_ek: (b) yolu, 1b zincirinden sonra (§24.88).
Kod hazır (koşu yok): tani_T1.py s3, o6_istila.py s4, acma_T2.py s3, tani_T3.py, okuma_T3.py, okuma_A1.py, ortam_J.py, kunye_ortak.py, colab_tani.py s3.

## Kart (§24.74–§24.76)
Varsayılan T4. (1) eşleşme isteyen → aynı kart, jax, paralellik, deterministik. (2) ayrı koşular → "çalıştırma ortamı farkı".

## Sıradaki adım
1. **Karar (kullanıcı, J0'dan önce):** §24.87 D (i) "ortam_farki" ama J geçiyor; (ii) yeniden tabanlamada X' = X. Öneriler §24.87 D; kodlanırsa J0'dan önce (ortam_J, tani_T1 yeni sürüm).
2. Drive `kod/tani/`: okuma_A1.py, okuma_T3.py, karsilastir_kart.py, o6_onkosul.py, seri_A0B0.py, tani_T1.py s3, colab_tani.py s3 (KOD_LISTESI özetleriyle).
3. Colab: J0 → J1–J2 her oturum → J3 (aynı gün, ≥ 24 s, ≥ 72 s; kesik) → A1 + A1o (jax X) → T1 (referans, gerekirse ayrım, okuma) → T3 `--hiz` (kestirim yeni bölüme, sonra koşu, T3o) → T2 × 'kopya' (`--hiz`, λ ve parça kararı yeni bölüme).
4. Zincir kaydının sonraki bölümleri (halka kodu, aşama C sürüm 7, K2 sınaması, J5 düzeni, süre); §24.71 K3 sürüm 7 taslağına; sürüklenme sınaması, T-ön; A1B1 hız.
5. Tanıların açılması; Gemini 8 değerlendirmesi (§24.64 E1 m. 3).
6. Ölçüt tartışması (AS-25 + AS-32, AS-45, K4, R22-2, R24-2); Gemini 9 (+ §24.78 D, §24.82, §24.89; önce yansılar).
7. KAR-07 (c) damgası; birebirlik ön kapısı; tablo_A0B0.py depoya; AS-43.

## Kritik açık sorunlar (aşama kapısı sağlanmıyor)
- AS-25: okuma kuralları ve kod hazır; kapanış koşular, okumalar, ölçüt tartışması + denetmen.
- AS-32: (c) dalı olasılığı yorum ağacında yazılı değil.

## Öbür açıklar
AS-20 sınırlılık (§24.77 + §24.82). AS-45 (Önemli), AS-44, AS-42, AS-43, AS-35, AS-18, AS-22, AS-27. Toplam 32.
