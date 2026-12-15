# Güncel durum (15 Aralık 2026, 11:05; saat araçtan)

En çok 3 KB; tarihçe yazılmaz. Belgeler: katalog_ortak.md, katalog_1b.md. Son denetim: D-015. Bekleyen not 4 (N-055…N-058) → denetmen oturumu önerilir.
Kod deposu: GitHub ogumus16/Zihni-Sihir (gizli); kod yedeği YZ_Deney\yedek\proje_paketi\kod; disk düzeni belgeler/disk_duzeni.md (N-058). Talimat: sürüm 8 yazıldı, yapıştırılmadı (ayarlarda 7); sürüm 9 planlı (kod yedeği yolu ve kapsamı). 15 Şubat 2027 GTX hatırlatması.

## Neredeyiz
1b-bellek, aşama C'den sonra. Kilitli: A1 (b) κ_h = 100 birincil; c = 8,59; zincir A0B0 → A0B0' → A0B1 → A1B1 (+ A1aB1, taban); sürüm 11 birincilde 'paylas'.
A0B0 sağlamlık, L3 GEÇMEDİ; r–K (§24.45). T2 kilitli öngörüyle uyumlu (§24.54). T2 × 'kopya' okuması K1 (§24.71).
Okuma kuralları veriden önce: T1 §24.83 (D_m), T3 §24.85 A (KAR-06 kuralı, 'yok' taban koşulu), A1 §24.78 A2 (okuma_A1.py, §24.85 B).
Kod hazır (koşu yok): tani_T1.py s2, o6_istila.py s4, acma_T2.py s3, tani_T3.py, okuma_T3.py, okuma_A1.py, ortam_J.py, kunye_ortak.py, colab_tani.py s2.

## Kart (§24.74–§24.76)
Varsayılan T4. (1) eşleşme isteyen → aynı kart, jax, paralellik, deterministik; başka kart yalnızca kart sınamasıyla. (2) ayrı koşular → "çalıştırma ortamı farkı".

## Sıradaki adım
1. Talimat sürüm 9 (8 + kod yedeği satırı; kapsam kararından sonra), sonra kullanıcı yapıştırır. Drive `kod/tani/`'ye §24.85'in yeni dosyaları (okuma_A1.py, okuma_T3.py, karsilastir_kart.py, o6_onkosul.py, seri_A0B0.py, colab_tani.py s2).
2. Colab: J0 → J1–J2 her oturum → J3 (aynı gün, ≥ 24 s, ≥ 72 s; kesik sınama) → A1 + A1o (jax X) → T1 (referans, gerekirse ayrım, okuma) → T3 `--hiz` (kestirim yeni bölüme, sonra koşu, T3o) → T2 × 'kopya' (`--hiz`, λ ve parça kararı yeni bölüme).
3. Zincir tasarım kaydı: KAR-07'nin üç koşulu ve yineleme dalı (D-015 m. 4, m. 10.5); P3 koşusu a'yı kaydeder (§24.82 C).
4. §24.71 K3 sürüm 7 taslağına; sürüm 7 bölüm 1, sürüklenme sınaması, T-ön, bölüm 2; A1B1 hız ölçümü.
5. Tanıların açılması; Gemini 8 değerlendirmesi (§24.64 E1 m. 3). Kuram incelemesi 1 (N-057; gemini/GEMINI_INCELEME_kuram_1.md, iki mesaj sırayla; 1b'ye etkisi yok): yanıt çalışma oturumunda.
6. Ölçüt tartışması (AS-25 + AS-32, AS-45, K4, R22-2, R24-2); Gemini 9 (+ §24.78 D, §24.82; önce yansılar).
7. KAR-07 (c) damgası; birebirlik ön kapısı; tablo_A0B0.py depoya; AS-43.

## Kritik açık sorunlar (aşama kapısı)
- AS-25: T1, T3 okuma kuralları ve T2 × 'kopya' kodu hazır; kapanış ölçüt tartışması + denetmen.
- AS-32: (c) dalı olasılığı yorum ağacında yazılı değil.

## Öbür açıklar
AS-20 sınırlılık (§24.77 + §24.82). AS-45 (Önemli), AS-44, AS-42, AS-43, AS-35, AS-18, AS-22, AS-27. Toplam 32.

## Kod
Depo ve KOD_LISTESI.md. Disk (Belgeler\YZ_Deney): yedek\proje_paketi\kod\ortam_E (§24.79, §24.84, §24.85 kodları), kosu\e11_colab, gemini\gemini_paketi_8.
