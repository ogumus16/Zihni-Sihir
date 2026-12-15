# Güncel durum (15 Aralık 2026, 08:04; saat araçtan)

En çok 3 KB; tarihçe yazılmaz. Belgeler: katalog_ortak.md, katalog_1b.md. Son denetim: D-015. Bekleyen not 1 (N-055).
Kod deposu: GitHub ogumus16/Zihni-Sihir (gizli); kod yedeği YZ_Deney\yedek\kod. Talimat: sürüm 8 yazıldı, **ayarlara yapıştırılmayı bekliyor** (ayarlarda 7). 15 Şubat 2027 GTX hatırlatması.

## Neredeyiz
1b-bellek, aşama C'den sonra. Kilitli: A1 (b) κ_h = 100 birincil; c = 8,59; zincir A0B0 → A0B0' → A0B1 → A1B1 (+ A1aB1, taban); sürüm 11 birincilde 'paylas'.
A0B0 sağlamlık, L3 GEÇMEDİ; r–K (§24.45). T2 kilitli öngörüyle uyumlu (§24.54). T2 × 'kopya' okuması K1 (§24.71).
Kararlar §24.81: yedi λ, parçalı koşu (≤ 20 birim, ≤ 6 parça); B3 eşiği 1e-4; J4 3/1/1 + yeniden tabanlama; T3'e 'yok' kolu. §24.82 κ* parçalı, a ölçülür. §24.83 T1 okuma kuralı (D_m birincil).
Kod hazır (§24.84, koşu yok): tani_T1.py s2, o6_istila.py s4, acma_T2.py s3, tani_T3.py, ortam_J.py, kunye_ortak.py, colab_tani.py; CPU 45/45, 88/88, 69/69, 23/23, 19/19.

## Kart (§24.74–§24.76)
Varsayılan T4. (1) eşleşme isteyen → aynı kart, jax, paralellik, deterministik; başka kart yalnızca kart sınamasıyla. (2) ayrı koşular → "çalıştırma ortamı farkı".

## Sıradaki adım
1. Kullanıcı: talimat sürüm 8'i ayarlara yapıştır (gövde 01'de, "---"dan sonra).
2. Çalışma: T3 okuma kuralı (T3 koşusundan önce, veriden önce); A1 okuma hücresi.
3. Colab: J0 → J1–J2 her oturum → J3 (aynı gün, ≥ 24 s, ≥ 72 s; kesik sınama) → A1 (jax X) → T1 (referans, gerekirse ayrım, okuma) → T3 (`--hiz`) → T2 × 'kopya' (`--hiz`, λ ve parça kararı yeni bölüme).
4. Zincir tasarım kaydı: KAR-07'nin üç koşulu ve yineleme dalı (D-015 m. 4, m. 10.5); P3 koşusu a'yı kaydeder (§24.82 C).
5. §24.71 K3 sürüm 7 taslağına; sürüm 7 bölüm 1, sürüklenme sınaması, T-ön, bölüm 2; A1B1 hız ölçümü.
6. Tanıların açılması; Gemini 8 değerlendirmesi (§24.64 E1 m. 3).
7. Ölçüt tartışması (AS-25 + AS-32, AS-45, K4, R22-2); Gemini 9 (+ §24.78 D, §24.82; önce yansılar).
8. KAR-07 (c) damgası; birebirlik ön kapısı; tablo_A0B0.py depoya; AS-43.

## Kritik açık sorunlar (aşama kapısı)
- AS-25: T2 × 'kopya' ve T3 kodu hazır; kapanış ölçüt tartışması + denetmen.
- AS-32: (c) dalı olasılığı yorum ağacında yazılı değil.

## Öbür açıklar
AS-20 sınırlılık (§24.77 + §24.82). AS-45 (Önemli), AS-44, AS-42, AS-43, AS-35, AS-18, AS-22, AS-27. Toplam 32.

## Kod
Depo ve KOD_LISTESI.md. Disk (Belgeler\YZ_Deney): yedek\kod\ortam_E (§24.79 ve §24.84 kodları), özet\e11_colab, özet\Gemini kontrolleri\gemini_paketi_8.
