# Güncel durum (14 Aralık 2026, 02:48; saat araçtan)

En çok 3 KB; tarihçe yazılmaz. Belgeler: katalog_ortak.md, katalog_1b.md. Son denetim: D-014. Bekleyen not 4 (N-050…N-053): **denetmen oturumu önerilir.**
Kod deposu: GitHub ogumus16/Zihni-Sihir (gizli). Talimat: ayarlarda sürüm 7; üç madde ön kontrolden sonra karara (N-052). 15 Şubat 2027 GTX hatırlatması.

## Neredeyiz
1b-bellek, aşama C'den sonra. Kilitli: A1 (b) κ_h = 100 birincil; c = 8,59; zincir A0B0 → A0B0' → A0B1 → A1B1 (+ A1aB1, taban); sürüm 11 birincilde 'paylas'.
A0B0 sağlamlık, L3 GEÇMEDİ; r–K (§24.45). T2 kilitli öngörüyle uyumlu (§24.54). T2 × 'kopya' okuması K1 (§24.71).
Tanı kodları hazır (§24.79, koşu yok): o6_istila.py sürüm 3 (T2 × 'kopya'), acma_T2.py sürüm 2, tani_T1.py; CPU 79/79, 61/61, 19/19. Kart T4, deterministik XLA; T2 ↔ T2 × 'kopya' tür (2) "çalıştırma ortamı farkı".

## Kart (§24.74–§24.76)
Varsayılan T4. (1) eşleşme isteyen → aynı kart, jax, paralellik düzeni, deterministik; başka kart yalnızca kart sınamasıyla (§24.76 C). (2) ayrı koşular → "çalıştırma ortamı farkı". Tür ve ayar tasarım kaydında, veriden önce.

## Sıradaki adım
1. J hücreleri (§24.78 A4, J5) ve T2 × 'kopya' ile T1'in Colab hücreleri (§24.79 A5 b: `tee -a`, başlama zamanlı ad, J1); J2 izine o6_istila.py `--kucuk --nakil kopya` (§24.79 F bağ 3).
2. J0–J4 Colab'da (üç oturum, ≥ 72 saat).
3. Öneri: §24.78 A1 taban ölçümü T1'den önce (R22-4). T1 okuma kuralı veriden önce (§24.79 B4; R22-3). Sonra T1, T3 (betik yok), T2 × 'kopya' (`--hiz` ve λ kararı önce).
4. §24.71 K3 sürüm 7 taslağına; K4 ölçüt tartışmasına. Koşular sürerken: sürüm 7 bölüm 1; sürüklenme sınaması, T-ön; bölüm 2. A1B1 hız ölçümü.
5. Tanıların açılması; Gemini 8 değerlendirmesi (§24.64 E1 m. 3).
6. Ölçüt tartışması (AS-25 + AS-32, AS-45, K4, R22-2); Gemini 9 (+ §24.78 D; önce `dayanak_agi` ve özet yansıları, D-014 Ek 2).
7. Zincir tasarımı (D-014 m. 8.5); taban yeniden ölçümü; KAR-07 (c) damgası; birebirlik ön kapısı. seri_A0B0.py, tablo_A0B0.py depoya; AS-43.

## Kritik açık sorunlar (aşama kapısı)
- AS-20: sınırlılık metni yazıldı (§24.77), duyarlılık analizi tasarlandı (§24.78 B); kapanış denetmende.
- AS-25: T2 × 'kopya' kodu hazır; kapanış ölçüt tartışması + denetmen.
- AS-32: (c) dalı olasılığı yorum ağacında yazılı değil.

## Öbür açıklar
AS-45 (Önemli), AS-44, AS-42, AS-43, AS-18, AS-22, AS-27. Toplam 33.

## Kod
Depo ve KOD_LISTESI.md. Disk (Belgeler\YZ_Deney): özet\11aralik, özet\e11_colab, özet\Gemini kontrolleri\gemini_paketi_8.
