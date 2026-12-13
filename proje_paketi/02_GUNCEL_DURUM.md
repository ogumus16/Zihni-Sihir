# Güncel durum (14 Aralık 2026, 01:50; saat araçtan)

En çok 3 KB; tarihçe yazılmaz. Belgeler: katalog_ortak.md, katalog_1b.md. Son denetim: D-014. Bekleyen not 1 (N-050).
Kod deposu: GitHub ogumus16/Zihni-Sihir (gizli). Talimat: ayarlarda sürüm 6; yedekte 7 (yapıştırılacak; §24.76 F). 15 Şubat 2027 GTX hatırlatması.

## Neredeyiz
1b-bellek, aşama C'den sonra. Kilitli: A1 (b) κ_h = 100 birincil; c = 8,59; zincir A0B0 → A0B0' → A0B1 → A1B1 (+ A1aB1, taban); sürüm 11 birincilde 'paylas'.
A0B0 sağlamlık, L3 GEÇMEDİ; r–K (§24.45). T2 kilitli öngörüyle uyumlu (§24.54). T2 × 'kopya' kilitli (§24.56).
A0B0 T4 okuması `fark_yok`; zincir tabanı T4 ölçümü (jax 0.11.1; §24.72, §24.76 B).

## Kart (§24.74–§24.76)
Varsayılan T4 (iş başına en ucuzu: L4 1,7×, A100 ~6× birim; adım hızı aynı). Kural karşılaştırmanın türüne göre: (1) eşleşme isteyen → aynı kart, jax, paralellik düzeni, deterministik; başka kart yalnızca kart sınamasıyla (tanım §24.76 C). (2) ayrı koşular → "çalıştırma ortamı farkı". Tür ve ayar tasarım kaydında, veriden önce.

## Sıradaki adım
1. §24.71 kararları (K1–K4) o6_istila.py sürüm 3'e (K1 tablo, K2 bootstrap + t aralığı, T1 betiğine benzetim_sifirla denetimi) ve sürüm 7 taslağına (K3); K4 ölçüt tartışmasına.
2. o6_istila.py sürüm 3 kaydı (D-014 m. 8.4): kart T4; XLA ayarı ve T2 ile karşılaştırmanın türü (2); künyede jax sürümü; sınama günlükleri üzerine yazılmasın (ad + zaman ya da `tee -a`). acma_T2.py sürüm 2 → T1, T3, T2 × 'kopya'.
3. Koşular sürerken: sürüm 7 bölüm 1; sürüklenme sınaması, T-ön; bölüm 2. A1B1 hız ölçümü.
4. Tanıların açılması; Gemini 8 değerlendirmesi (§24.64 E1 m. 3).
5. Ölçüt tartışması (AS-25 + AS-32 birlikte, AS-45, K4; D-014 Ek 3); Gemini 9 (önce `dayanak_agi` ve özet yansıları yenilenir, D-014 Ek 2).
6. Zincir tasarımı (D-014 m. 8.5): deterministik ayar §24.67 seçimi; jax sabitlenir ya da taban yeniden ölçülür; "paralel = sıralı" bayt sınaması; paralel düzende hız ve kart sıralaması. KAR-07 (c) damgası; birebirlik ön kapısı. seri_A0B0.py, tablo_A0B0.py depoya; AS-43.

## Kritik açık sorunlar (aşama kapısı)
- AS-20: bedel yarısının sınırlılık metni yazıldı (§24.77); kapanış denetmende.
- AS-25: T2 × 'kopya' okuması kilitli; kapanış ölçüt tartışması + denetmen.
- AS-32: (c) dalı olasılığı yorum ağacında yazılı değil.

## Öbür açıklar
AS-45 (bootstrap kapsamı, Önemli), AS-44, AS-42, AS-43, AS-18, AS-22, AS-27. Toplam 33.

## Kod
Depo ve KOD_LISTESI.md. Disk (Belgeler\YZ_Deney): özet\11aralik, özet\e11_colab, özet\Gemini kontrolleri\gemini_paketi_8.
