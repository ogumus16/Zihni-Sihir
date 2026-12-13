# Güncel durum (13 Aralık 2026, 14:20; saat araçtan)

En çok 3 KB; tarihçe yazılmaz. Belgeler: katalog_ortak.md, katalog_1b.md. Son denetim: D-013. Bekleyen not 3 (N-043, N-044, N-045): **denetmen oturumu önerilir.** Ekran kartı işleri Colab T4'te (talimat sürümü 5; 15 Şubat 2027 GTX hatırlatması).
Kod deposu: GitHub ogumus16/Zihni-Sihir (gizli). Talimat sürümü 5 ayarlarda; yedek diff ile aynı.

## Neredeyiz
1b-bellek, aşama C'den sonra. Kilitli: A1 (b) κ_h = 100 birincil; c = 8,59; zincir A0B0 → A0B0' → A0B1 → A1B1 (+ A1aB1, taban); sürüm 11 birincilde 'paylas'.
A0B0 sağlamlık, L3 GEÇMEDİ; r–K (§24.45). T2 kilitli öngörüyle uyumlu (§24.54). T2 × 'kopya' kilitli (§24.56).
§24.64: D-012 kararları kayıtlı; R20-1 rastgele yuvarlama (motor `b9907bbd15b17ebc`, 71/71 CPU); A0B0 T4 yeniden ölçümünün okuma kuralı (ε = 0,05, jackknife-t); Gemini 8 paketi hazır.

## Kararlar (§24.65)
paylas_bol yuvarlaması sınırlılıkla tutuldu. §24.64 F onaylandı: zincir tabanı her durumda A0B0 genomlarının T4 ölçümü; `fark_var` ise A0B0 T4'te yeniden koşulur. Gemini 8 kullanıcıda (ek mesajla).

## §24.66–§24.68 (13 Aralık)
Varsayılan ayarda ekran kartı atomik toplaması belirlenimsiz (v10 kendisiyle de). Deterministik işlemlerle T4: 71/71 + 26/26 (D-012 m. 3 koşul 1 karşılandı); hız bedeli yok. A1B1 T4'te 3,45×. Ayar her deneyde veriden önce seçilir (§24.67).

## Sıradaki adım
1. §24.72: A0B0 T4 okuması `fark_yok` (D 4 ondalıkta 0); zincir tabanı T4 ölçümü; yeniden koşu yok. Kart türü tartışması gündemde.
   **§24.73: A100 betimsel sınaması hazır** (o6_colab_A100.ipynb; Drive'a karsilastir_kart.py ve sınaması); kullanıcı A100 bulunca koşar; okuma kuralı C1–C5; sonuç §24.74. Kart seçmez.
2. §24.71 kararları (K1–K4) o6_istila.py sürüm 3'e (K1 tablo, K2 bootstrap + t aralığı, T1 betiğine benzetim_sifirla denetimi) ve sürüm 7 taslağına (K3) işlenir; K4 ölçüt tartışmasına.
3. o6_istila.py sürüm 3, acma_T2.py sürüm 2 (device_kind, XLA_FLAGS; ayar tasarımda seçilir) → T1, T3, T2 × 'kopya'.
4. Koşular sürerken: sürüm 7 bölüm 1; sürüklenme sınaması, T-ön; bölüm 2. A1B1 hız ölçümü (zincir süresi).
5. Tanıların açılması; Gemini 8 değerlendirmesi (§24.64 E1 m. 3).
6. Ölçüt tartışması; Gemini 9.
7. Zincir açılmadan: AS-20 metni; KAR-07 (c) damgası; birebirlik ön kapısı (deterministik ayarla). seri_A0B0.py, tablo_A0B0.py depoya; AS-43.

## Kritik açık sorunlar (aşama kapısı)
- AS-20: bedel yarısı (gerekçeli sınırlılık) kaldı.
- AS-25: T2 × 'kopya' okuması kilitli; kapanış ölçüt tartışması + denetmen.
- AS-32: (c) dalı olasılığı yorum ağacında yazılı değil.

## Öbür açıklar
AS-45 (bootstrap kapsamı, Önemli), AS-44, AS-42, AS-43, AS-18, AS-22, AS-27. Toplam 33 (AS-15, AS-24 kapandı; D-013).

## Kod
Depo ve KOD_LISTESI.md. Disk (Belgeler\YZ_Deney): özet\11aralik, özet\e11_colab, özet\Gemini kontrolleri\gemini_paketi_8.
