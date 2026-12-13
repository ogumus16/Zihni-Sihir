# Güncel durum (13 Aralık 2026, 11:32; saat araçtan)

En çok 3 KB; tarihçe yazılmaz. Belgeler: katalog_ortak.md, katalog_1b.md. Son denetim: D-012. Bekleyen not 4 (N-035…N-038): denetmen oturumu önerilir. Ekran kartı işleri Colab T4'te (talimat sürümü 5; 15 Şubat 2027 GTX hatırlatması).
Kod deposu: GitHub ogumus16/Zihni-Sihir (gizli). Talimat sürümü 5 ayarlarda; yedek diff ile aynı.

## Neredeyiz
1b-bellek, aşama C'den sonra. Kilitli: A1 (b) κ_h = 100 birincil; c = 8,59; zincir A0B0 → A0B0' → A0B1 → A1B1 (+ A1aB1, taban); sürüm 11 birincilde 'paylas'.
A0B0 sağlamlık, L3 GEÇMEDİ; r–K (§24.45). T2 kilitli öngörüyle uyumlu (§24.54). T2 × 'kopya' kilitli (§24.56).
§24.64: D-012 kararları kayıtlı; R20-1 rastgele yuvarlama (motor `b9907bbd15b17ebc`, 71/71 CPU); A0B0 T4 yeniden ölçümünün okuma kuralı (ε = 0,05, jackknife-t); Gemini 8 paketi hazır.

## Kararlar (§24.65)
paylas_bol yuvarlaması sınırlılıkla tutuldu. §24.64 F onaylandı: zincir tabanı her durumda A0B0 genomlarının T4 ölçümü; `fark_var` ise A0B0 T4'te yeniden koşulur. Gemini 8 kullanıcıda (ek mesajla).

## §24.66 (13 Aralık)
T4 Hücre 1: 69/71 + 26/26. Kalan (1) ekoloji: ekran kartında atomik toplama belirlenimsizliği (v10 kendisiyle de); deterministik işlemlerle v11↔v10 birebir. A1B1 T4'te 3,48× yavaş. §24.67: deterministik işlemler bu kod (Hücre 1–3) için onaylı; genel kural değil, her deneyde veriden önce seçilir.

## Sıradaki adım
1. Yeni çalışma zamanında Hücre 1 (o6_colab_e11.ipynb `0964de8e339acb48`; Drive'a olcum_A0B0_T4.py ve test_olcum_A0B0_T4.py yeni hâlleri): 71/71, 26/26 beklenir.
2. Hücre 2 (ONAY = True). Hücre 3 Gemini 8 değerlendirmesinden sonra; `fark_var` ise A0B0 yeniden koşu planı.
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
AS-44, AS-42, AS-43, AS-15, AS-18, AS-22, AS-27. Toplam 34 (+1 aday, N-035).

## Kod
Depo ve KOD_LISTESI.md. Disk (Belgeler\YZ_Deney): özet\11aralik, özet\e11_colab, özet\Gemini kontrolleri\gemini_paketi_8.
