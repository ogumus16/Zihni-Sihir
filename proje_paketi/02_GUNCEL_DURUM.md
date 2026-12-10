# Güncel durum (10 Aralık 2026, 08:10; saat araçtan)

En çok 3 KB; tarihçe yazılmaz. Belgeler: katalog_ortak.md, katalog_1b.md. Son denetim: notlar/D-009.md. **Bekleyen not 3 (N-026, N-027, N-028): denetmen oturumu önerilir.**

## Neredeyiz
1b-bellek, aşama C'den sonra. Kilitli: A1 (b) κ_h = 100 birincil, (a) sağlamlık; c = 8,59; tek adımlık geçmiş kopya; zincir A0B0 → A0B0' → A0B1 → A1B1 (+ A1aB1, taban). Sürüm 11 birincilde 'paylas'.
A0B0 (§24.44) sağlamlık, L3 GEÇMEDİ; r–K (§24.45). T2 (§24.54–55) kilitli öngörüyle uyumlu; A1'i A2'den ayırmaz. T2 × 'kopya' kilitli (§24.56). Genom incelemesi (§24.58, VERİ SONRASI): enerji değişimine bağlı "kal/yürü" mandalı, K'de kaynakta "yürü"ye dönüyor.
**§24.59 kilitli:** E1 damgası; iki basamaklı 2c tetiği (yalnızca b_out[1] sınırdaysa ucuz denetim, ε = 0,01; T-ön'ün karar kuralı önceden; anahtarlı); 'kopya' tek işlev; iş sırası.

## Sıradaki adım (§24.59 E)
1. Sürüm 11 kodu ve (1)–(13) sınamaları (T1 bayrağı; 'kopya' tek işlev).
2. o6_istila.py sürüm 3 (nakil 'kopya' işlevini çağırır; §24.53 E), acma_T2.py sürüm 2 → T1, T3, T2 × 'kopya' koşuları. Koşular sürerken 3–5.
3. Aşama C sürüm 7 bölüm 1: sınır, izdüşüm, `es_adim`, sınır içi el ızgarası, tetik anahtarları (varsayılan kapalı); birebirlik.
4. Sürüklenme sınaması ve T-ön (tek yardımcı betik; es_v3_A0B0 erişimi) → §24.60; anahtar değerleri kurala göre; E1 düzeltmesi.
5. Sürüm 7 bölüm 2: `kosul`, kart türü, jax sürümü (AS-42), sınırda gen ve uyku payı raporu; sınama paketi.
6. Red team ve Gemini (sürüm 7, §24.59 C). Ret → anahtar kapanır.
7. Ölçüt tartışması (§24.46 G; AS-44), 2'deki tanılardan sonra.
8. Zincir açılmadan: AS-20 sınırlılık metni (mandal bedelsiz 100–8000'lik ağırlıklara dayanır); KAR-07 (c) damgası (§24.43, §24.56 D); birebirlik ön kapısı → A0B0' → A0B1 → A1B1, A1aB1, taban → koşul seçimi.
9. A1B1 açılmadan: AS-44; KAR-05/7B; seri_A0B0.py ve tablo_A0B0.py proje bilgisine ve KOD_LISTESI.md'ye (T3'ten önce); defter sonuç satırları yalnızca dosyaya (AS-43). zeka_modeli.md'nin sonraki değişikliğinde §11'e risk_notlari.md yönlendirmesi; Gemini paketinden önce YZ_Deney\dayanak_agi yansısı.

## Kritik açık sorunlar (aşama kapısı)
- AS-20: yalnızca bedel yarısı (gerekçeli sınırlılık) kaldı.
- AS-25: T2 bitti; T2 × 'kopya' okuması kilitli; kapanış ölçüt tartışması + denetmen.
- AS-32: (c) dalı olasılığı yorum ağacında yazılı değil.

## Öbür açıklar
AS-44, AS-42, AS-43, AS-15 (sınamalar (8), (12)), AS-18, AS-22 (etkin sınır 2c, §24.59 A5). Toplam açık 34.

## Kod
KOD_LISTESI.md. Diskte: özet\3aralik, özet\acilis_A0B0, özet\T2_istila_v2, özet\acilis_T2, özet\inceleme_A0B0. T2 sonuçları sonuclar_C\T2_A0B0\T2\.
