# Güncel durum (16 Aralık 2026, 08:42; saat araçtan)

En çok 3 KB; tarihçe yazılmaz. Belgeler: katalog_ortak.md, katalog_1b.md. Son denetim: D-017. Bekleyen not 1 (N-062).
Depo GitHub ogumus16/Zihni-Sihir (herkese açık; kullanıcı kararı); yedek YZ_Deney\yedek\<depo yolu>. Talimat sürüm 10 ayarlara yapıştırılmayı bekliyor (diff denetmende). 15 Şubat 2027 GTX hatırlatması.

## Neredeyiz
1b-bellek, aşama C'den sonra. Kilitli: A1 (b) κ_h = 100 birincil; c = 8,59; zincir A0B0 → A0B0' → A0B1 → A1B1 (+ A1aB1, taban); sürüm 11 birincilde 'paylas'.
A0B0 sağlamlık, L3 GEÇMEDİ; r–K (§24.45). T2 kilitli öngörüyle uyumlu (§24.54). Okuma kuralları veriden önce: T1 §24.83, T3 §24.85 A, A1 §24.78 A2, T2 × 'kopya' §24.71 K1.
J0'dan önceki kararlar ve kod §24.91: (a1) A1'in üreticisiyle + bir kez tekrar; a1_yolu A0B0, λ {1/1024, 4}; J3 baştan J0 başına; T1 λ değeri A1 ile aynı; senaryo A/B yol haritası; §24.89'a ekler. σ_ek / k_ek: (b) yolu, 1b zincirinden sonra (§24.88).
Kod hazır (koşu yok): ortam_J.py s3, tani_T1.py s5, colab_tani.py s5 (defter), o6_istila.py s4, acma_T2.py s3, tani_T3.py, okuma_T3.py, okuma_A1.py, kunye_ortak.py.

## Kart (§24.74–§24.76)
Varsayılan T4. (1) eşleşme isteyen → aynı kart, J0, paralellik, deterministik. (2) ayrı koşular → "çalıştırma ortamı farkı".

## Sıradaki adım
1. Denetmen oturumu önerilir (N-062: J0'dan önce kodun bağımsız denetimi; talimat 10 diff'i).
2. Drive `kod/tani/`: KOD_LISTESI özetleriyle (ortam_J.py, tani_T1.py, colab_tani.py yeni). Hücrelere X, J0AD, TUR yazılır.
3. Colab: J0 → J1–J2 her oturum → J3 (aynı gün, ≥ 24 s, ≥ 72 s; kesik) → A1 + a1_bagla + A1o → T1 (referans, gerekirse ayrım ve tekrar, okuma) → T3 `--hiz` (kestirim yeni bölüme, sonra koşu, T3o) → T2 × 'kopya' (`--hiz`, λ ve parça kararı yeni bölüme).
4. Zincir kaydının sonraki bölümleri (halka kodu, aşama C sürüm 7, K2 sınaması, J5 düzeni, süre, λ değeri dizgeden); §24.71 K3 sürüm 7 taslağına; sürüklenme sınaması, T-ön; A1B1 hız.
5. Tanıların açılması; Gemini 8 değerlendirmesi (§24.64 E1 m. 3).
6. Ölçüt tartışması (AS-25 + AS-32, AS-45, K4, R22-2, R24-2); Gemini 9 (+ §24.78 D, §24.82, §24.89, §24.91; önce yansılar).
7. KAR-07 (c) damgası; birebirlik ön kapısı; tablo_A0B0.py depoya; AS-43.

## Gündem (ana deneylerden sonra, ayrı oturumda)
"Sıfırdan yapay zekâya" ikinci doğrulama zinciri (D-017 Ek m. 2, Ek 2 m. 3); 1b'nin kilitli zincirini değiştirmez.

## Kritik açık sorunlar (aşama kapısı sağlanmıyor)
- AS-25: okuma kuralları ve kod hazır; kapanış koşular, okumalar, ölçüt tartışması + denetmen.
- AS-32: (c) dalı olasılığı yorum ağacında yazılı değil.

## Kullanıcıdan bekleyen
Talimat 10'u ayarlara yapıştırmak. RK-20 önlemi onaylı (başvuru sonucuna kadar; 18 Ocak 2027 hatırlatmasında depo görünürlüğü).

## Öbür açıklar
AS-20 sınırlılık. AS-45 (Önemli), AS-44, AS-42, AS-43, AS-35, AS-18, AS-22, AS-27. Toplam 32.
