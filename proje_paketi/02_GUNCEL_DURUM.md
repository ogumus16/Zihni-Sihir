# Güncel durum (23 Aralık 2026, 16:16'ten; saat araçtan)

En çok 3 KB; tarihçe yazılmaz. Belgeler: katalog_ortak.md, katalog_1b.md. Son denetim: D-024. Bekleyen not 2 (N-088, N-089).
Depo ogumus16/Zihni-Sihir (açık); yedek YZ_Deney\yedek\<depo yolu>. Talimat s12. 15 Şubat 2027 GTX hatırlatması.

## Neredeyiz
1b-bellek, aşama C'den sonra. Kilitli: A1 (b) κ_h = 100 birincil; c = 8,59; zincir A0B0 → A0B0' → A0B1 → A1B1 (+ A1aB1, taban); sürüm 11 birincilde 'paylas'.
A0B0 sağlamlık, L3 GEÇMEDİ; r–K (§24.45). T2 kilitli öngörüyle uyumlu (§24.54). Okuma kuralları veriden önce: T1 §24.83, T3 §24.85 A, A1 §24.78 A2, T2 × 'kopya' §24.71 K1. Çöken süreç: §24.102 A.
J tamam (§24.97): J0 `jax_0.11.1` (`2ec6eba3139a249d`), J4 GEÇTİ. Eski A1 (cuda13) betimsel. Tek CUDA eklentisi; taban A1c12, T1 ölçüldü ve referansla birebir, **okunmadı** (§24.103). T3 (§24.106) ölçüldü, **okunmadı**. ⛔ T2 × 'kopya' (§24.108) **geçersiz, açılmaz**: T4'te deterministik + toplu + üremeli yol yanlış (§24.116).
σ_ek / k_ek: (b) yolu, 1b zincirinden sonra.
Kod yalnızca depoda ve yedekte (§24.102 Ek), sürümleri KOD_LISTESI.md'de.

## Kart (§24.74–§24.76)
T4; (1) eşleşme → aynı kart, J0, paralellik, deterministik; (2) ayrı koşular → "çalıştırma ortamı farkı".

## Sıradaki adım
1. ⚑ §24.116 D: sürüm 12 = d + t mi; T2 × 'kopya' yeniden ölçülsün mü. Sonra sürüm 12 (kapsam §24.113 C, D-024 m. 5, "toplu = tek" sınaması; `kod/tani` sürüm 11 kalır). TOPLU 32 kesin, bölüm 2 (§24.111) tamam; birim sınırı 200. §24.116 ve N-089 kataloglara ve KOD_LISTESI'ne sürüm 12 ile işlenecek.
2. ▶ P1 (düzeltildi, §24.112 Ek) → üç Geçici Sohbet; iki oturum kodlar. P2 ölçüt kaydından sonra.
3. P1 kodlanınca P_iç'in donuk ağırlıkla hesabı, bir kez (D-024 Ek m. 6); aşama D'den önce M_zaman kararı.
4. T1 ve T3 kullanıcı ayrıca onaylayana kadar okunmaz (T1c, T3o).
5. Tanıların açılması; Gemini 8 (§24.64 E1 m. 3).
6. Ölçüt tartışması (AS-25 + AS-32, AS-45, K4, R22-2, R24-2); Gemini 9 (+ §24.78 D, §24.82, §24.89, §24.91; önce yansılar; Geçici Sohbet).
7. Zincirin ölçütten sonraki maddeleri (§24.111 H; sürüm 7, halka kodu, §24.71 K3; sürüklenme sınaması, T-ön; A1B1 hız; Senaryo A'nın kapısı X' t1_okuma.json). KAR-07 (c) damgası; birebirlik ön kapısı; tablo_A0B0.py depoya; AS-43.

## Usul planı (§24.101)
Faz 1 Faz 0'dan sonra. Duman sınaması yeni Opus'la (E). Plan D-023'te. Talimat s13'e Usul cümlesi (D-023 m. 8).

## Gündem (ana deneylerden sonra)
"Sıfırdan yapay zekâya" ikinci doğrulama zinciri (D-017 Ek m. 2, Ek 2 m. 3).

## Kritik açık sorunlar (aşama kapısı sağlanmıyor)
- AS-25: kapanış koşular, okumalar, ölçüt tartışması + denetmen.
- AS-32: (c) dalı olasılığı yorum ağacında yazılı değil.

## Kullanıcıdan bekleyen
RK-20: 18 Ocak 2027'de depo görünürlüğü.

## Öbür açıklar
AS-20 sınırlılık. AS-45 (Önemli), AS-44, AS-42, AS-43, AS-35, AS-18, AS-22, AS-27. Toplam 32.
