# Beşinci bağımsız inceleme: ana koşudan önce son denetim (29 Kasım 2026)

Sen bağımsız bir hakemsin. Dördüncü incelemendeki bulgular (red team 14, o6_deney_tasarimi.md §24.32) işlendi: motor sürüm 10, aşama C sürüm 5. Ardından kendi denetimimiz (red team 15, §24.33) yapıldı: algı kanalları tek tek gözden geçirildi ve seçim kurallarının tanımsız durumları kapatıldı (aşama C sürüm 6).

Bu, aşama C'nin ana koşusundan (Colab L4, ~10–12 saat) önceki son inceleme. Amacımız, koşunun sonuçlarını yeniden geçersiz kılacak bir kusur kalıp kalmadığını bulmak. Onay değil, hata arıyoruz. Bir şeyi denetleyemediysen bunu açıkça söyle. İddialarını işlev ve satır adıyla göster.

## Son iki turdaki değişiklikler

- **R14-1:** Enerji değişimi algısı artık `(sayım(κ_E·gp) − sayım(κ_E·bedel)) / κ_E`; bedel = max(gp − dE_prev, 0). Yeri: `perceive`.
- **R14-2:** `goreli_kayip` kısıtlı değeri alttan 0'da kırpıyor.
- **R14-3:** `asama_df` içinde `yasanabilir` bayrağı.
- **R14-4:** El yazımı ızgarasında giriş kazancı 0,01.
- **R15-1:** `_df` tanımı: a > 0 ise goreli_kayip(a, b); a ≤ 0 ve b > 0 ise −∞; ikisi de ≤ 0 ise tanımsız. `_df_ga` −∞ değerleri sıralamaya katıyor ('nearest' yüzdelik). `ozgun_yasanabilir` bayrağı.
- Seçim kuralları: §24.26, §24.29 R10-2 ve §24.33'teki özet.

## Paket

| Dosya | Ne |
|---|---|
| o6_deney_tasarimi.md | Deney günlüğü; §24.24–§24.33 (güncel tasarım), §24.26 (Ö17 ve seçim kuralı) |
| o6_jax_e.py | Motor, sürüm 10 |
| o6_degerC.py | Aşama C, sürüm 6 |
| test_o6_e9.py | Sürüm 9–10 sınamaları (26/26; R14-1 sızıntı sınamaları sürüm 9'da kalıyor, sürüm 10'da geçiyor) |
| test_o6_degerC.py | Aşama C sınamaları (41/41) |
| o6_kademe1.py | Kilitli Kademe 1 tanımları |

## Sorular

Her soru için şunları yaz: bulgu, önem (kritik / önemli / küçük), varsa kodda yeri, önerin.

1. **R14-1 düzeltmesi:** Doğru mu? Bedel tahmini (gp − dE_prev) her durumda gerçek bedele eşit mi: ölüm adımı, bedelin enerjiyle kırpıldığı açlık durumu, uyku, uyanma bedeli, avlanma kazancı, yeni doğan, bölünme benzetimi? Ortalama algı gerçek enerji değişimine eşit mi?
2. **Kanal kanal denetim (§24.33 tablosu):** Tabloya katılıyor musun? Herhangi bir girdi kanalında, gürültünün biçimi ya da gürültüsüz bir bileşen nedeniyle derişim veya kaynağa uzaklık hakkında gerçekte olmayan bir bilgi kalıyor mu? Kanallar: organik, kimyasal, sıcaklık, ışık, enerji düzeyi, atık, enerji değişimi, ışık yönü, sabit. Ağın kendi iç durumu ve çıkışlarının geri beslemesi de dahil.
3. **Seçim kurallarının bütünlüğü:** Aşama C'nin çıktılarından (her λ için ΔF, ΔF_özgün, güven aralıkları, yaşanabilirlik bayrakları, rekabet sonuçları) koşulların seçimine giden kurallar her durumda tek ve belirli bir sonuç veriyor mu? Tanımsız, çelişkili ya da araştırmacının sonuca bakarak seçim yapabileceği bir boşluk görüyor musun? Kurallar: E3, L1, L2, L3, yaşanabilirlik, L3 rekabet ön koşulu (R10-10), ızgaranın aşağı uzatılması (R9-4).
4. **Bootstrap:** `_df_ga`'nın 'nearest' yüzdelikle ve −∞ değerlerle hesapladığı aralık, 12 tohumla E3 kuralı için uygun mu?
5. **Kalan riskler:** Koşu bu hâliyle başlatılırsa sonuçlarını geçersiz kılacak en olası kusur ne olur? Hiçbiri yoksa açıkça "engel görmüyorum" de.
6. **Sorulmayan ama önemli bulduğun her şey.**

## Yanıt biçimi

1. Önce en fazla 5 maddelik bir özet: en önemli bulgular, önem sırasına göre, ve koşunun başlatılıp başlatılamayacağı hakkında açık bir hüküm.
2. Sonra sorulara sırayla yanıt.
3. En sonda, sorulmayan bulgular.

Türkçe yanıt ver.
