# Çalıştırma planı: uzun koşu bittikten sonra (26 Kasım 2026; Adım 6 eklendi 27 Kasım; Adım 7 eklendi 28 Kasım; Adım 7A eklendi 3 Aralık 2026, R18-4)

Sırayla çalıştır; her adımın çıktısını paylaş, bir sonrakine o zaman geç. Adım 0–6 WSL'de, `o6_uzun.py`'nin bulunduğu çalışma klasöründe; Adım 7 Colab'da; Adım 7A Windows'taki YZ_Deney klasöründe (ekran kartı gerekmez). Uzun sürenleri tmux içinde başlat (`tmux new -s plan`; ayrılmak için Ctrl+B sonra D; geri dönmek için `tmux attach -t plan`).

Ekran kartı ayarı `.bashrc`'de olmalı; değilse her oturumda bir kez:

```bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false
```

Adım 0–6 yeni deneyin sonuç verisini üretmiyor ya da açmıyor. Adım 5 yalnızca zaten yayımlanmış Kademe 1 verisini kullanıyor. Adım 6 ve 7 yalnızca ortamın fiziğini ve stratejilerin değerini ölçüyor (evrim yok). Adım 7A, Adım 7'nin kapalı tutulan çıktılarını açar.

Adım 0–7 tamamlandı (Adım 7: aşama C uzun koşusu bitti; çıktılar açılmadı).

---

## Not: uzun koşu planlandığı gibi 9 milyona kadar sürüyor (karar 27 Kasım 00:25)

Koşuya dokunma; bittiğinde Adım 0'dan başla. Önce ekteki düzeltilmiş `o6_uzun_analiz.py`'yi çalışma klasörüne koy. Sıcaklık 90 °C'yi sürekli aşarsa: Ctrl+C ile durdur, sonra aynı komutu `--adim <son kayıt satırındaki adım>` ile yeniden çalıştır (koşu sürmez, sonuç dosyalarını yazar) ve durumu bildir.

## Adım 0: Uzun koşunun bittiğini doğrula

```bash
tail -n 3 uzun.log
ls uzun/uzun_0_*.json | wc -l
```

**Beklenen:** son satırda `bitti 0_1-10`; dosya sayısı 10.
**Paylaş:** iki komutun çıktısı.

## Adım 1: Uzun koşu analizi (keşif)

```bash
python o6_uzun_analiz.py --klasor uzun
```

**Ne yapıyor:** Her tohumun son ışık payını, ışıkla üretime geçişi (ışık payı > 0,5) ve aynı gün evresindeki nüfus eğilimini çıkarıyor. Önceden yazılan beklentiyle (en çok 1/10 geçiş) karşılaştırıyor.
**Süre:** birkaç saniye.
**Paylaş:** ekran çıktısı ve `uzun_analiz.json`.

## Adım 2: Yeni dosyaları kur ve doğrula

Paketteki `kod/ortam_E/` klasöründeki dosyaları çalışma klasörüne kopyala (o6_kademe1.py zaten sende var ve aynı; üzerine yazılsa da sorun olmaz) (Windows'tan: `cp /mnt/c/Users/<kullanıcı>/Downloads/<dosya> .`). Sonra:

```bash
sha256sum o6_jax_e.py test_o6_e.py o6_hiz_e.py o6_k1_guc.py o6_uzun_analiz.py o6_bilgi.py test_o6_bilgi.py
```

**Beklenen:** ilk 16 karakter `KOD_LISTESI.md` ile aynı.
**Paylaş:** çıktı.

## Adım 3: Modül sınamaları (ekran kartında)

```bash
python test_o6_e.py 2>&1 | tee test_gpu.log | tail -n 25
python test_o6_bilgi.py 2>&1 | tee test_bilgi_gpu.log | tail -n 15
```

**Beklenen:** `62/62 sınama geçti` ve `13/13 sınama geçti`. Ekran kartında küçük sayısal farklar olabilir; bir sınama kalırsa satırını paylaş, kendi başına düzeltme yapma.
**Süre:** 5–15 dakika.
**Paylaş:** son satırlar.

## Adım 4: Hız ölçümü

```bash
python o6_hiz_e.py 2>&1 | tee hiz.log
```

**Ne yapıyor:** 1b'nin göletinde (128 × 128 × 8) farklı toplu boyutlarda evrimli koşu hızını, evrim stratejisi için aday değerlendirme hızını ve Kademe 1-R göletinin hızını ölçüyor. Tohum sayısı, koşu uzunluğu ve en iyilemenin dizüstünde mi bulutta mı yapılacağı buna göre belirlenecek.
**Süre:** 10–30 dakika. NitroSense'te sıcaklığa göz at; 90 °C'yi sürekli aşarsa durdur (Ctrl+C) ve bildir.
**Dikkat:** Bir toplu boyutta "hata" yazarsa (bellek yetmezliği) betik o bölümü bırakıp devam eder; bu normal ve sınırı gösteriyor.
**Paylaş:** `hiz.log` ve `hiz_e.json`.

## Adım 5: Kademe 1 ham bellek verisi ve güç hesabı

```bash
python o6_k1_guc.py --klasor analiz_girdi
```

`analiz_girdi`, Kademe 1 analizinin girdi klasörü (90 sonuç dosyası). Başka bir yerdeyse yolunu yaz.
**Ne yapıyor:** Koşu başına M_bellek ve M_plast değerlerini `k1_ham_M.csv`'ye yazıyor. 0 koşulunun gerçek dağılımını yeniden örnekleyerek 1b'nin eğilim testinin gücünü hesaplıyor.
**Süre:** 1–3 dakika.
**Paylaş:** ekran çıktısı, `k1_guc.json` ve `k1_ham_M.csv`.

## Adım 6: Bilgi ölçümü, aşama A ve B (§24.18)

**Nerede:** Ekran kartı gerekmiyor. Claude bunu bulut çalışma alanında (işlemci) çalıştırabilir; dizüstüyü beklemez. Dizüstünde çalıştırılacaksa uzun koşu bittikten sonra çalıştır, eşzamanlı değil.

```bash
python o6_bilgi.py --asama A 2>&1 | tee bilgi_A.log
# A'nın seçtiği ayarla (ekranda "Seçilen ayar"):
python o6_bilgi.py --asama B --c_decay <seçilen> --src_R <seçilen> 2>&1 | tee bilgi_B.log
```

**Ne yapıyor:** A, 8 aday ayarda durağan kaynakla geçmişin bilgi değerini ölçüp §24.10 kuralıyla ayarı seçiyor. B, seçilen ayarda kaynak hızını tarıyor ve E3 hızını §24.7 kuralıyla öneriyor.
**Önce:** B'deki E1/E2 seçim kuralı (§24.18) onaylanmalı. B sonucundan sonra RT-8 kararı (E3'e hızla ulaşılamazsa ne yapılacağı) verilecek.
**Süre:** A ~15 dk, B en çok ~1 saat (işlemci).
**Paylaş:** loglar ve `bilgi_A.json`, `bilgi_B.json`.

## Adım 7: Belleğin uyum değeri ΔF(λ), aşama C (§24.27–§24.28; Colab L4)

**Önce:** beşinci Gemini incelemesi işlendi (§24.34; engel yok). İlk koşu durduruldu (§24.30); ölçü ve algı §24.31–§24.32'de değişti.
**Dosyalar:** Drive'da `YZDeney/kod` klasörüne `o6_degerC.py` (sürüm 6), `test_o6_degerC.py`, `o6_jax_e.py` (sürüm 10) ve `o6_kademe1.py`; `YZDeney/defterler` klasörüne `o6_colab_C.ipynb`.
**Çalıştırma:** Defteri Colab'da aç, çalışma zamanını L4 GPU yap, hücreleri sırayla çalıştır: Drive bağlama → GPU denetimi → kod özetleri (hepsi TAMAM olmalı) → sınamalar (41/41) → hız ölçümü (dört toplu boyutu; en hızlısını önerir) → ana koşu (hücredeki TOPLU'yu önerilen değere ayarla) → özet.
**Kopma olursa:** defteri yeniden aç ve hücreleri baştan çalıştır; biten işler atlanır.
**Bellek yetmezse:** ana koşu hücresinde TOPLU'yu küçült (sonuç değişmez).
**Süre:** tahmini ~14 saat (~33 birim; L4, toplu 32). **Çıktı klasörü:** YZDeney/sonuclar/es_v3 (eski es ve es_v2 klasörleri kullanılmaz).
**Ne yapıyor:** Evrim yok. Her λ için bellekli ve belleksiz en iyi stratejiyi arar (elle yazılmış ızgara + evrim stratejisi), ΔF ve ΔF_özgün'ü 12 bağımsız tohumda ölçer, her λ'da iki stratejiyi yarıştırır (artı kendisiyle denetim). Sonuç koşul seçimine girer (§24.26).
**Durum (3 Aralık 2026):** koşu bitti. **Özet hücresinin çıktısı, kosu.log ve klasördeki JSON'lar sonuç verisidir; Adım 7A'ya kadar açılmaz.**

## Adım 7A: Uzun koşu ve L3 çıktılarının açılması (R18-4; 3 Aralık 2026 yazıldı, çıktılar açılmadan)

**Ön koşullar (hepsi sağlandı, 3 Aralık 2026 akşamı; §24.42):** §24.40 kilitleri; c'nin kilidi (R17-10 geçti); o6_onkosul.py sürüm 2 kilitli (§24.41); AS-15 kararı (A0B0' halkası) ve sürüm 11'in birincil yavru_durum kaydı. Açılış ayrı bir çalışma oturumunda yapılır.

**Bu çıktılar ne?** es_v3'teki her şey **A0B0**'dır: sürüm 10 motoru, gürültüsüz h, sınırsız ES, eski el ızgarası. AS-39 zincirinde **sağlamlık halkasıdır**.
- L3 (λ = 4) rekabet ön koşulunun bugünkü sonucu **KAR-06 kararını vermez**. Kararı birincil biçim (A1B1, sürüm 11) verir (R17-24; §24.40 C). Bugünkü sonuç "A0B0 sağlamlık" diye raporlanır; geçmesi ya da geçmemesi evrime geçişi ne açar ne kapatır.
- df_lam*.json'lardan yapılabilecek koşul seçimi (E3, L1, L2) yalnızca ön bilgidir (§24.37 G). Birincil seçim A1B1'den yapılır.
- Dosyalar koşul künyesi taşımıyor (AS-42). Bu klasörün A0B0 olduğu, klasör adı ve calistirma_bilgisi.json'daki kod özetleriyle belgelenir.

**Dosyalar ve yerler.**
- Kaynak: Google Drive `MyDrive/YZDeney/sonuclar/es_v3/`. İçinde `calistirma_bilgisi.json`, `kosu.log`, `el_lam*.json`, `es_lam*_*.json`, `df_lam*.json`, `rekabet_lam*.json`. Dosya adlarında λ `f'lam{λ:g}'` biçimindedir; L3 = `rekabet_lam4.json`.
- Kod: `YZ_Deney\özet\3aralik\` içindeki o6_onkosul.py sürüm 2 `15c9961d3ddf5dd1`, test_o6_onkosul.py `aa291dff4c50fdae`, o6_onkosul_v1.py `e1a44d6fb09a7e41`. `1aralik_calisma2` ve `Gemini kontrolleri\gemini_paketi_7`'deki sürüm 1 kopyaları kullanılmaz.
- Girdi kopyası: es_v3 klasörünün tamamı, açılmadan, olduğu gibi `YZ_Deney\sonuclar_C\es_v3_A0B0\`'a indirilir (Drive'dan "İndir"; zip ise oraya açılır).
- Çıktı: `YZ_Deney\özet\acilis_A0B0\` (yeni klasör). Proje bilgisine giden kayıt: günlük bölümü (gunluk/24_NN.md) ve dayanak notu.

**Sıra (Claude, bilgisayar bağlıyken device_bash ile; elle yapılacaksa WSL'de `cd /mnt/c/Users/<kullanıcı>/Documents/YZ_Deney` ile aynı komutlar):**

1. Kodu doğrula ve sınamaları koş. Veri açılmaz.

   ```bash
   cd ~/mnt/YZ_Deney/özet/3aralik
   sha256sum o6_onkosul.py test_o6_onkosul.py o6_onkosul_v1.py | cut -c1-16
   python3 -B test_o6_onkosul.py 2>&1 | tail -n 3
   ```

   **Beklenen:** üç özet yukarıdaki gibi; `18/18`. Tutmazsa dur.

2. Girdinin A0B0 olduğunu doğrula. Yalnızca künye okunur; kosu.log ve sonuç JSON'ları açılmaz.

   ```bash
   cd ~/mnt/YZ_Deney/sonuclar_C/es_v3_A0B0
   ls
   python3 -B -c "import json; d=json.load(open('calistirma_bilgisi.json')); print(d['kod'], d['lambdalar'], d['kucuk'])"
   ```

   **Beklenen:** o6_degerC.py `3e72c2be3898b961`, o6_jax_e.py `feddeaec49eec69c`, o6_kademe1.py `1cbec5d3da7f0aa3`; 7 λ; `kucuk` False. `rekabet_lam4.json` var. Tutmazsa dur.
   Ardından bütün dosyaların SHA-256 özetleri `özet\acilis_A0B0\GIRDI_OZETLERI.txt`'ye yazılır (`sha256sum * > ...`).

3. L3 rekabet ön koşulu (KAR-06 kuralı; sağlamlık).

   ```bash
   mkdir -p ~/mnt/YZ_Deney/özet/acilis_A0B0
   cd ~/mnt/YZ_Deney/özet/3aralik
   python3 -B o6_onkosul.py ../../sonuclar_C/es_v3_A0B0/rekabet_lam4.json \
       --cikti ../acilis_A0B0/onkosul_L3_A0B0.json 2>&1 | tee ../acilis_A0B0/onkosul_L3_A0B0.txt
   ```

   `--n0` verilmez (varsayılan 100 = N_KLON; R18-2: karar n0'dan bağımsız). Birincil biçim 'ilke'/'golet'; eski kural (R16-3) ve öbür üç biçim de raporlanır.

4. Öbür çıktılar (betimsel). df_lam*.json'lar defterin özet hücresindeki alanlarla tablolanır (ΔF, GA90, ΔF_özgün, M_zaman, M_zamanE, yaşanabilirlik, bellekli kaynak). §24.26 seçim kuralı A0B0'a uygulanır ve "ön bilgi" etiketiyle yazılır. Öbür λ'ların rekabet dosyaları yalnızca betimseldir; ön koşul kuralı yalnızca L3'e uygulanır. kosu.log en sonda okunur.

5. Kayıt: 24_NN.md'ye sonuçlar, girdi ve çıktı özetleri; 02 güncellenir; dayanak notu (KAR-06, OLC-12, OLC-15…17, KAR-01…05 ve AS-27, AS-32, AS-42 etkilenir).

**Bu adım ne yapmaz:** yeni koşu yapmaz, kod değiştirmez, kilitli bir kuralı sonuca göre uyarlamaz. Sonuçtan sonra hiçbir eşik, aralık ya da halka değiştirilemez; değişiklik ancak yeni kayıtla ve "veri sonrası" damgasıyla yapılabilir.

---

## Sonraki adımlar (betikler hazırlanınca eklenecek)

| Adım | İş | Nerede | Durum |
|---|---|---|---|
| 6 | Bilgi ölçümü (aşama A ve B; λ ekseni) | Bulut çalışma alanı (işlemci) | Tamamlandı (§24.20, §24.25) |
| 7 | Belleğin değeri (ΔF): elle yazılmış stratejiler, evrim stratejisi, rekabet doğrulaması | Colab L4 | Tamamlandı (A0B0); çıktılar kapalı |
| 7A | A0B0 ve L3 çıktılarının açılması | YZ_Deney (işlemci) | Ön koşullar sağlandı; ayrı oturumda |
| 7B | Sürüm 11 ve aşama C sürüm 7 kodu, birebirlik ön kapısı, zincir A0B0' → A0B1 → A1B1 (+ A1aB1, taban) | Colab L4 | Kod yazılacak |
| 8 | Kör yaşanabilirlik pilotu ve N'nin nüfus eşlemesi | Colab ya da dizüstü | Betik yazılacak |
| 9 | Kademe 1-R pilotu (berraklık ve hareket bedeli) | Colab ya da dizüstü | Betik yazılacak |

## Bilgisayar bakımı (bütün ekran kartı işleri bitince)

- Turbo Boost'u geri aç: işlemci en yüksek durumu yeniden %100.
- Windows Update duraklatması 5 Aralık'ta bitiyor; uzun koşu sürerken uzat.
- Temizlik ve termal macun yenileme: ertelendi, uzun koşular arasında yapılabilir.
