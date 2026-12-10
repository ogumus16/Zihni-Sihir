# Ö6 Deney Tasarımı, cilt 2: güncel bölümler (§24.39 ve sonrası)

**Başlangıç:** 1 Aralık 2026, 07:30.

**Cilt düzeni.** Deney günlüğü iki dosyadır:
- **Cilt 1 (arşiv):** `o6_deney_tasarimi.md`, proje bilgisinin kökünde. §1–§24.38 ve Kaynaklar. Değiştirilmez. Son özeti `d82151392b5218b3`. Ön kayıt öncesi bütün kararlar, red team turları (1–16), sınıflama ölçütü (§24.37, kilitli) ve uzun koşu çıktıları açılmadan yazılan kurallar (§24.38) oradadır.
- **Cilt 2 (bu dosya):** §24.39'dan başlar. Yeni bölümler yalnızca buraya yazılır. Bölüm numaraları cilt 1'den kesintisiz sürer. Cilt 1'e atıflar bölüm numarasıyla yapılır (ör. §24.37 G).

**Gerekçe.** Cilt 1 ~320 KB'a ulaştı. Proje aracı bu boyuttaki bir dosyayı oturumlar arasında güvenle yeniden yazamıyor; tek dosyada büyümesi yükleme, taşıma ve çift kopya hatalarına yol açtı (1 Aralık 07:00–07:20). Cilt 1'in içeriği değişmedi; yalnızca dondu.

**Cilt 1'in son durumu (§24.38'den; ayrıntı orada):**
- AS-28 kodu kilitli: `kod/ortam_E/o6_onkosul.py` sürüm 1 `e1a44d6fb09a7e41`. Birincil biçim 'ilke'/'golet'.
- Red team bekleyen taslaklar: c kuralı (B; c ≈ 8,59), A1/κ_h kalibrasyon kuralı (C; κ_h = λ/sensor_sd², iki havuzlu üretim–yıkım), AS-39 zinciri (D; A0B0 → A0B1 → A1B1). Red team soruları R17-1…R17-5.
- Sıra (§24.37 G, §24.38 E): red team (taslaklar + sürüm 11 tasarımı + Ek 2 (d) üreme bölümü denetimi) → veriye kör Gemini 7 → sürüm 11 ve aşama C sürüm 7 kodu → ΔF zinciri → koşul seçimi.

---

### 24.39 Red team 17: §24.38 B–D taslakları, sürüm 11 tasarımı ve üreme bölümünün D denetimi (1 Aralık 2026, 07:35–07:43; uzun koşu çıktıları açılmadan; oturum kullanıcı isteğiyle duraklatıldı)

**Bilgi durumu.** Bu oturum §24.35–§24.38'i, dayanak ağını (D-001) ve kodu (o6_jax_e.py sürüm 10 `feddeaec49eec69c`, o6_degerC.py sürüm 6 `3e72c2be3898b961`) okudu. Uzun koşu çıktılarına bakılmadı. Sayısal denetim betiği: `kod/ortam_E/rt17_kontrol.py` (`a864eea7f4f39460`; yalnızca formül ve canlısız iki havuz benzetimi; veri okumaz).

#### A. B: c kuralı

- **R17-1 (yanıt; Önemli):** Nötr yürüyüş ölçeği (mut_sd·√K) soy boyunca mutasyon birikimi için doğru (ebeveyn yaşı ölçüsü demografik kuşak süresini verir; bkz. E). Ama taslaktaki "yönlü üst sınır ~112" üst sınır değil: N ≈ 500 klonal nüfusta en iyi mutantın kuşak başına ilerlemesi ~mut_sd·√(2 ln N) ≈ 0,18, K kuşakta ~390. c'nin anlamı açıkça yazılmalı: "tek bir gende ~2000 kuşak boyunca tutarlı yönlü seçilim olmadan erişilebilir ölçek".
- **R17-2 (yanıt; Küçük):** Adaylar (θ ± σε) da kutuya izdüşürülür. ES o zaman E_ε[f(clip(θ+σε))] amacını eniyiler; iç koordinatlarda yanlılık yok, sınırdaki koordinatta dışarı gradyan küçülür ama izdüşüm zaten engeller; σ → 0,05 ile azalır. Kırpma uygun; tanh yeniden parametrelemesi gereksiz.
- **R17-6 (yeni; Önemli):** Sınıf 2 parametre şerhi pilot sonrası duyarlılık istiyor; A0B0 (sınırsız) karşı uç ama c'nin kendisine duyarlılık yok. Öneri, veriden önce: bir λ'da en iyi bellekli ya da özgün bellekli genomda |θ| ≥ 0,99c olan gen varsa o λ'da ΔF ayrıca 2c ile ölçülür; ΔF ya da seçim değişirse "c'ye duyarlı" raporlanır (tetik başına ~2,5 saat).
- **R17-7 (yeni; Önemli):** §24.10 E'ye göre koşu uzunluğu en yavaş koşulun kuşağından hesaplanır (ilk iki λ'da 1074 → 1,1 M → c 8,94). ΔF zinciri ön kayıttan önce koşulacağı için c'yi ön kayıt uzunluğuna bağlamak döngü yaratır. Öneri: c, adım_evrim = 10⁶ ile şimdi dondurulur (8,59); √K bağımlılığı zayıf.
- **R17-8 (Küçük):** z = 3 ve sd'lerin doğrusal toplanması (karesel toplam 7,25) gelenek seçimleri; ikisi de sınırı genişletir ((ii) için ihtiyatlı yön). Kayıtta yazılsın.
- **R17-9 (Küçük):** kuşak_min = 447 tek tohum, tek λ, klon rekabeti (pilot verisi; şerh gereği açık yazılı). Veri dışı alternatif K = 1000 (§24.10 E) → 6,24. 447 korunabilir (daha geniş sınır).
- **R17-10 (Önemli, ucuz):** Formülün nüfus düzeyinde ampirik denetimi: Kademe 1'in nötr geni 1 M adımda (~1870 kuşak) E|nötr| ≈ 0,05·√1870·√(2/π) ≈ 1,7 olmalı. Kademe 1 verisi 1b sonucu değil, körlüğü bozmaz. c kilitlenmeden önce bakılsın; 2 kattan büyük sapma kuralı geçersiz kılar.
- **R17-11 (Küçük):** Wl her adım ±5'te kırpıldığı için W_in'de etkin sınır 5; 5 < |W_in| ≤ c düz bölge. AS-22 ile yazılsın.
- **R17-12 (Önemli):** Sınır içinde doğrusal bölge EMA'sı düşük λ'da etkisiz (g = 0,01 ile W·g ≤ 0,086); işe yarayan bellek tanh'ı doyuran "olay" belleği (g ≥ 0,2; iki birimin farkıyla ~2c ≈ 17 logit). Izgara kanal 6 için de yeniden kurulmalı (taslak yalnızca kanal 1'i yazıyor). Öneri: iki kanalda g ∈ {1; 0,2; 0,04; 0,01} × W ∈ {2, 4, c}.

#### B. C: A1/κ_h kalibrasyon kuralı

- **R17-13 (yeni; Kritik):** Şablon κ_h'yi tek biçimde belirlemiyor. İki parametresiz türetim var: (a) κ_h = λ/sd² (taslak; iç durum algı aygıtının parçası), (b) κ_h = 1/sd² = 100 sabit (iç durum alım gibi hücre düzeneğinin parçası; λ'dan bağımsız). İkisi de "λ = 1'de, kaynakta, göreli gürültü dış duyununkine eşit" cümlesini sağlar. Mevcut tanımlar (b)'ye yakın: G-4 (eksen alıma dokunmaz, κ_u sabit), CAN-01 (λ = ölçüm aygıtının hassasiyeti), §24.37 A1'in kendi "1 değil" gerekçesi (h bir duyu değil). Seçim ilk iki λ'nın ΔF'si görüldükten sonra ve düşük λ'da ΔF'yi çok farklı etkileyecek biçimde yapılıyor: araştırmacı serbestlik derecesi. §24.37 B "belirsiz durum" usulü: iki biçim gerekçeleriyle veriye kör Gemini 7'ye; hakem seçemezse ikisi veriden önce kaydedilir (biri birincil, biri sağlamlık; zincire bir halka).
- **R17-14 (R17-3'ün yanıtı; Kritik):** (a)'da iç durum seyrek algı olaylarını kaydedemiyor. Tam sürüşte (tanh = 1) bir adımda en az bir molekül üretilme olasılığı 1 − exp(−κ_h·τ):

| λ | τ = 0,5 | τ = 0,05 | P(h = 0), durağan, \|tanh\| = 1 |
|---|---|---|---|
| 1/1024 | 0,048 | 0,005 | 0,91 |
| 1/256 | 0,18 | 0,019 | 0,68 |
| 1/64 | 0,54 | 0,075 | 0,21 |
| 1/16 | 0,96 | 0,27 | 0,002 |
| 1/4 | 1,00 | 0,71 | 0 |
| 1 | 1,00 | 0,99 | 0 |

  Yavaş birim (bellek birimi) 1/16'ya kadar tek olayı çoğunlukla kaçırır; 1/1024'te bir molekül h'yi 10,2 birim sıçratır. Benzetim formülü doğruladı (durağan ortalama ve sd, τ'dan bağımsız). Sonuç: (a)'da ızgaranın alt yarısında belleğin **kapasitesi**, bilginin değerinden bağımsız olarak çöker. E3 kuralı bu bölgeyi seçer ve Ö17'nin (d) dalı (E3'te evrimleşen M_zaman ≈ 0) yapı gereği tutar: çürütme gücü kaybolur. R17-3'teki "Ö17'yi önceden belirlemez" değerlendirmesi eğilim testi için doğru, (d) dalı için yanlış. (b)'de sorun yok (κ_h = 100; τ = 0,05'te 0,993).
- **R17-15 (Önemli):** (a) seçilirse λ ekseni "algısal sayım ölçeği" olmaktan çıkıp "hücrenin genel molekül bütçesi" olur; o zaman κ_u'nun sabitliği G-4 ile çelişir. Bu bir idealleştirme düzeltmesi değil, eksenin yeniden tanımıdır (§24.24, §24.26 gerekçesi).
- **R17-4 (yanıt):** Stok eşlemesi (|h| = 1 ↔ κ_h molekül; yavaş birim = düşük devirli kararlı stok) çarpan istemiyor; kabul. Sorun ölçekleme seçiminde (R17-13).
- **R17-5 (yanıt):** Wl, wp, bst için 'kopya'; sayım ölçeği olmayan duruma gürültü 4(c). Kabul. 1b'de wp ve B modülü davranışa girmiyor (kB = 0).
- **R17-16 (Önemli; belirtim):** Binom yıkımı tamsayı ister; say() > 30'da sürekli değer döndürüyor. Kural: a > 30'da Gauss (ortalama aτ, var aτ(1−τ), [0, a]'ya kırpılır); sürekli a ≤ 30'a inince olasılıklı yuvarlama (beklenen değer korunur).
- **R17-17 (Önemli; AS-15 ağırlaşır):** A1 adım başına M×H×2 ek say() çağrısı getirir; float32 kuyruk aykırı değeri (80 sayım) h'ye 80/κ_h ekler ((a) 1/1024'te ~820). say() düzeltmesi (son anlamlı terimde kırpma) ayrı bayrakla; bütün yeni halkalarda açık, yalnızca sürüm 10 birebir sınamasında kapalı (Sınıf 1, sayısal yaklaşım).
- **R17-18 (Küçük):** 'paylas'ta yavruya 2B anlık yeniden büyüme yaklaşımı (enerji miktar olarak yarılanır, h derişim olarak korunur). (a)'da 1/1024'te yavru h ∈ {0; 20,5}. Yazılsın.
- **R17-19 (Küçük):** Hız: ek örneklemeler; sürüm 11'de ölçülmeli, aşama C bütçesi buna göre.

#### C. D: AS-39 zinciri

- **R17-20 (Önemli):** Zincirin temizliği birebirlik sınamalarına bağlı: (i) sürüm 11, A1 kapalı ve yavru_durum None iken sürüm 10 ile birebir (aynı rastgele sayı akışı; yeni çekilişler yeni fold_in sabitleriyle); (ii) aşama C sürüm 7, c = ∞ ve eski ızgarayla sürüm 6 ile birebir.
- **R17-21 (Önemli; AS-27):** Halka farkının gürültü tabanı yok; ES rastlantısı etkene atfedilebilir. Öneri: üç halkada aynı ES, seçim ve bağımsız tohumlar; A1B1 iki λ'da (1/256, L3) farklı ES tohumlarıyla bir kez daha (~5 saat); fark tabanın içindeyse "ayırt edilemedi".
- **R17-22 (Önemli):** Evrim düzeyinde "değişen tek etkenin eski biçimi" B için anlamsız (B evrim motoruna dokunmaz). Yeniden yazım: B farkı → A0B0'ın seçip A1B1'in seçmediği λ'larda birincil motorla ek evrim; A farkı → A0B1'in seçtiği λ'larda A0 motoruyla (sürüm 11, iç gürültü kapalı, 'kopya'). İkinci biçim beş koşulun tamamında koşulmadıkça betimseldir; Ö17 sınaması birincil biçimde.
- **R17-23 (Küçük):** Önce B sırası kabul (A'nın etkisi birincil ölçüm koşulunda). R17-13'te iki biçim kaydedilirse zincire A1bB1 halkası (+~17,5 saat).
- **R17-24 (Küçük):** Rekabette tek etken planı kabul. 1b rekabetinde Wl/wp aktarımı etkisiz (eta = 0, kB = 0, mut_sd = 0); fark h ve tek adımlık geçmişten. KAR-06 kararını birincil biçim ('paylas'/'kopya') verir; None biçimi raporlanır (AS-39'daki "hangisinin karar verdiği yazılı değil" boşluğu).

#### D. Üreme bölümünün D denetimi (Ek 2 (d); sürüm 10, `step`, üreme ve bölünme benzetimi)

| Durum | Sürüm 10 yavru / ebeveyn / benzetim | Değerlendirme | Sürüm 11 önerisi |
|---|---|---|---|
| E | (E−body)/2 iki tarafa; benzetimde ayrılan kaydedilir | Miktar paylaştırılır; tuz korunur | Değişmez |
| G | Yavru G_p + N(0, mut_sd); ebeveyn aynı | D dışı (genom). Asimetrik mutasyon soy başına birikimi doğru sayar | Değişmez |
| Wl | Yavru W_in(Gc) / korunur / korunur | D-Wl, Sınıf 1 | Wl_p + (W_in(Gc) − W_in(G_p)), ±5 |
| h | 0 / korunur / korunur | D-h, Sınıf 3 | A1: havuzlar Bin(n, ½) → 2B; A1 yok: kopya |
| wp, pe_f, pe_s | 0 / korunur | Öğrenilen durum (B modülü): wp ile Sınıf 1. 1b'de etkisiz | Kopya |
| pred_prev, z_prev | 0 / korunur | Tek adımlık geçmiş; 1b'de etkisiz | Kopya |
| dE_prev, gp | 0 / korunur | Tek adımlık geçmiş; **taslak tutarsız** (z_prev, pred_prev kopyalanıyor, bunlar 0). Yavru o adımda ebeveynin parçasıydı. 1b'de etkisi yavrunun ilk adımındaki dEin (R17-25) | Kopya (simetri) |
| asleep, wake_t | Uyanık / korunur | Kazanç yalnızca uyanıkken; e_rep yalnızca uyanık adımda aşılır; istisna nmax doluyken bekleyen bölünme | Değişmez; sınama ile kanıtlansın |
| bst | Kopya / korunur | Sürüm 2 kararı, D ile uyumlu | Değişmez |
| head | Rastgele / korunur | Fiziksel yön, öğrenilen durum değil (AS-18 kanalı) | Değişmez; yazılsın |
| pos | Ebeveyninki | — | Değişmez |
| age | 0 / sürer | D dışı. rep_age_w = ebeveynin doğumdan beri yaşı = demografik kuşak süresi (§24.35 Ek 1'deki "kuşak" bu; bölünmeler arası süre değil). c için doğru ölçü (soy boyunca mutasyon adımı). max_age ekolojide bağlayıcı değil | Değişmez; yazılsın |
| S koşulu | G ve Wl karıştırılıyor, h ve öbürleri değil; yavrunun genomu rastgele bireyden, durumu ebeveynden | 'kopya'nın Wl formülü S'de iki bireyi karıştırır | yavru_durum ≠ None ve cond = 'S' → hata |
| Yeni durumlar (a, b) | — | setd listesinde yoksa ölü bireyin bayat değeri yavruya geçer | Kişi başına bütün anahtarların yazıldığını sınayan test |

- **R17-25 (Küçük):** dE_prev ve gp sınıflaması: pe_f, pe_s wp ile Sınıf 1 (27 Kasım belirtimi öğrenilen durumu kapsar); pred_prev, z_prev, dE_prev, gp önceki belirtimde yoktu → D-h gibi Sınıf 3. Hepsinin 1b etkisi en çok bir adım.

#### E. Sürüm 11 tasarımı (güncel taslak; kod değil)

- Parametreler: `yavru_durum` ∈ {None, 'kopya', 'paylas'} ('paylas' iç gürültü ister); `ic_gurultu` ∈ {None, 'lam' (κ_h = λ/sd²), 'sabit' (κ_h = 1/sd²)} (iki biçim de kodlanır, karar R17-13'e göre); `say_duzelt` (bool).
- Durum: ic_gurultu açıkken a, b havuzları (M×H); h = (a − b)/κ_h. Ablasyon a = b = 0. Uyku iç durumu etkilemez.
- Aktarım kuralları: D tablosundaki son sütun. Benzetim: 'paylas'ta ebeveyne 2(n − B); 'kopya'da değişmez.
- Sınamalar: (1) bayraklar kapalı → sürüm 10 ile birebir (standart sınama ve 2000 adımlık ekoloji, bütün durumlar); (2) kişi başına anahtar bütünlüğü; (3) 'kopya'da yavru = ebeveyn (listelenenler), enerji ve tuz korunumu; (4) eta > 0 ile öğrenilmiş Δ yavruya geçer, mutasyon eklenir, ±5; (5) A1 durağan ortalama/varyans Poisson, iki κ biçimi, E[h'] deterministik güncellemeye eşit; (6) 'paylas': E[yavru h] = ebeveyn h, var = n/κ_h²; (7) benzetimde 'paylas' gürültüsü ebeveynde; (8) say_duzelt dağılımı değiştirmez, k ≤ son anlamlı terim; (9) S + yavru_durum → hata; (10) bölünme anında uyuyan birey yok (nmax dolu değilken); (11) hız.
- Aşama C sürüm 7: c, aday ve θ izdüşümü, iki kanallı yeni el ızgarası, sınırdaki gen oranı, R17-6 tetiği, c = ∞ + eski ızgarayla sürüm 6 birebir.

#### F. Kullanıcı kararı bekleyenler (veriden önce)

1. A1 biçimi (R17-13, R17-14): (a) mı (b) mi, yoksa iki biçim Gemini 7'ye mi? Öneri: Gemini 7'ye tarafsız çerçeveyle; benim eğilimim (b) (G-4 ile tutarlı, (d) dalının çürütme gücünü korur).
2. c'nin 10⁶ ile dondurulması (R17-7), R17-6 tetiği, R17-10 nötr gen denetimi.
3. Tek adımlık geçmişin kopyalanması (D tablosu, R17-25).
4. AS-39'un yeniden yazımı (R17-21, R17-22).

#### G. Durum

Taslaklar red team'den geçti; B ve D küçük düzeltmelerle uygulanabilir, C (A1) R17-13 çözülmeden kilitlenemez. Aşama kapısı değişmedi: AS-13, AS-20, AS-25, AS-32 açık. Sıradaki: F'deki kararlar → Gemini 7 paketi (veriye kör; R17-13 sorusu dahil) → sürüm 11 ve aşama C sürüm 7 kodu. Dayanak ağı notu: N-006.
