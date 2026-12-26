Izgara üzerinde yüzen canlıların simülasyonunda bir hareket kuralı değiştiriliyor. Ekteki ölçüte göre bu değişikliği sınıflandır.

**Eski kural (koşulardan önce yazılı; kod buna uyuyor).** Uyanık canlı her adım ya yuvarlanır (altı eksen yönünden birini rastgele seçer, o adım ilerlemez) ya da yönünde bir hücre ilerler. İlerleyeceği hücre göletin dışındaysa konumu sınırda kırpılır: canlı yerinde kalır, yönü değişmez, hareket bedelini öder.

**Yeni kural.** İlerleyeceği hücre göletin dışındaysa canlının yönü, öbür iki eksenin göletin içinde kalan yönlerinden eşit olasılıkla yeniden çekilir ve canlı aynı adımda o yönde bir hücre ilerler. Bedel olağan hareket bedelidir. Yeni bir sayısal parametre, duyu ya da karar çıkışı yoktur. Öbür kurallar aynıdır.

**Belge durumu.** Yeni kuralı ya da duvarda yön değişimini tanımlayan, önceden yazılmış bir proje kuralı yoktur. Dayanak olarak bazı bakterilerin yüzeye çarpınca yüzeye paralel yüzdüğünü bildiren yayınlar gösteriliyor.

Sorular: (1) Ölçütün sırasıyla (1 → 2 → 4 → 3) her sınıf için sağlanıyor / sağlanmıyor de, dayandığın cümleyi göster. (2) Tek sınıf ver ya da "belirlenemedi" de. (3) Kararını en çok hangi eksik bilgi değiştirirdi?

---

## Ek: ölçüt

#### A. Epistemik sınıflama

Koşullar şu sırayla uygulanır: **1 → 2 → 4 → 3**. İlk sağlanan koşul sınıfı belirler.

**Sınıf 1 — Uygulama hatası (doğrulama).** Değişiklik, model ya da simülasyon belgelerinde önceden yazılı bir matematiksel ya da kavramsal belirtimden sapan kodu, bir fiziksel korunum ihlalini ya da sayısal yaklaşımın amaçlanmayan bilgi sızıntısını giderir. (Zaman şerhi: C bölümü, Ek 1.)

**Sınıf 2 — Ölçüm aracı düzeltmesi.** Değişiklik evrim motorunun, canlının ve ortamın dinamiklerine hiç dokunmaz. Yalnızca gözlem, değerlendirme ya da standart sınama düzeneğindeki bir yapay etkiyi (artifact) ya da tutarsızlığı giderir.
- *Parametre şerhi:* Ölçüm aracı düzeltmesi yeni bir ayar parametresi getiriyorsa (ör. bir sınır c), bu parametre veriden bağımsız bir kuralla sabitlenir. İlgili ara sonuçlar görüldükten sonra ekleniyorsa duyarlılık analizi zorunludur.

**Sınıf 4 — Modele yeni yapı (Sınıf 3'ten önce elenir).** Değişiklik aşağıdakilerden en az birini yapar:
- (a) Kuramın kurallarına ya da canlının işlevsel kapasitelerine yeni bir bileşen ekler (yeni bir bellek türü, duyu ya da eylem kanalı, bedel ya da ödül mekanizması).
- (b) Ortama, sınanan öngörünün sorusundan bağımsız ikinci bir seçilim görevi ekler (deneysel yalıtımın ihlali).
- (c) Kuramdan, fiziksel sabitlerden ya da veriden bağımsız bir kalibrasyon kuralından türetilemeyen yeni bir serbest parametre getirir.

**Sınıf 3 — İdealleştirme düzeltmesi (pozitif koşul; artık sınıf değil).** 1, 2 ve 4'ü sağlamayan değişiklik, sistemde zaten var olan bir kanalın ya da mekanizmanın gerçekdışı bir fiziksel ya da sayısal idealleştirmesini (ör. gürültüsüz aktarım, sonsuz hassasiyet) giderir. Bunu belgede tanımlı bir kalibrasyon ya da ölçekleme kuralıyla yapar.

**Varsayılan kural.** Dört sınıftan birine açıkça girmeyen her değişiklik Sınıf 4 sayılır. Belirsizlik sürüyorsa önce kör hakeme gider.

#### B. Usul ve zamanlama (sınıftan ayrı uygulanır)

- **Sınıf 1:** Her zaman düzeltilir, değişiklik günlüğüne işlenir (zamanlama: C, Ek 2).
- **Sınıf 4:** Tutumluluk kuralının üç şartına tabidir: ön kayıtlı bir öngörü tutmamış olmalı, ekleme yeni ve sınanabilir bir öngörü getirmeli, ekleme sınamadan önce kayda geçmeli.
- **Sınıf 2 ve Sınıf 3:**
  - *İlgili veri görülmeden önce:* red team incelemesi ve gerekçeli kayıtla uygulanır.
  - *Pilot ya da ara sonuçlar görüldükten sonra (ön kayıttan önce):* "pilot sonrası karar" diye damgalanır. Değişiklik sınanan bağımsız değişkenle (λ) doğrudan etkileşiyorsa ya da yeni bir kalibrasyon ya da sınır parametresi içeriyorsa, eski ve yeni biçim en azından ΔF düzeyinde birlikte raporlanır. Koşul seçimi iki biçimde farklı çıkarsa, evrim düzeyinde ikinci biçim yalnızca farkın olduğu kritik koşullarda koşulur.
  - *Nihai veri (evrim) görüldükten sonra:* "veri sonrası karar" diye damgalanır. Ön kayıtlı biçim birincil analiz olarak kalır; yeni biçim yalnızca duyarlılık analizidir.
- **Belirsiz durum:** Önce kör hakeme gider. Hakem de sınıf belirleyemezse iki biçim veriden önce kaydedilir: biri birincil, öbürü sağlamlık analizi olarak etiketlenir. İki biçim çelişirse sonuç "bu tasarım seçimine duyarlı" diye raporlanır.

#### C. Ekler (1 Aralık oturumunda önerildi; bu bölümle kilitlenir)

> Not: Eklerin ifadeleri, kullanıcının verdiği ek adlarından yazıldı. §24.36 sonradan okundu ve eklerle çelişen bir şey bulunmadı: §24.36'daki zaman denetimi ("D notu 27 Kasım kopyasında var") Ek 1'in, oradaki "değişiklik öncesi ve sonrası birlikte raporlanır" usulü ise Ek 2 (c) ile Ek 3'ün bir uygulamasıdır.

**Ek 1 — Sınıf 1 zaman şerhi.** Sınıf 1'in dayandığı "önceden yazılı belirtim", değişikliğe yol açan bulgudan ve değişikliğin etkileyeceği verinin görülmesinden **önce** yazılmış olmalıdır. Kayıtta belirtimin yeri (belge ve bölüm) ve tarihi gösterilir. Belirtim ilgili veri görüldükten sonra yazılmış ya da değiştirilmişse, o belirtime dayanarak Sınıf 1 denemez; değişiklik 2, 4 ve 3. koşullardan geçer. Gerekçe: veri görüldükten sonra belirtimi değiştirip sapmayı "hata" saymak, Sınıf 1'in usul güvencelerinden muaf tutulmasını sonuca göre kullanmak olur.

**Ek 2 — Veri sonrası Sınıf 1 usulü.** Bir Sınıf 1 hatası, ilgili pilot ya da nihai veri görüldükten sonra bulunursa:
- (a) Hata yine düzeltilir ve birincil biçim düzeltilmiş biçim olur. Hatalı kod belirtimi uygulamadığı için "ön kayıtlı biçim" sayılmaz.
- (b) Kayıt "veri sonrası bulundu" diye damgalanır; bulgunun tarihi ve hangi veriden sonra bulunduğu yazılır.
- (c) Hatalı biçimle elde edilmiş sonuçlar silinmez; düzeltilmiş sonuçlarla birlikte raporlanır.
- (d) Düzeltmeden önce, hatanın bulunduğu kod bölgesinin tamamı aynı belirtime göre denetlenir; yalnızca istenmeyen sonuç üreten yer değil. Böylece hata arayışı sonucun yönünden bağımsız olur.
- (e) Hatanın belirtimden sapma olduğu, mümkünse kör hakemce doğrulanır.

**Ek 3 — D kuralına dokunan değişikliklerde rekabet düzeyinde çift raporlama.** Üremeyi ya da kalıtımı (D kuralını) etkileyen bir değişiklik pilot sonrası yapılırsa, B'deki "en azından ΔF düzeyinde" çift raporlama yetmez. Eski ve yeni biçim, rekabet düzeninde de (OLC-15; her λ'da, aynı tohumlarla, kendisiyle yarış dahil) birlikte raporlanır. Gerekçe: standart sınamada yavru yoktur; ΔF bu tür değişikliklere ya hiç duyarlı değildir ya da yalnızca bölünme benzetimi üzerinden duyarlıdır. Etkinin görüldüğü yer üremeli düzendir (§24.35'teki ters işaret de orada görüldü).
