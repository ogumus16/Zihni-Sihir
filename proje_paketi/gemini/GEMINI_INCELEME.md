# Bağımsız inceleme isteği: yapay yaşamda belleğin evrimi deneyi (1b-bellek)

28 Kasım 2026

## Senden istenen

Bir yapay yaşam deneyinin tasarımını bağımsız bir gözle incelemeni istiyoruz. Bu tasarım, başka bir dil modeliyle (Claude) birlikte geliştirildi; aynı modelin kendi hatalarını görmemesi riskine karşı ikinci bir görüş arıyoruz.

- **Katılmak zorunda değilsin.** En değerli katkı, tasarımda bizim göremediğimiz bir kusuru bulman ya da bir kararımıza en güçlü itirazı getirmen. Yalnızca övgü ya da özet yararlı değil.
- Her iddiayı belgelerdeki ya da koddaki bir yere bağla (bölüm numarası, işlev adı). Belgelerde yazanla kodun yaptığı arasında fark görürsen bunu ayrıca belirt.
- Literatür önerirken yalnızca emin olduğun künyeleri ver. Emin değilsen "doğrulanmalı" yaz; künye uydurma.
- Yanıtı Türkçe yaz.

## Proje (kısa)

Amaç, zekânın doğada ortaya çıkışını birkaç temel kurala (enerji akışı içinde kendini sürdüren birim, bilgi kazanımının içsel ödülü, birleşme, kalıtım) indirgeyen bir modeli (zeka_modeli_deney_ozeti.md) yapay yaşam simülasyonlarında, önceden kaydedilmiş (ön kayıtlı) deneylerle sınamak. Simülasyon JAX ile yazılmış üç boyutlu bir gölet: tek hücreli canlılar, küçük tekrarlayan sinir ağları, genom, mutasyon, seçilim.

- **Kademe 1 bitti** (iki ön kaydı OSF'de): bilginin, ürettiği sonuçlarla aynı sınırda olması (genomun bireyin içinde taşınması) uyumun birikmesi için gerekli çıktı. Bellek kullanımı evrimleşmedi; ortam belleği ödüllendirmiyordu.
- **Şimdiki deney (1b-bellek), henüz evrim çalıştırılmadı:** Ö17 öngörüsü: "Evrimleşen bellek kullanımı (M_zaman), ortamın sunduğu belleğin uyum değeriyle (ΔF) sıralı olarak artar." Ortam ışıksız bir mağara; tek enerji kaynağı yayılan bir kimyasal; canlıların uzamsal yön algısı yok, eğimi ancak zamanda karşılaştırarak izleyebiliyorlar (bakteri kemotaksisi gibi).
- **Son iki günde olanlar (evrimden önceki ölçümler):** Belleğin değerini değiştirecek diye seçtiğimiz eksen (kaynağın hareket hızı) bilgi değerini değiştirmedi. Duyu gürültüsü de değiştirmedi; çünkü canlının "son adımdaki enerji değişimi" girdisi gürültüsüz bir kimyasal sensörü gibi çalışıyordu. Bunu gerçekçi olmayan bir idealleştirme saydık ve alımın kendisine Poisson (molekül sayımı) gürültüsü eklemeyi önerdik. Bu düzeltmenin gürültü düzeyi (κ, sayım ölçeği), besin miktarını değiştirmeden bilgi değerini derecelendiriyor; κ'yı deneyin yeni ekseni yapmayı düşünüyoruz.

## Dosyalar ve okuma sırası

1. **02_GUNCEL_DURUM.md** (1 sayfa): nerede olduğumuz ve açık kararlar.
2. **zeka_modeli_deney_ozeti.md**: modelin kuralları ve ilgili öngörüler (Ö6, Ö17–Ö19). Ana model belgesinin deneyle ilgili bölümleri, değiştirilmeden.
3. **o6_deney_tasarimi.md**: deney günlüğü. Bütününü okumak gerekmez:
   - §1–§19: Kademe 1'in tasarımı ve sonuçları (arka plan; kilitli).
   - §20–§22: 1b'nin ilk taslağı ve kod öncesi inceleme.
   - **§24 (asıl inceleme konusu):** §24.7 (Ö17'nin yeniden yazımı), §24.9 (mağara ortamı, bellek kanalları tablosu), §24.10 (ayar seçimi ve pilot kuralları), §24.14–§24.16 (literatür taraması, Ö17'nin son hâli, istatistik planı, yorum ağacı), **§24.18–§24.22** (bilgi ölçümü yöntemi, sonuçlar, eksenin çökmesi, temellere dönüş ve Poisson düzeltmesi).
   - Belge kronolojik bir günlüktür; sonraki bölümler öncekilerin yerini alabilir. Örneğin §24.20'deki "RT-1 kaygısı yersiz çıktı" yargısı §24.21'de düzeltildi.
4. **Kod:**
   - **o6_jax_e.py**: ortam ve canlı motoru. Özellikle `perceive` (girdiler; `dEin` ve `ablate` seçenekleri) ve `step` (kazanç `gain_ch`, bedel `cost`, `dE`).
   - **o6_bilgi.py**: geçmişin bilgi değeri ölçümü (ΔI): izleyici yüzücüler, etiket tanımı, lojistik bağlanım.
   - **tani_alim.py**: Poisson alım düzeltmesinin tanı ölçümü (izleyici simülasyonunda).

## Kilitli olan ve açık olan

- **Kilitli (değerlendirebilirsin, ama değiştirilmeyecek):** Kademe 1'in ön kayıtları, kodu ve sonuçları.
- **Açık (asıl görüşünü istediğimiz kararlar):** 1b'nin bağımsız değişkeni (ekseni); Ö17'nin yeni eksene göre yeniden yazımı; Poisson alım düzeltmesinin biçimi ve κ kalibrasyonu; ΔF ölçüm planı (aşama C); istatistik planının yeni eksene uyarlanması.

## Sorular

### A. Kavram

1. Ö17'nin mantığı ("bellek kullanımı, belleğin uyum değeriyle sıralı artar") sağlam mı? Evrimin, değeri olan bir yeteneği bulamaması (erişilebilirlik; Goldstein ve Soyer 2008) yorum ağacında (§24.16 F-2) yeterince ayrılmış mı?
2. §24.22'de kısa süreli duyu belleği (kemotaksis) ile yaşam boyu öğrenmeyi (plastisite) ayırdık ve ortamın öngörülebilirliğinin yalnızca ikincisine ait olduğunu söyledik. Bu ayrım doğru mu, yoksa bir şeyi gözden mi kaçırıyoruz?
3. Birincil ölçü M_zaman, iç durumu (`h`) ve enerji değişimi girdisini (`dEin`) birlikte sıfırlıyor (§24.9 tablosu). Bu, kısa süreli belleği doğru biçimde ayırıyor mu? Ölçüye sızan başka bellek kanalları var mı (enerji rezervi, kaldırma durumu `bst`, ortamdaki atık izi)?

### B. Eksen

4. "Sayım ölçeği" ekseni (κ; alımın Poisson gürültüsü ve dış duyunun gürültüsü birlikte ölçeklenir) gerçekten yalnızca bir şeyi mi değiştiriyor? Gizli karıştırıcılar görüyor musun? Örneğin gürültülü gerçek enerji hayatta kalmayı, nüfus büyüklüğünü ve dolayısıyla seçilimin gücünü değiştirebilir.
5. Diğer adaylarla karşılaştır: işaret güvenilirliği (algılanan kimyasal besini ne ölçüde haber veriyor), yalnızca iki koşul (eğim var ya da yok), kimyasal menzili (`c_decay`). Hangisini seçerdin, neden?
6. "Belleğin değeri sıfır" ucunu (E3) bu ortamda nasıl kurardın? Yoksa negatif kontrol N (eğimsiz, homojen kaynak) yeterli mi?

### C. Poisson alım düzeltmesi

7. Gürültüyü algıya değil alımın kendisine (dünyaya) koymak biyolojik olarak savunulabilir mi? Enerji taksisi literatürüyle (ör. E. coli'de Aer) uyumlu mu?
8. κ kalibrasyon kuralı (kaynakta alımın göreli gürültüsü dış duyununkine eşit) keyfî mi? Daha iyi gerekçelendirilmiş bir kural önerir misin?
9. Dış kimyasal duyusunun gürültüsü şu an sabit (sensor_sd = 0,1). Onun da molekül sayımına bağlanması gerekir mi? Gecikme ve doyma gibi diğer idealleştirmeleri şimdilik dışarıda bırakmamız (tutumluluk) bir sorun yaratır mı?

### D. Ölçüm yöntemi

10. Bilgi değeri ölçümünün (§24.18, o6_bilgi.py) kör noktaları neler? Düzgün dağılmış izleyiciler, sabit yuvarlanma olasılığı, doğrusal sınıflandırıcı, k = 5, birincil T = 32, eşitlik ve duvar örneklerinin dışarıda bırakılması.
11. Belleğin uyum değeri ΔF için plan (§24.15: elle yazılmış stratejiler ve evrim stratejisi; belleksiz kolun kinezisi bulabilmesi) yeterli mi? Eniyileyicinin yetersizliği sonucu nasıl yanıltabilir?

### E. İstatistik ve ön kayıt

12. Jonckheere–Terpstra eğilim testi, eşdeğerlik sınırı (en iyilenmiş bellekli ağın M_zaman'ının %10'u) ve güç hesabının varsayımları (§24.15, §24.19) yeni eksen için uygun mu?
13. Çatallanan yollar: Tasarımı evrim verisine bakmadan ama ortam ölçümlerine bakarak birkaç kez değiştirdik (hız ekseni → gürültü → Poisson düzeltmesi → κ ekseni). Bu süreç ön kaydın değerini zedeliyor mu? Dürüstçe değerlendir; raporda nasıl yazılmalı?

### F. Genel

14. Bu deney, modelin ilgili iddiasını (Ö6: uygun koşullarda bireysel uyum ve ötesi kendiliğinden ortaya çıkar; Ö17) anlamlı biçimde sınıyor mu? Sınamıyorsa en küçük değişiklikle nasıl sınar hâle gelir?
15. Gözden kaçırdığımız, doğrudan ilgili literatür var mı (belleğin ya da kemotaksisin evrimi, dijital organizmalar, bilginin uyum değeri)?

## Yanıt biçimi

- Her soru için: **görüş** (katılıyorum / kısmen / katılmıyorum), **gerekçe** (belgede ya da kodda nereye dayandığı), **somut öneri**, **güven düzeyin** (yüksek / orta / düşük).
- Sonda: **en önemli beş risk**, önem sırasıyla, her biri bir iki cümle.
- Kaynaklar: tam künye; emin olmadıkların "doğrulanmalı" etiketiyle.

## Kapsam dışı

- Yapay zekâ uygulamasına dönük yol haritası ve güvenlik konuları bu incelemenin konusu değil.
- Kademe 1'in kilitli kodlarını incelemen gerekmiyor.
