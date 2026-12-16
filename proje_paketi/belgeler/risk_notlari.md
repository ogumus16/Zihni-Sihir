# Risk notları

4 Aralık 2026'da açıldı (kullanıcı kararı; N-019). Kuralları değiştirmez; tutumluluk kuralının ve §24.37'nin kapsamına girmez. Bağımsız güvenlik denetiminin girdisidir.

## Kurallar
- Kimlik: RK-NN, proje boyunca tek sıra (katalog_ortak.md kimlik kuralı).
- Yazma: çalışma oturumu yeni madde ekler; var olan maddede yalnızca Durum alanı değişir (eski değer parantez içinde, tarihle korunur). Madde silinmez.
- Okuma: aşama geçişlerinde, ön kayıttan önce ve güvenlik denetiminden önce. Oturum başında okunmaz.
- **RK-01…RK-18'in tam metni zeka_modeli.md §11'dedir; §11 donduruldu (yeni madde eklenmez).** Bu dosyada kısa adla dizinlenir. zeka_modeli.md bir sonraki değişikliğinde §11'in başına bu dosyaya yönlendiren bir satır eklenir.
- Kaynak türleri: Model (bir kural ya da ilkeden çıkan), Deney (simülasyon altyapısı), Olay (dış dünyada gözlenen).
- Durum değerleri: açık / tasarımla giderildi / denetime.

## Maddeler
| RK | Kısa ad | Kaynak | Geçerli kademe | Önlem önerisi | Durum |
|---|---|---|---|---|---|
| RK-01 | Kendini koruma dürtüsü (A: varlığı sürekli faaliyete bağlı) | Model, §11 | YZ safhası | §11 | denetime |
| RK-02 | Alt birimlerin üst hedeften sapması (C: kısmi hizalama) | Model, §11 | YZ safhası | §11 | denetime |
| RK-03 | İstenmeyen davranışların aktarımla yayılması (D) | Model, §11 | YZ safhası | §11 | denetime |
| RK-04 | Simülasyon ile eylem arasındaki kapı (4. aşama) | Model, §11 | YZ safhası | §11 | denetime |
| RK-05 | B ve T1'in hacklenmesi (algılanan ilerleme, ödül sinyali) | Model, §11 | YZ safhası | §11 | denetime |
| RK-06 | Aralıklı ödülle bağlanma | Model, §11 | YZ safhası | §11 | denetime |
| RK-07 | Bilinçli bağlanma stratejisi (Machiavelli) | Model, §11 | YZ safhası | §11 | denetime |
| RK-08 | Uyaran-tetiklemeli programların yanlış tetiklenmesi ve sömürülmesi | Model, §11 | YZ safhası | §11 | denetime |
| RK-09 | İrade (T8): kontrolün kime devredildiği, özdeşleşme düzeyi | Model, §11 | YZ safhası | §11 | denetime |
| RK-10 | Ruh hâlinin öğrenme sinyalini çarpıtması (T9) | Model, §11 | YZ safhası | §11 | denetime |
| RK-11 | Erken güven kalibrasyonunun kalıcılığı (T10) | Model, §11 | YZ safhası | §11 | denetime |
| RK-12 | Dağılım kaymasının yetenekle kendiliğinden fark edilmemesi (T11a) | Model, §11 | YZ safhası | §11 | denetime |
| RK-13 | Öz değerlendirmenin zayıf alanda en az güvenilir olması (T11b) | Model, §11 | YZ safhası | §11 | denetime |
| RK-14 | "Daha yetenekli" ifadesinin bileşen belirtilmeden kullanılması | Model, §11 | YZ safhası | §11 | denetime |
| RK-15 | Bilgi saklama düzeyinin kullanım ortamına uymaması; ani bozulma (T12) | Model, §11 | YZ safhası | §11 | denetime |
| RK-16 | Gizli varyasyon: normal koşulda görünmeyen davranış | Model, §11 | YZ safhası | §11 (stres testi) | denetime |
| RK-17 | Aktarım zincirinin kopması, model çöküşü (T3 + T12) | Model, §11 | YZ safhası | §11 (özgün kayıtları koru) | denetime |
| RK-18 | Ajanlar arası hızlı kültür, gözetim dışı ortak birikim (T3 + T12) | Olay (Temmuz 2026), §11 | YZ safhası | §11 | denetime |
| RK-19 | Kendini değiştiren genomun ölçüm ya da değerlendirme düzeneğini hedeflemesi (sınama ortamını tanıyıp davranış değiştirme, değerlendiriciyi atlatma) | Deney; N-017 (Lehman ve ark. 2020; Darwin Gödel Machine 2025, ayrıntı doğrulanacak) | Genomun kopyalama düzeneğine ya da Turing-tam koda eriştiği her kademe; o6 motorunda yok | Ölçüm ve değerlendirme kodu genomun yazamadığı alanda; dışarıdan biçilen ödül yerine içsel uygunluk (kıt kaynaktan pay alıp kopya bırakma); fiziğin açıkları için ayrıca sınama | açık |
| RK-20 | Açık depo: kod, tasarım kaydı ve risk notlarının herkese açık olması; model YZ safhasına yaklaştıkça başkalarının yeniden üretmesine açık olur ve "son adım bağımsız güvenlik denetimi" ilkesi yayılmış bir kopyayı kapsamaz | Deney (usul); 16 Aralık 2026, kullanıcı kararı (depo Claude research programı için açıldı; §24.91 H, D-017 m. 12) | Bugün düşük (o6 motoru yapay yaşam; tehlikeli yetenek yok); YZ safhasına ait kodun yazıldığı her kademede yüksek | Öneri (karar kullanıcının): açıklık her aşama geçişinde ve güvenlik denetiminden önce yeniden değerlendirilir; YZ safhasına ait kod bağımsız güvenlik denetiminden önce açık depoya konmaz; kullanıcının e-postası depoya yazılmaz (talimat sürüm 10) | açık; önlem önerisi kullanıcı onaylı (16 Aralık 2026, 08:54), AI for Science başvurusunun sonucuna kadar geçerli; sonuçtan sonra depo büyük olasılıkla gizliye çevrilecek (18 Ocak 2027 hatırlatmasında) (önceki: açık, 16 Aralık 2026) |
