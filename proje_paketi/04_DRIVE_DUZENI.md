# Google Drive düzeni (Colab işleri için; 28 Kasım 2026)

Kök: `MyDrive/YZDeney/`. Defterler bu yolları kullanır; klasör adları değiştirilirse defterlerdeki `KOK` satırı da değişmeli.

```
YZDeney/
  kod/          Çalıştırılan .py dosyaları (KOD_LISTESI.md'deki özetlerle aynı olmalı)
  defterler/    Colab defterleri (.ipynb)
  sonuclar/
    hiz/        o6_colab_hiz.ipynb çıktıları (hiz_colab.log, hiz_e.json)
    es/         Aşama C (belleğin değeri ΔF, evrim stratejisi) — betik yazılınca
    k1r/        Kademe 1-R koşuları — gerekirse
  arsiv/        Eski sürümler ve tamamlanmış işlerin yedekleri
```

Kurallar:
- Her defter ilk hücrede kod dosyalarının SHA-256 özetlerini yazdırır; özet tutmazsa sonuç kilitli test sayılmaz.
- Her iş kendi `sonuclar/<iş>/` klasörüne yazar; kod klasörüne çıktı yazılmaz.
- Uzun işler kaldığı yerden devam edebilecek biçimde kayıt noktası bırakır (Colab oturumu kapanabilir).
- Dizüstündeki çalışma klasörü (`~/o6`) ayrıdır; dosyalar iki yerde de aynı sürümde tutulur.
