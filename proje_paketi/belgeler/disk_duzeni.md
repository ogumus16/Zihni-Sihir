# YZ_Deney disk düzeni ve eski → yeni yol eşlemesi

15 Aralık 2026 (taşıma 11:04–11:05; saatler araçtan). Kayıt: N-058. Aynı metin diskte `YZ_Deney\BENI_OKU.md`.

## Kurallar
1. Yedekte yol, depo yoluyla aynıdır: `YZ_Deney\yedek\<depo yolu>` (ör. `yedek\proje_paketi\kod\ortam_E\o6_istila.py`). Kapsam bütün depo: kod ve belgeler (kullanıcı kararı, 15 Aralık 11:17). Her oturum depoya yazdığı dosyaları yedeğe de yazar; ilk tam yedek 15 Aralık'ta depo sürümünden (`git archive`) alındı, kanıtı `duzen\yedek_tam_<commit>.tar.gz`.
2. Klasör adları korunur; taşımada yalnızca üst klasör değişti. Eski belgelerdeki (D-, N-, günlük, Gemini paketleri, dayanak_agi.md, KOD_LISTESI'nin eski satırları) bir yol, aşağıdaki tablonun önekiyle çözülür. Bu belgeler değiştirilmez.
3. Talimatın ve Gemini'nin yolları yerinde: `dayanak_agi\` (salt okunur yansı) ve `özet\<tarih>\` (tarihli yansılar).
4. Yeni klasör türleri: `gemini\` (Gemini'ye giden paketler), `kosu\` (Colab ve WSL'e giden kod demetleri), `analiz\` (açılış ve inceleme birimleri; kod ve çıktı birlikte, bütün olarak), `sonuclar\` (ham sonuçlar), `arsiv\` (eski taslaklar), `duzen\` (bu taşımanın kanıtı).

## Düzen
```
YZ_Deney\
  BENI_OKU.md     bu belge
  duzen\          once_sha256.txt, sonra_sha256.txt, karsilastirma.txt, esleme.py
  dayanak_agi\    değişmedi (yalnızca GEMINI_INCELEME_6.md çıktı)
  yedek\           depo yansısı (README.md, o6_deney_tasarimi.md, proje_paketi\…)
  özet\           1aralik, 1aralik_calisma2, 1aralik_denetmen, 3aralik, 11aralik, 15aralik,
                  26kasim, asamaC, surum6 … surum10
  gemini\         gemini_paketi, gemini_paketi_2 … _8, gemini_paketi_kuram_1
  kosu\           Colab, T2_istila_v2, e11_colab
  analiz\         acilis_A0B0, acilis_T2, inceleme_A0B0
  sonuclar\       sonuclar3b, sonuclar_C, uzun_koşu, rekabet_0-0self_kural0.json
  arsiv\          o6_deney_tasarimi.md (20 Kasım taslağı)
```

## Eşleme (eski → yeni, YZ_Deney köküne göre)
| # | Eski | Yeni | Not |
|---|---|---|---|
| 1 | `yedek\kod\ortam_E\` | `yedek\proje_paketi\kod\ortam_E\` | 20 dosya, hepsi depoyla aynı |
| 2 | `yedek\kod\defterler\` | `yedek\proje_paketi\kod\defterler\` | 1 |
| 3 | kökte `o6_analiz.py`, `o6_colab.py`, `o6_jax.py`, `o6_kademe1.py`, `o6_kesif.py`, `o6_kesif2.py`, `o6_rekabet.py`, `o6_rekabet_analiz.py`, `o6_uzun.py` | `yedek\proje_paketi\kod\kademe1\` (adlar aynı) | 9; depodaki kod/kademe1 ile bayt bayt aynı (kilitli) |
| 4 | kök `o6_deney_tasarimi.md` | `arsiv\o6_deney_tasarimi.md` | 20 Kasım taslağı; depodaki cilt 1 ile aynı değil |
| 5 | kök `rekabet_0-0self_kural0.json` | `sonuclar\rekabet_0-0self_kural0.json` | |
| 6 | `sonuclar3b\` | `sonuclar\sonuclar3b\` | 193 |
| 7 | `sonuclar_C\` | `sonuclar\sonuclar_C\` | iç düzen aynı (es_v3_A0B0, T2_A0B0, zip) |
| 8 | `uzun_koşu\` | `sonuclar\uzun_koşu\` | 2 |
| 9 | `Colab\` | `kosu\Colab\` | 1 |
| 10 | `özet\T2_istila_v2\` | `kosu\T2_istila_v2\` | 7; `wsl_sinama.sh` içindeki sabit yol eski (kilitli yardımcı, değiştirilmedi; T2 bitti) |
| 11 | `özet\e11_colab\` | `kosu\e11_colab\` | 17 |
| 12 | `özet\acilis_A0B0\` | `analiz\acilis_A0B0\` | 8 |
| 13 | `özet\acilis_T2\` | `analiz\acilis_T2\` | 4 (+ `__pycache__`) |
| 14 | `özet\inceleme_A0B0\` | `analiz\inceleme_A0B0\` | 18 |
| 15 | `özet\Gemini kontrolleri\` | `gemini\` | alt klasör adları aynı; 54 dosya |
| 16 | `özet\BENI_OKU.md`, `özet\KOD_LISTESI.md`, `özet\belgeler\`, `özet\kod\` | `özet\26kasim\` (iç düzen aynı) | 26 Kasım paketi; BENI_OKU'nun göreli yolları geçerli |
| 17 | `dayanak_agi\GEMINI_INCELEME_6.md` | `gemini\gemini_paketi_6\GEMINI_INCELEME_6.md` | yansının parçası değildi (dayanak_agi_notlar.md) |
| — | `.duzen_tmp\` (oturumun yanlışlıkla açtığı boş klasör) | `duzen\` | |

Tablo 28 eşleme satırıdır (3. satır 9 dosya); makinece okunur hâli `duzen\esleme.py`.

## Doğrulama
- Önce: 15 Aralık 2026 08:04:13 UTC, 653 dosya, `duzen\once_sha256.txt` (`11d69745b0b8fbfa`).
- Taşıma: yalnızca yeniden adlandırma (`os.rename`); kopya ve silme yok; her hedefin önceden olmadığı denetlendi.
- Sonra: 08:04:52 UTC, 653 dosya, `duzen\sonra_sha256.txt` (`1085c81329797a9f`).
- Karşılaştırma (`duzen\karsilastirma.txt`, `d84d681ccb5e37f5`): yolu değişen 444, yerinde kalan 209; eksik 0, fazla 0, özeti farklı 0. Sonuç: AYNI. `esleme.py` `d4daa3b7d6db2d4b`.

## Açık kalanlar
- `yedek\kod\` boş klasör olarak kaldı (silme izni yok); sonraki oturumda izinle silinir ya da kullanıcı siler.
- Talimat sürüm 9: kod yedeği satırı "Claude depoya yazdığı bütün dosyaları YZ_Deney\yedek\<depo yolu> altına da yazar (bilgisayar bağlıysa), özetler denetlenir" olur. Sürüm 8 ayarlara yapıştırılmadan 9 yazılacak.
- 02 ve KOD_LISTESI yeni yolları anar; eski kayıtlar bu tabloyla okunur.
