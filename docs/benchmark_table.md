# Benchmark Ozeti

Bu belge, `results/summary.txt` dosyasinda bulunan mevcut benchmark verilerinin sunum ve rapor kullanimina uygun, kisa bir ozetini verir.

## 1. Karsilastirma Tablosu

| Metrik | Haar Cascade | DNN (SSD + ResNet) |
| --- | ---: | ---: |
| Islenen kare sayisi | 715 | 714 |
| Ortalama sure (ms) | 9.9108 | 28.6583 |
| Minimum sure (ms) | 1.8402 | 20.7550 |
| Maksimum sure (ms) | 33.1229 | 62.2385 |
| Standart sapma (ms) | 6.5447 | 8.6124 |
| Ortalama FPS | 100.9005 | 34.8939 |
| Ortalama tespit sayisi | 0.6965 | 0.8852 |

## 2. Turetilmis Gozlemler

- Haar Cascade, mevcut olcumlerde DNN yontemine gore yaklasik **2.89 kat daha hizli** calismistir.
- DNN yontemi, kare basina ortalama tespit sayisinda Haar Cascade'e gore yaklasik **%27.09 daha yuksek** deger uretmistir.
- Bu tablo, sistemin hiz ve tespit yogunlugu arasinda belirgin bir degisim-toku (trade-off) sundugunu gostermektedir.

## 3. Sunumda Kullanilabilecek Kisa Yorum

> Haar Cascade hiz odakli senaryolarda daha avantajli gorunurken, DNN tabanli yaklasim daha yuksek tespit yogunlugu ile kalite odakli kullanimlar icin daha uygun bir secenek sunmaktadir.

## 4. Not

Bu sonuclar, depoda halihazirda bulunan `results/summary.txt` dosyasindaki verilere dayanmaktadir. Etiketli veri seti bulunmadigi icin precision, recall ve F1-score sonuclari bu tabloda yer almamaktadir.
