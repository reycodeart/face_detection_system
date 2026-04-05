# Benchmark Özeti

Bu belge, `results/summary.txt` dosyasında bulunan mevcut benchmark verilerinin sunum ve rapor kullanımına uygun kısa bir özetini verir.

## 1. Karşılaştırma Tablosu

| Metrik | Haar Cascade | DNN (SSD + ResNet) |
| --- | ---: | ---: |
| İşlenen kare sayısı | 715 | 714 |
| Ortalama süre (ms) | 9.9108 | 28.6583 |
| Minimum süre (ms) | 1.8402 | 20.7550 |
| Maksimum süre (ms) | 33.1229 | 62.2385 |
| Standart sapma (ms) | 6.5447 | 8.6124 |
| Ortalama FPS | 100.9005 | 34.8939 |
| Ortalama tespit sayısı | 0.6965 | 0.8852 |

## 2. Türetilmiş Gözlemler

- Haar Cascade, mevcut ölçümlerde DNN yöntemine göre yaklaşık **2.89 kat daha hızlı** çalışmıştır.
- DNN yöntemi, kare başına ortalama tespit sayısında Haar Cascade'e göre yaklaşık **%27.09 daha yüksek** değer üretmiştir.
- Bu tablo, sistemin hız ve tespit yoğunluğu arasında belirgin bir ödünleşim (trade-off) sunduğunu göstermektedir.

## 3. Sunumda Kullanılabilecek Kısa Yorum

> Haar Cascade hız odaklı senaryolarda daha avantajlı görünürken, DNN tabanlı yaklaşım daha yüksek tespit yoğunluğu ile kalite odaklı kullanımlar için daha uygun bir seçenek sunmaktadır.

## 4. Not

Bu sonuçlar, depoda hâlihazırda bulunan `results/summary.txt` dosyasındaki verilere dayanmaktadır. Etiketli veri seti bulunmadığı için precision, recall ve F1-score sonuçları bu tabloda yer almamaktadır.
