# Sample Faces Dataset

Bu klasör, projeye eklenmiş temel gerçek portre veri setini içerir.

## Amaç
Bu temel veri seti şu ihtiyaçları karşılamak için eklenmiştir:

- gerçek örnek görüntüler sunmak
- veri seti tanımını rapora dahil etmek
- etiketli doğruluk değerlendirmesi için referans set sağlamak
- daha büyük artırılmış veri setinin üretiminde kaynak olmak

## Klasör yapısı
- `images/`: 3 adet temel portre görüntüsü
- `labels/annotations.json`: tüm görüntüler için bounding box etiketleri

## Etiket formatı
Etiket dosyası tek bir JSON dosyasıdır ve aşağıdaki yapıdadır:

```json
{
  "images": [
    {
      "file_name": "portrait_01.jpg",
      "width": 2089,
      "height": 3000,
      "faces": [
        { "bbox": [690, 760, 640, 860], "label": "face" }
      ],
      "source": "kaynak bağlantısı"
    }
  ]
}
```

Kutular `(x, y, w, h)` formatındadır.

## Veri seti içeriği
Bu klasörde 3 adet temel portre görüntüsü bulunmaktadır:

- `portrait_01.jpg`
- `portrait_02.jpg`
- `portrait_03.jpg`

Her görüntü için tek bir ana yüz kutusu etiketlenmiştir.

## Genişletilmiş veri seti
Bu temel veri setinden otomatik veri artırma ile üretilen daha büyük etiketli benchmark seti şu klasördedir:

- `dataset/sample_faces_augmented/images/`
- `dataset/sample_faces_augmented/labels/annotations.json`

Bu genişletilmiş veri seti toplam **51** görüntü içermektedir.

## Kaynak ve lisans
Bu klasörde bulunan görüntüler, Wikimedia Commons üzerinden indirilen açık kullanımlı portre örnekleridir. Her görüntüye ait kaynak bilgisi JSON etiket dosyasında ayrıca belirtilmiştir.

## Örnek çalıştırma
Temel veri seti:

```bash
python3 main.py --cli --mode benchmark --source dataset/sample_faces/images --gt dataset/sample_faces/labels/annotations.json --algo both --output results/sample_dataset_eval
```

Genişletilmiş veri seti:

```bash
python3 main.py --cli --mode benchmark --source dataset/sample_faces_augmented/images --gt dataset/sample_faces_augmented/labels/annotations.json --algo both --output results/sample_dataset_eval_augmented
```
