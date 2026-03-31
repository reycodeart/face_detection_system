# Sample Faces Dataset

Bu klasor, proje icin eklenmis temel gercek portre veri setini icerir.

## Amac
Bu temel veri seti su ihtiyaclari karsilamak icin eklenmistir:
- gercek ornek goruntuler sunmak
- veri seti tanimini rapora dahil etmek
- etiketli dogruluk degerlendirmesi icin referans set saglamak
- daha buyuk artırılmış veri setinin uretiminde kaynak olmak

## Klasor yapisi
- `images/`: 3 adet temel portre goruntusu
- `labels/annotations.json`: tum goruntuler icin bounding box etiketleri

## Etiket formati
Etiket dosyasi tek bir JSON dosyasidir ve asagidaki yapidadir:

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
      "source": "kaynak baglantisi"
    }
  ]
}
```

Kutular `(x, y, w, h)` formatindadir.

## Veri seti icerigi
Bu klasorde 3 adet temel portre goruntusu bulunmaktadir:
- `portrait_01.jpg`
- `portrait_02.jpg`
- `portrait_03.jpg`

Her goruntu icin tek bir ana yuz kutusu etiketlenmistir.

## Genisletilmis veri seti
Bu temel veri setinden otomatik veri artırma ile uretilen daha buyuk etiketli benchmark seti:

- `dataset/sample_faces_augmented/images/`
- `dataset/sample_faces_augmented/labels/annotations.json`

Bu genisletilmis veri seti toplam **51** goruntu icermektedir.

## Kaynak ve lisans
Bu klasorde bulunan goruntuler, Wikimedia Commons uzerinden indirilen acik kullanimli portre ornekleridir. Her goruntuye ait kaynak bilgisi JSON etiket dosyasinda ayrica belirtilmistir.

## Ornek calistirma
Temel veri seti:

```bash
python3 main.py --cli --mode benchmark --source dataset/sample_faces/images --gt dataset/sample_faces/labels/annotations.json --algo both --output results/sample_dataset_eval
```

Genisletilmis veri seti:

```bash
python3 main.py --cli --mode benchmark --source dataset/sample_faces_augmented/images --gt dataset/sample_faces_augmented/labels/annotations.json --algo both --output results/sample_dataset_eval_augmented
```
