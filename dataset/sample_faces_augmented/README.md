# Sample Faces Augmented Dataset

Bu klasor, `dataset/sample_faces` icindeki 3 temel gercek portre goruntusunden uretilmis, **51 goruntuluk etiketli** genisletilmis veri kumesini icerir.

## Amac
- etiketli veri miktarini artirmak
- benchmark sonucunu daha anlamli hale getirmek
- ayni temel goruntuler uzerinde kontrollu veri arttirma (augmentation) uygulamak
- precision / recall / F1 degerlerini daha genis bir test seti uzerinde raporlamak

## Klasor yapisi
- `images/`: arttirilmis goruntuler
- `labels/annotations.json`: tum goruntuler icin ground-truth kutular

## Veri miktari
- Temel goruntu sayisi: 3
- Uretilen toplam etiketli goruntu sayisi: 51

## Uygulanan veri arttirma turleri
Her temel goruntu icin asagidaki kontrollu donusumler uygulanmistir:
- orijinal
- bright
- dark
- high_contrast
- soft
- blur
- gaussian
- rotate_p5
- rotate_m5
- rotate_p8
- rotate_m8
- flip_h
- scale_up
- scale_down
- sharpen
- warm
- cool

## Etiketler
Tum kutular `(x, y, w, h)` formatinda tutulmustur. Donusumler sirasinda kutular da ayni geometrik donusume uygun sekilde yeniden hesaplanmistir.

## Ornek calistirma
```bash
python3 main.py --cli --mode benchmark \
  --source dataset/sample_faces_augmented/images \
  --gt dataset/sample_faces_augmented/labels/annotations.json \
  --algo both \
  --output results/sample_dataset_eval_augmented
```

## Uretilen ciktilar
Bu komut sonrasinda asagidaki dosyalar olusur:
- `comparison.png`
- `fps_series.png`
- `summary.txt`
- `raw_metrics.csv`
- `evaluation_summary.md`
- `evaluation_summary.json`

