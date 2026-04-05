# Sample Faces Augmented Dataset

Bu klasör, `dataset/sample_faces` içindeki 3 temel gerçek portre görüntüsünden üretilmiş, **51 görüntülük etiketli** genişletilmiş veri kümesini içerir.

## Amaç
- etiketli veri miktarını artırmak
- benchmark sonucunu daha anlamlı hâle getirmek
- aynı temel görüntüler üzerinde kontrollü veri artırma uygulamak
- precision / recall / F1 değerlerini daha geniş bir test seti üzerinde raporlamak

## Klasör yapısı
- `images/`: artırılmış görüntüler
- `labels/annotations.json`: tüm görüntüler için ground-truth kutular

## Veri miktarı
- temel görüntü sayısı: 3
- üretilen toplam etiketli görüntü sayısı: 51

## Uygulanan veri artırma türleri
Her temel görüntü için aşağıdaki kontrollü dönüşümler uygulanmıştır:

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
Tüm kutular `(x, y, w, h)` formatında tutulmuştur. Dönüşümler sırasında kutular da aynı geometrik dönüşüme uygun şekilde yeniden hesaplanmıştır.

## Örnek çalıştırma
```bash
python3 main.py --cli --mode benchmark \
  --source dataset/sample_faces_augmented/images \
  --gt dataset/sample_faces_augmented/labels/annotations.json \
  --algo both \
  --output results/sample_dataset_eval_augmented
```

## Üretilen çıktılar
Bu komut sonrasında aşağıdaki dosyalar oluşur:

- `comparison.png`
- `fps_series.png`
- `summary.txt`
- `raw_metrics.csv`
- `evaluation_summary.md`
- `evaluation_summary.json`
