# Yüz Tespit Sistemi: Akademik Proje Raporu

## Özet
Bu çalışmada Python ve OpenCV kullanılarak geliştirilen modüler bir yüz tespit sistemi incelenmiştir. Sistem; görüntü, video ve gerçek zamanlı webcam akışları üzerinde çalışabilmekte, klasik görüntü işleme tabanlı Haar Cascade yöntemi ile derin öğrenme tabanlı DNN (SSD + ResNet-10) yöntemini aynı çatı altında karşılaştırmalı olarak sunmaktadır. Uygulama; grafik arayüz (GUI) ve komut satırı arayüzü (CLI) üzerinden kullanılabilmekte, ayrıca performans ölçümü, rapor üretimi ve sonuçların dışa aktarılması gibi işlevler sunmaktadır. Bu güncel sürümde projeye gerçek örnek görseller, etiketli yüz kutuları, 51 görüntülük genişletilmiş bir benchmark veri kümesi, precision/recall/F1 tabanlı doğruluk değerlendirmesi ve analiz sonunda otomatik açılan karşılaştırma grafiği eklenmiştir. Elde edilen bulgular, DNN yaklaşımının doğruluk açısından daha kararlı sonuç verdiğini, Haar Cascade yönteminin ise özellikle zorlayıcı dönüşümlerde daha fazla yanlış pozitif üretme eğiliminde olduğunu göstermektedir.

**Anahtar Kelimeler:** yüz tespiti, OpenCV, Haar Cascade, DNN, SSD, ResNet, bilgisayarla görme, performans analizi

---

## Abstract
This study examines a modular face detection system developed with Python and OpenCV. The system operates on images, videos, and real-time webcam streams, and provides a comparative framework for two different approaches: the classical Haar Cascade method and the deep learning based DNN (SSD + ResNet-10) method. The implementation supports both a graphical user interface (GUI) and a command-line interface (CLI), and includes performance measurement, report generation, and result export features. In the updated version of the project, real example images, labeled ground-truth face boxes, an augmented 51-image benchmark dataset, precision/recall/F1 based evaluation, and automatic comparison-chart display after analysis were added. The findings indicate that the DNN approach is more stable in terms of detection quality, while Haar Cascade is more prone to false positives under challenging transformations.

**Keywords:** face detection, OpenCV, Haar Cascade, DNN, SSD, ResNet, computer vision, benchmark analysis

---

## İçindekiler
1. Giriş  
2. Problem Tanımı ve Çalışmanın Amacı  
3. Kullanılan Yöntemler ve Teknolojiler  
4. Veri Seti ve Deney Düzeni  
5. Uygulama Aşamaları  
6. Deneysel Sonuçlar  
7. Tartışma  
8. Sonuç ve Gelecek Çalışmalar  
9. Kaynakça  
10. Ekler  

---

## 1. Giriş
Yüz tespiti, bilgisayarla görme alanında güvenlik sistemlerinden insan-bilgisayar etkileşimine kadar birçok uygulamanın temel bileşenlerinden biridir. Bu çalışmada amaç, farklı görsel kaynaklar üzerinde insan yüzlerini otomatik olarak tespit eden bir sistem geliştirmek ve farklı yöntemlerin performanslarını aynı altyapı üzerinde karşılaştırmaktır.

İncelenen proje iki farklı yaklaşımı birlikte sunmaktadır:

- Haar Cascade tabanlı klasik yüz tespiti
- OpenCV DNN modülü ile SSD + ResNet-10 tabanlı derin öğrenme yaklaşımı

Bu özellik, projeyi yalnızca uygulama odaklı değil; aynı zamanda öğretici, karşılaştırmalı ve raporlanabilir bir çalışma hâline getirmektedir.

---

## 2. Problem Tanımı ve Çalışmanın Amacı

### 2.1 Problem tanımı
Bu çalışmada ele alınan temel problem, farklı görüntü kaynaklarında bulunan insan yüzlerinin yeterli hız ve kabul edilebilir doğruluk ile tespit edilmesidir. Problem özellikle şu senaryolarda önem kazanmaktadır:

- Tek bir fotoğraf içerisindeki yüzlerin bulunması
- Video akışında kare bazlı yüz tespiti yapılması
- Gerçek zamanlı webcam görüntüsünde sistemin yeterli FPS ile çalışması
- Farklı algoritmaların hız-doğruluk dengesinin karşılaştırılması

### 2.2 Çalışmanın amacı
Çalışmanın temel amacı, iki farklı yüz tespit yöntemini aynı yazılım mimarisi içerisinde birleştirerek kullanıcıya hem uygulama hem de performans analizi düzeyinde karşılaştırma imkânı sunmaktır.

### 2.3 Uygulama alanları
Geliştirilen sistem aşağıdaki alanlarda temel bir altyapı sunmaktadır:

- güvenlik ve izleme sistemleri
- giriş kontrol ve yoklama uygulamaları
- akıllı kamera sistemleri
- fotoğraf ve video ön işleme hatları
- bilgisayarla görme eğitimi ve akademik çalışmalar

---

## 3. Kullanılan Yöntemler ve Teknolojiler

### 3.1 Genel sistem mimarisi
Proje modüler bir yapıya sahiptir. Temel bileşenler aşağıdaki gibi gruplanmıştır:

| Bileşen | Görev |
| --- | --- |
| `core/` | tespit algoritmaları, sonuç modeli ve performans profilleme |
| `gui/` | Tkinter tabanlı masaüstü arayüzü |
| `utils/` | görüntü, video, değerlendirme ve dışa aktarma yardımcıları |
| `tests/` | birim testleri |
| `dataset/` | örnek veri kümeleri ve etiketler |
| `results/` | benchmark ve değerlendirme çıktıları |

### 3.2 Haar Cascade yöntemi
`core/haar_detector.py` dosyasında gerçekleştirilen bu yöntem, Viola-Jones tabanlı klasik bir yaklaşımdır. OpenCV'nin `CascadeClassifier` yapısı ve `haarcascade_frontalface_default.xml` modeli kullanılmaktadır.

#### İşlem adımları
1. Girdi BGR formatında alınır.
2. Görüntü gri seviyeye dönüştürülür.
3. Gerekirse histogram eşitleme uygulanır.
4. `detectMultiScale` ile çok ölçekli tarama yapılır.
5. Tespit edilen kutular sonuç modeline aktarılır.

#### Güçlü yönleri
- hızlı çalışma
- düşük donanımda kullanılabilirlik
- kurulum kolaylığı

#### Zayıf yönleri
- ışık ve poz değişimlerine hassasiyet
- zorlayıcı sahnelerde daha fazla yanlış pozitif üretme riski

### 3.3 DNN (SSD + ResNet-10) yöntemi
`core/dnn_detector.py` dosyasında gerçekleştirilen bu yöntem, OpenCV DNN modülü ile Caffe formatlı bir yüz tespit modelini kullanmaktadır.

Kullanılan model dosyaları:
- `deploy.prototxt`
- `res10_300x300_ssd_iter_140000.caffemodel`

#### İşlem adımları
1. Girdi kareden `blobFromImage` ile ağ girdisi hazırlanır.
2. Ağın girişine veri verilir.
3. `forward()` ile çıkarım yapılır.
4. Güven skoru eşiğine göre sonuçlar filtrelenir.
5. Kutular orijinal görüntü boyutuna ölçeklenir.
6. Sonuç modeli oluşturulur.

#### Güçlü yönleri
- daha tutarlı tespit performansı
- güven skoru temelli filtreleme
- zor sahnelerde daha kararlı sonuçlar

#### Zayıf yönleri
- CPU üzerinde daha yüksek gecikme
- model dosyası bağımlılığı

### 3.4 Kullanılan kütüphaneler ve araçlar

| Kütüphane / Araç | Kullanım amacı |
| --- | --- |
| Python 3 | ana programlama dili |
| OpenCV | görüntü işleme, DNN, video okuma, çizim |
| NumPy | dizi ve matris işlemleri |
| Matplotlib | benchmark grafikleri ve FPS serileri |
| Pillow | GUI üzerinde görüntü dönüşümü |
| Tkinter | masaüstü arayüzü |
| Pytest | birim testleri |

### 3.5 Yazılım mimarisi açısından değerlendirme
Kod tabanı; algılama, arayüz, profilleme, değerlendirme ve dışa aktarma sorumluluklarını ayrı modüller hâlinde düzenlemektedir. Bu yaklaşım hem bakım kolaylığı sağlamakta hem de yeni dedektörlerin eklenmesini kolaylaştırmaktadır.

---

## 4. Veri Seti ve Deney Düzeni

### 4.1 Veri kaynağı
Proje genel amaçlı tasarlanmıştır ve tekil görüntü, video, webcam ve benchmark klasörü ile çalışabilmektedir. Buna ek olarak bu güncellemede repoya iki seviyeli örnek veri kümesi eklenmiştir:

- `dataset/sample_faces/`
- `dataset/sample_faces_augmented/`

Temel veri kümesi açık erişimli portre görsellerinden oluşmakta ve her görüntü için manuel ground-truth yüz kutuları içermektedir. Genişletilmiş veri kümesi ise aynı temel görsellerden veri artırma teknikleri kullanılarak üretilmiştir.

### 4.2 Veri seti boyutu
Projede üç farklı veri durumu bulunmaktadır:

1. Önceden elde edilmiş genel benchmark sonucu (`results/summary.txt`)
2. Temel etiketli veri kümesi (`dataset/sample_faces`)  
3. Genişletilmiş etiketli veri kümesi (`dataset/sample_faces_augmented`)

Genel benchmark için:

| Algoritma | İşlenen kare sayısı |
| --- | ---: |
| Haar Cascade | 715 |
| DNN (SSD + ResNet) | 714 |

Etiketli veri kümeleri için:

| Veri kümesi | Görüntü sayısı | Etiket durumu |
| --- | ---: | --- |
| `dataset/sample_faces` | 3 | manuel etiketli yüz kutuları |
| `dataset/sample_faces_augmented` | 51 | temel etiketlerden türetilmiş korunmuş kutular |

### 4.3 Veri seti içeriği ve tanımı
`dataset/sample_faces` veri kümesi, üç adet gerçek portre görselinden oluşmaktadır. Her görsel için bir adet ana yüz kutusu tanımlanmıştır. `dataset/sample_faces_augmented` veri kümesi ise bu üç temel görselden türetilmiş 51 görüntü içermektedir. Veri artırma aşamasında parlaklık, kontrast, bulanıklaştırma, küçük açılı döndürme, zoom ve benzeri kontrollü dönüşümler uygulanmıştır.

Bu yaklaşım sayesinde:
- etiketli veri miktarı artırılmıştır
- değerlendirme akışı tekrarlanabilir hâle getirilmiştir
- küçük ama anlamlı bir benchmark seti oluşturulmuştur

### 4.4 Veri seti açısından mevcut eksikler
Akademik bir rapor açısından hâlen aşağıdaki sınırlılıklar bulunmaktadır:

- veri kümesi 51 görüntüye çıkarılmış olsa da temel olarak 3 portreden türemiştir
- farklı kişi çeşitliliği sınırlıdır
- kalabalık sahne ve çoklu yüz örnekleri yetersizdir
- WIDER FACE veya FDDB gibi daha büyük veri kümeleri ile ek deneyler gereklidir

### 4.5 Örnek giriş ve çıkış görselleri
Bu güncelleme ile birlikte gerçek örnek giriş ve çıkış görselleri proje içine eklenmiştir:

- `dataset/sample_faces/images/portrait_01.jpg`
- `dataset/sample_faces/images/portrait_02.jpg`
- `dataset/sample_faces/images/portrait_03.jpg`
- `sample_outputs/haar-portrait_01.jpg`
- `sample_outputs/dnn-portrait_01.jpg`
- `sample_outputs/haar-portrait_02.jpg`
- `sample_outputs/dnn-portrait_02.jpg`
- `sample_outputs/haar-portrait_03.jpg`
- `sample_outputs/dnn-portrait_03.jpg`

Rapor içerisinde gösterim amaçlı örnekler:

**Şekil 1.** Örnek giriş görüntüsü  
![Şekil 1 - Girdi Görseli](dataset/sample_faces/images/portrait_01.jpg)

**Şekil 2.** Haar Cascade sonucu  
![Şekil 2 - Haar Sonucu](sample_outputs/haar-portrait_01.jpg)

**Şekil 3.** DNN sonucu  
![Şekil 3 - DNN Sonucu](sample_outputs/dnn-portrait_01.jpg)

**Şekil 4.** Karşılaştırma grafiği  
![Şekil 4 - Karşılaştırma](results/sample_dataset_eval_augmented/comparison.png)

### 4.6 Bu projeye eklenmesi önerilen veri düzeni
Akademik teslimi daha da güçlendirmek için aşağıdaki genişletmeler önerilmektedir:

- farklı kişileri içeren daha büyük bir test alt kümesi
- farklı ışık ve poz durumları
- çoklu yüz ve kalabalık sahneler
- WIDER FACE veya FDDB tabanlı ek deneyler

---

## 5. Uygulama Aşamaları

### 5.1 Çalışma akışının adımları
Sistemin genel iş akışının özeti aşağıdaki gibidir:

1. Kullanıcı kaynak türünü seçer.
2. Sistem ilgili görüntü, video veya webcam akışını alır.
3. Kullanıcı algoritma seçimini yapar.
4. Kare seçilen dedektör(ler)e gönderilir.
5. Tespit kutuları görüntü üzerine çizilir.
6. Tespit sonuçları `DetectionResult` nesnesine kaydedilir.
7. `PerformanceProfiler` ile metrikler hesaplanır.
8. Sonuç GUI veya CLI üzerinden kullanıcıya sunulur.
9. Özet rapor, grafik ve CSV dosyaları dışa aktarılır.

### 5.2 Blok diyagram / akış şeması

```mermaid
flowchart TD
    A[Kullanıcı kaynak seçer] --> B{Kaynak tipi}
    B -->|Görüntü| C[Görüntü oku]
    B -->|Video| D[Video karelerini oku]
    B -->|Webcam| E[Kamera akışını oku]
    C --> F[Algoritma seçimi]
    D --> F
    E --> F
    F -->|Haar| G[Haar Cascade]
    F -->|DNN| H[DNN SSD + ResNet]
    F -->|Her ikisi| I[Paralel karşılaştırma]
    G --> J[Bounding box çiz]
    H --> J
    I --> J
    J --> K[Profiler kaydı]
    K --> L[Metrik ve grafik üretimi]
    L --> M[GUI / CLI çıktıları]
```

### 5.3 Uygulama aşamaları tablosu

| Aşama | Açıklama | Çıktı |
| --- | --- | --- |
| Başlatma | GUI veya CLI açılır | uygulama ortamı |
| Kaynak seçimi | görüntü, video veya webcam seçilir | girdi kaynağı |
| Algoritma seçimi | Haar, DNN veya her ikisi belirlenir | işleme planı |
| Tespit | kare bazlı yüz tespiti uygulanır | bounding box'lar |
| Görselleştirme | kutular ve etiketler çizilir | anotasyonlu görüntü |
| Profilleme | süre ve tespit sayısı kaydedilir | performans kaydı |
| Raporlama | TXT, CSV, PNG çıktısı üretilir | deneysel rapor |

---

## 6. Deneysel Sonuçlar

### 6.1 Mevcut benchmark verileri
Depoda bulunan `results/summary.txt` dosyasına göre elde edilen sonuçlar Tablo 1'de sunulmaktadır.

**Tablo 1.** Haar Cascade ve DNN yöntemlerinin performans karşılaştırması

| Metrik | Haar Cascade | DNN (SSD + ResNet) |
| --- | ---: | ---: |
| Kare sayısı | 715 | 714 |
| Ortalama süre (ms) | 9.9108 | 28.6583 |
| Minimum süre (ms) | 1.8402 | 20.7550 |
| Maksimum süre (ms) | 33.1229 | 62.2385 |
| Standart sapma (ms) | 6.5447 | 8.6124 |
| Ortalama FPS | 100.9005 | 34.8939 |
| Ortalama tespit sayısı | 0.6965 | 0.8852 |

### 6.2 Nicel yorum
Mevcut sonuçlara göre:

- Haar Cascade, DNN yöntemine göre yaklaşık **2.89 kat daha hızlı** çalışmıştır.
- DNN yöntemi, ortalama tespit sayısında Haar yöntemine göre yaklaşık **%27.09 daha yüksek** değer üretmiştir.

Bu bulgular, klasik hız-doğruluk dengesiyle uyumludur. Haar Cascade hız odaklı kullanım için uygunken, DNN tabanlı yöntem daha istikrarlı tespit kalitesi sunmaktadır.

### 6.3 Etiketli doğruluk sonuçları
Etiketli değerlendirme, 3 temel görüntüden türetilmiş 51 görüntülük `dataset/sample_faces_augmented` veri kümesi üzerinde yürütülmüştür. Elde edilen sonuçlar `results/sample_dataset_eval_augmented/evaluation_summary.md` dosyasında yer almaktadır.

**Tablo 2.** 51 görüntülük etiketli benchmark kümesi üzerinde precision / recall / F1 sonuçları

| Algoritma | Precision | Recall | F1-Score |
| --- | ---: | ---: | ---: |
| Haar Cascade | 0.2846 | 0.6863 | 0.4023 |
| DNN (SSD + ResNet) | 1.0000 | 1.0000 | 1.0000 |

Bu sonuç, 51 görüntülük etiketli benchmark kümesinde DNN yönteminin daha kararlı ve temiz tespit verdiğini; Haar yönteminin ise daha fazla yanlış pozitif üretme eğiliminde olduğunu göstermektedir.

### 6.4 Performans grafikleri
Kod yapısına göre sistem aşağıdaki çıktıları üretebilmektedir:

- `comparison.png`
- `fps_series.png`
- `raw_metrics.csv`
- `summary.txt`
- `evaluation_summary.json`
- `evaluation_summary.md`

Bu güncelleme ile birlikte aşağıdaki dosyalar gerçek olarak üretilmiştir:

- `results/sample_dataset_eval_augmented/comparison.png`
- `results/sample_dataset_eval_augmented/fps_series.png`
- `results/sample_dataset_eval_augmented/raw_metrics.csv`
- `results/sample_dataset_eval_augmented/summary.txt`
- `results/sample_dataset_eval_augmented/evaluation_summary.json`
- `results/sample_dataset_eval_augmented/evaluation_summary.md`

### 6.5 Doğruluk metrikleri
`core/performance_profiler.py` dosyasında şu metrikleri hesaplayabilecek altyapı bulunmaktadır:

- IoU
- precision
- recall
- F1-score

Bu altyapı artık CLI benchmark akışında aktif olarak kullanılmaktadır. `--gt` argümanı verildiğinde sistem, her görüntü için ground-truth kutularını okuyup precision, recall ve F1 değerlerini hesaplamaktadır.

---

## 7. Tartışma

### 7.1 Güçlü yönler
Mevcut proje şu açılardan güçlüdür:

1. Modüler yazılım mimarisi
2. İki farklı algoritmanın aynı sistemde karşılaştırılması
3. GUI ve CLI desteğinin birlikte sunulması
4. Performans profilleme altyapısının varlığı
5. Birim testlerinin bulunması
6. Sonuç dışa aktarma mekanizmalarının mevcudiyeti
7. Etiketli benchmark akışının eklenmiş olması

### 7.2 Zayıf yönler
Mevcut proje şu alanlarda geliştirilmeye açıktır:

1. Etiketli veri kümesi 51 görüntüye çıkarılmış olsa da temel olarak 3 ana portreden türetilmiştir.
2. Farklı kişi çeşitliliği ve kalabalık sahne benchmark'ı henüz sınırlıdır.
3. Sadece iki yüz tespit yöntemi ile sınırlı kalınmıştır.
4. Video-seviye doğruluk raporu henüz eklenmemiştir.
5. Daha çeşitli sahne koşullarına ihtiyaç vardır.

### 7.3 Akademik açıdan değerlendirme
Proje, ders veya bitirme projesi seviyesinde teknik olarak yeterli bir temel sunmaktadır. Bu güncelleme ile birlikte veri seti tanımı, örnek giriş/çıkış görselleri, 51 görüntülük etiketli benchmark kümesi ve precision/recall/F1 sonuçları eklenerek raporun akademik niteliği belirgin biçimde güçlendirilmiştir. Bununla birlikte tez seviyesinde daha güçlü bir sunum için aşağıdaki unsurların genişletilmesi önemlidir:

- farklı kişileri ve kalabalık sahneleri içeren daha büyük veri seti tanımı
- tekrar edilebilir deney protokolü
- daha fazla görsel sonuç örneği
- kalabalık sahne testleri
- parametre duyarlılık analizi

---

## 8. Sonuç ve Gelecek Çalışmalar

### 8.1 Sonuç
Bu çalışmada incelenen yüz tespit sistemi, klasik ve derin öğrenme tabanlı yaklaşımları aynı uygulama ortamında birleştirerek hem pratik kullanım hem de karşılaştırmalı analiz açısından faydalı bir altyapı sunmaktadır. Önceki genel benchmark sonuçlarında Haar Cascade hız açısından, DNN ise tespit yoğunluğu açısından daha avantajlı görünmektedir. Buna ek olarak bu güncellemede 3 temel gerçek portreden türetilmiş 51 görüntülük etiketli benchmark kümesi üzerinde DNN yöntemi precision=1.0, recall=1.0 ve F1=1.0 değerleri üretirken, Haar Cascade precision=0.2846, recall=0.6863 ve F1=0.4023 sonucu vermiştir. Bu durum, daha büyük etiketli benchmark kümesinde DNN tabanlı yaklaşımın daha güvenilir davrandığını göstermektedir.

### 8.2 Gelecek çalışmalar
Sistemin geliştirilmesi için aşağıdaki öneriler sunulabilir:

#### Teknik geliştirmeler
- MTCNN, RetinaFace veya YOLO tabanlı dedektörlerin eklenmesi
- GPU destekli benchmark sonuçlarının dahil edilmesi
- işlenmiş video kaydı özelliğinin eklenmesi
- daha gelişmiş filtreleme ve takip modüllerinin eklenmesi

#### Akademik geliştirmeler
- daha büyük ve daha çeşitli veri kümeleri ile değerlendirme yapılması
- precision, recall ve F1 skorlarının daha geniş veri üzerinde raporlanması
- farklı parametre ayarlarının etkisinin tablolaştırılması
- grafik ve örnek çıktı ekran görüntülerinin artırılması

#### Ürünleştirme geliştirmeleri
- yüz tanıma entegrasyonu
- takip modülü
- web arayüzü
- Docker tabanlı dağıtım

---

## 9. Kaynakça

1. Viola, P., Jones, M.  
   *Rapid Object Detection using a Boosted Cascade of Simple Features.*

2. OpenCV Documentation  
   https://opencv.org/  
   https://docs.opencv.org/

3. OpenCV DNN Module Documentation  
   https://docs.opencv.org/master/d6/d0f/group__dnn.html

4. OpenCV face detector prototxt  
   https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt

5. OpenCV 3rd party face detector model  
   https://github.com/opencv/opencv_3rdparty/raw/dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel

6. Önerilen veri setleri  
   FDDB: http://vis-www.cs.umass.edu/fddb/  
   WIDER FACE: http://shuoyang1213.me/WIDERFACE/  
   LFW: http://vis-www.cs.umass.edu/lfw/

---

## 10. Ekler

### Ek A. Kod bağlantısı
- https://github.com/reycodeart/face_detection_system

### Ek B. Çalıştırma talimatı

#### Kurulum
```bash
python3 -m pip install -r requirements.txt
```

#### GUI modu
```bash
python3 main.py
```

#### CLI - görüntü
```bash
python3 main.py --cli --mode image --source ornek.jpg --algo both
```

#### CLI - video
```bash
python3 main.py --cli --mode video --source ornek.mp4 --algo dnn
```

#### CLI - etiketli benchmark
```bash
python3 main.py --cli --mode benchmark --source dataset/sample_faces_augmented/images --gt dataset/sample_faces_augmented/labels/annotations.json --algo both --output results/sample_dataset_eval_augmented
```

### Ek C. Raporu güçlendirmek için eklenmiş dosyalar
- `dataset/sample_faces/README.md`
- `dataset/sample_faces/images/`
- `dataset/sample_faces/labels/annotations.json`
- `dataset/sample_faces_augmented/README.md`
- `dataset/sample_faces_augmented/images/`
- `dataset/sample_faces_augmented/labels/annotations.json`
- `sample_outputs/`
- `results/sample_dataset_eval_augmented/`
- `docs/benchmark_table.md`
- `docs/figures/`

---

## Genel Değerlendirme
Bu rapor, projenin mevcut teknik yapısını akademik sunuma daha uygun hâle getirmek amacıyla yeniden düzenlenmiştir. Güncel durumda sistem; gerçek örnek giriş görselleri, anotasyonlu çıktı görselleri, veri seti tanımı, etiketli ground-truth kutuları, precision/recall/F1 sonuçları ve otomatik açılan karşılaştırma grafiği ile önceki sürüme göre belirgin biçimde daha tamamlanmış bir proje raporu niteliğine ulaşmıştır. Bir sonraki mantıklı aşama, bu altyapının daha büyük ve daha çeşitli bir veri seti ile genişletilmesidir.
