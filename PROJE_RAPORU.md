# Proje Analiz ve Değerlendirme Raporu

## 1. Problem Tanımı

### Projenin amacı
Bu projenin temel amacı, görüntü, video ve gerçek zamanlı webcam akışları üzerinde insan yüzlerini otomatik olarak tespit eden bir sistem geliştirmektir. Proje, yalnızca yüz tespiti yapmakla kalmayıp iki farklı yaklaşımı aynı sistem içinde sunarak bu yöntemlerin hız ve doğruluk açısından karşılaştırılmasını da hedeflemektedir.

Projede iki ana yöntem bulunmaktadır:

- **Haar Cascade**: Klasik, daha hafif ve hızlı çalışan yöntem
- **DNN (SSD + ResNet-10)**: Daha modern, derin öğrenme tabanlı yöntem

Bu yaklaşım sayesinde proje hem eğitim amaçlı hem de uygulamaya dönük bir karşılaştırma sistemi haline gelmiştir.

### Çözülmek istenen problem
Çözülmek istenen temel problem, farklı görsel kaynaklar üzerinde yüzlerin güvenilir ve yeterince hızlı bir şekilde tespit edilmesidir. Bu problem özellikle şu alt başlıklarda önemlidir:

- Bir görüntü içindeki yüzlerin bulunması
- Video akışında yüzlerin kare bazlı tespit edilmesi
- Gerçek zamanlı kullanımda sistemin yeterli FPS ile çalışması
- Farklı algoritmaların avantaj ve dezavantajlarının ölçülmesi

Proje, klasik yöntem ile derin öğrenme tabanlı yöntemi aynı arayüzde sunarak "hangi durumda hangi algoritma daha uygun" sorusuna da cevap üretmektedir.

### Uygulama alanı
Bu proje aşağıdaki alanlarda kullanılabilecek bir temel sunmaktadır:

- Güvenlik ve izleme sistemleri
- Akıllı kamera uygulamaları
- Yoklama / giriş kontrol sistemleri
- İnsan-bilgisayar etkileşimi
- Fotoğraf ve video ön işleme sistemleri
- Akademik amaçlı görüntü işleme ve bilgisayarla görme çalışmaları

---

## 2. Kullanılan Yöntemler

### Kullanılan görüntü işleme teknikleri
Projede iki farklı yüz tespit yaklaşımı kullanılmıştır:

#### 2.1 Haar Cascade
`core/haar_detector.py` dosyasında uygulanmıştır.

Bu yöntem, Viola-Jones yaklaşımına dayalı klasik bir yüz tespit yöntemidir. OpenCV'nin hazır sunduğu `haarcascade_frontalface_default.xml` modeli kullanılmaktadır.

Kullanılan işlemler:

- BGR -> gri seviye dönüşümü
- İsteğe bağlı histogram eşitleme
- Çok ölçekli tarama (`detectMultiScale`)
- Minimum komşu ve ölçek faktörü ile filtreleme

Avantajları:

- Hızlı çalışır
- Düşük donanımda daha uygundur
- Kurulumu kolaydır

Dezavantajları:

- Işık değişimlerine daha hassastır
- Yüz açısı değiştiğinde performans düşebilir
- Karmaşık sahnelerde yanlış/eksik tespit görülebilir

#### 2.2 DNN (SSD + ResNet-10)
`core/dnn_detector.py` dosyasında uygulanmıştır.

Bu yöntem OpenCV DNN modülü ile Caffe formatındaki yüz tespit modelini kullanır:

- `deploy.prototxt`
- `res10_300x300_ssd_iter_140000.caffemodel`

Kullanılan işlemler:

- Girdi görüntüsünden blob üretimi (`cv2.dnn.blobFromImage`)
- SSD tabanlı ağ ile ileri besleme (`forward`)
- Güven skoru eşiğine göre kutu filtreleme
- Görüntü boyutuna göre bounding box ölçekleme

Avantajları:

- Haar Cascade'e göre daha yüksek doğruluk sağlar
- Daha zor sahnelerde daha tutarlı sonuç verir
- Güven skoru ile tespit kalitesi izlenebilir

Dezavantajları:

- Daha yüksek işlem maliyetine sahiptir
- CPU üzerinde daha yavaş çalışır
- Model dosyaları gerektirir

### Algoritma adımları

#### Ortak işlem akışı
1. Kaynak seçilir:
   - görüntü
   - video
   - webcam
2. Kullanıcı algoritmayı seçer:
   - Haar Cascade
   - DNN
   - Her ikisi
3. Seçilen kare sisteme alınır
4. İlgili dedektörler kareyi işler
5. Tespit kutuları görüntü üzerine çizilir
6. Çıkarım süresi ve yüz sayısı kaydedilir
7. Sonuç GUI'de veya CLI çıktısında gösterilir
8. İstatistikler, grafikler ve özet rapor üretilir

#### Haar algoritma akışı
1. Girdi görüntüsü alınır
2. Gri seviyeye çevrilir
3. Gerekirse histogram eşitleme uygulanır
4. `detectMultiScale` ile yüz bölgeleri aranır
5. Tespit edilen yüzler `(x, y, w, h)` formatında saklanır
6. Sonuç `DetectionResult` nesnesine dönüştürülür

#### DNN algoritma akışı
1. Girdi görüntüsü alınır
2. 300x300 giriş boyutuna uygun blob oluşturulur
3. Ağın girişine verilir
4. `forward()` ile çıkarım yapılır
5. Güven skoru eşik altında kalan sonuçlar elenir
6. Kalan kutular görüntü boyutuna uyarlanır
7. Sonuç `DetectionResult` nesnesine dönüştürülür

### Kullanılan kütüphaneler ve araçlar
`requirements.txt` ve kod yapısına göre kullanılan temel teknolojiler:

- **Python 3.x**
- **OpenCV (`opencv-python`)**
  - Haar Cascade
  - DNN modülü
  - görüntü/video okuma-yazma
  - çizim ve ön işleme
- **NumPy**
  - görüntü matrisleri
  - sayısal işlemler
- **Matplotlib**
  - performans karşılaştırma grafikleri
  - FPS zaman serisi grafikleri
- **Pillow**
  - Tkinter arayüzünde görüntü gösterimi
- **Tkinter**
  - masaüstü GUI arayüzü
- **Pytest**
  - birim test altyapısı

Araçlar ve yapı bileşenleri:

- CLI tabanlı kullanım (`main.py`)
- GUI tabanlı kullanım (`gui/app.py`)
- Profilleme ve metrik motoru (`core/performance_profiler.py`)
- Sonuç veri modeli (`core/result_model.py`)
- Dışa aktarma araçları (`utils/export_utils.py`)

---

## 3. Veri Seti

### Veri setinin kaynağı
Depo içinde sabitlenmiş bir veri seti klasörü bulunmamaktadır. Proje, tasarım olarak dışarıdan verilen kaynaklarla çalışacak biçimde geliştirilmiştir:

- Tekil görüntü dosyası
- Video dosyası
- Webcam akışı
- Benchmark modunda klasör içindeki görüntüler

Bu nedenle mevcut proje, belirli bir gömülü veri setine bağlı olmaktan çok **genel amaçlı yüz tespit platformu** gibi davranmaktadır.

DNN modeli için kullanılan ön eğitimli yüz tespit ağı kaynakları:

- OpenCV resmi örnek deposu: `deploy.prototxt`
- OpenCV 3rd party modeli: `res10_300x300_ssd_iter_140000.caffemodel`

### Veri seti boyutu
Depodaki `results/summary.txt` dosyasına göre test/deney sürecinde yaklaşık aşağıdaki büyüklükte veri işlenmiştir:

- **Haar Cascade:** 715 frame
- **DNN (SSD+ResNet):** 714 frame

Bu bilgi, sistemin en az bir video/akış üzerinde performans değerlendirmesine tabi tutulduğunu göstermektedir. Ancak:

- görüntülerin tam kaynağı,
- kaç farklı video veya fotoğraf kullanıldığı,
- veri çeşitliliği,
- etiketli ground truth bilgisi

repo içinde açık biçimde belgelenmemiştir.

### Veri örnekleri
Repo içinde doğrudan veri örnekleri veya örnek giriş görselleri bulunmamaktadır. Bu nedenle rapor açısından mevcut durum şu şekildedir:

- **Mevcut:** Sonuç özeti (`results/summary.txt`)
- **Eksik:** Örnek giriş görüntüleri
- **Eksik:** Tespit sonrası çıktı görselleri
- **Eksik:** Veri setine ait örnek ekran görüntüleri

### Bu bölüme eklenmesi önerilenler
Raporun daha güçlü olması için aşağıdakiler eklenebilir:

1. `sample_inputs/` klasörü
   - 3-5 adet örnek yüz görüntüsü
   - farklı ışık, açı ve kişi sayısına sahip örnekler
2. `sample_outputs/` klasörü
   - Haar sonucu
   - DNN sonucu
   - karşılaştırmalı sonuç görselleri
3. Veri kaynağı bilgisi
   - Kullanıldıysa FDDB, WIDER FACE, LFW veya kişisel veri seti belirtilmeli
4. Etiketli veri varsa
   - precision / recall / F1 sonuçları gerçek anlamda hesaplanabilir

---

## 4. Uygulama Aşamaları

### Projenin adım adım çalışma süreci

#### A. Başlatma
- Kullanıcı `python main.py` ile GUI modunu başlatır
- veya `python main.py --cli ...` ile komut satırından çalıştırır

#### B. Kaynak seçimi
Sistem üç tür kaynağı destekler:

- Görüntü dosyası
- Video dosyası
- Webcam

#### C. Algoritma seçimi
Kullanıcı GUI üzerinden veya CLI argümanları ile şu seçeneklerden birini belirler:

- Haar Cascade
- DNN (SSD+ResNet)
- Her ikisi

#### D. Tespit işlemi
- Kare dedektöre gönderilir
- Dedektör `DetectionResult` nesnesi üretir
- Bounding box ve etiketler çizilir
- Sonuçlar profiler'a kaydedilir

#### E. Performans ölçümü
Profiler şu verileri toplar:

- çıkarım süresi
- ortalama FPS
- minimum / maksimum süre
- standart sapma
- ortalama tespit sayısı
- varsa precision / recall / F1

#### F. Sonuçların sunulması
- GUI üzerinde anlık görsel sonuç
- özet metrik paneli
- `summary.txt`
- `raw_metrics.csv`
- `comparison.png`
- `fps_series.png`

### Blok diyagram / akış şeması

```mermaid
flowchart TD
    A[Kullanici Kaynak Secer] --> B{Kaynak Turu}
    B -->|Goruntu| C[Resim Oku]
    B -->|Video| D[Video Karelerini Oku]
    B -->|Webcam| E[Kamera Akisini Oku]

    C --> F[Algoritma Secimi]
    D --> F
    E --> F

    F -->|Haar| G[Haar Cascade Tespiti]
    F -->|DNN| H[DNN SSD ResNet Tespiti]
    F -->|Her Ikisi| I[Paralel Karsilastirma]

    G --> J[Bounding Box Ciz]
    H --> J
    I --> J

    J --> K[Profiler Kaydi]
    K --> L[Metrikler ve Grafikler]
    L --> M[GUI veya CLI Sonucu]
```

---

## 5. Deneysel Sonuçlar

### Çalışan sistem çıktıları
`results/summary.txt` dosyasında yer alan performans çıktıları:

#### Haar Cascade
- Frame sayısı: **715**
- Ortalama süre: **9.9108 ms**
- Min / Max süre: **1.8402 / 33.1229 ms**
- Standart sapma: **6.5447 ms**
- Ortalama FPS: **100.9005**
- Ortalama tespit sayısı: **0.6965**

#### DNN (SSD+ResNet)
- Frame sayısı: **714**
- Ortalama süre: **28.6583 ms**
- Min / Max süre: **20.755 / 62.2385 ms**
- Standart sapma: **8.6124 ms**
- Ortalama FPS: **34.8939**
- Ortalama tespit sayısı: **0.8852**

### Sonuçların yorumlanması
Bu değerlere göre:

- **Haar Cascade**, hız bakımından belirgin biçimde daha avantajlıdır.
- **DNN**, kare başına daha fazla yüz tespiti yapmış görünmektedir.
- DNN'in ortalama tespit sayısının daha yüksek olması, bazı sahnelerde daha duyarlı olduğunu düşündürmektedir.
- Gerçek zamanlı düşük donanım hedefleniyorsa Haar tercih edilebilir.
- Daha kaliteli ve kararlı tespit için DNN daha uygun görünmektedir.

### Örnek sonuç görüntüleri
Depo içinde doğrudan örnek çıktı görselleri görünmemektedir. Kod yapısından aşağıdaki çıktılar üretilebilmektedir:

- anotasyonlu sonuç görüntüsü
- performans karşılaştırma grafiği
- FPS zaman serisi grafiği

Raporu güçlendirmek için şunlar eklenmelidir:

- bir yüz bulunan örnek sonuç
- çoklu yüz bulunan örnek sonuç
- zorlu ışık koşulunda sonuç
- Haar ve DNN çıktılarının yan yana görsel karşılaştırması

### Varsa performans metrikleri
Projede yalnızca süre ve FPS değil, altyapı olarak aşağıdaki metrikler de desteklenmektedir:

- Precision
- Recall
- F1-score
- IoU tabanlı eşleştirme

Bu özellikler `core/performance_profiler.py` içinde yer almaktadır. Ancak repo içinde ground truth veri bulunmadığından bu metriklerin gerçek deney sonuçları henüz raporlanmamıştır.

---

## 6. Sonuç ve Yorum

### Elde edilen sonuçların değerlendirilmesi
Proje teknik olarak başarılı bir yüz tespit sistemi sunmaktadır. Özellikle şu yönleri dikkat çekicidir:

- Hem klasik hem modern yöntem aynı projede birleştirilmiş
- GUI ve CLI desteği bulunuyor
- Performans karşılaştırması yapılabiliyor
- Kod modüler biçimde organize edilmiş
- Sonuçlar dışa aktarılabiliyor
- Test dosyaları mevcut

Bu haliyle proje, ders projesi, bitirme projesi veya bilgisayarla görmeye giriş seviyesi bir akademik çalışma için iyi bir temel oluşturmaktadır.

### Sistemin güçlü yönleri
1. **Modüler mimari**
   - `core`, `gui`, `utils`, `tests` ayrımı temiz yapılmış
2. **İki algoritmanın birlikte sunulması**
   - karşılaştırmalı analiz için değerlidir
3. **GUI desteği**
   - teknik olmayan kullanıcılar için erişilebilirlik sağlar
4. **CLI desteği**
   - otomasyon ve benchmark kullanımına uygundur
5. **Performans profilleme altyapısı**
   - grafik, CSV ve özet rapor üretimi önemli bir artıdır
6. **Test altyapısı**
   - temel birim testleri mevcut

### Sistemin zayıf yönleri
1. **Sabit ve belgelenmiş veri seti yok**
   - akademik raporlama açısından eksiklik oluşturur
2. **Örnek çıktı görselleri repo içinde yer almıyor**
   - sonuçların görsel sunumu zayıf kalıyor
3. **Ground truth tabanlı doğruluk raporu eksik**
   - precision/recall/F1 pratikte kullanılmamış
4. **Yüz tespiti ile sınırlı**
   - yüz tanıma, takip, yaş/cinsiyet gibi üst seviye işlevler yok
5. **Model çeşitliliği sınırlı**
   - yalnızca Haar ve tek bir DNN modeli karşılaştırılıyor

### Gelecekte yapılabilecek geliştirmeler

#### Teknik geliştirmeler
- MTCNN, RetinaFace, YOLO tabanlı yüz dedektörleri eklenebilir
- GPU hızlandırmalı çalıştırma daha aktif hale getirilebilir
- Batch benchmark altyapısı genişletilebilir
- Video çıktısını işlenmiş biçimde kaydetme özelliği eklenebilir
- NMS (Non-Maximum Suppression) gibi ek filtreleme uygulanabilir

#### Akademik / raporlama geliştirmeleri
- Sabit bir veri seti seçilip detaylı deney tablosu oluşturulabilir
- Precision / Recall / F1 skorları gerçek etiketlerle hesaplanabilir
- Confusion benzeri özet tablolar eklenebilir
- Haar ve DNN için farklı eşik değerlerinin etkisi karşılaştırılabilir

#### Ürünleştirme geliştirmeleri
- Yüz takibi (tracking) eklenebilir
- Yüz tanıma modülü eklenebilir
- Kayıtlı kişi veritabanı entegrasyonu yapılabilir
- Web arayüzü veya mobil arayüz geliştirilebilir
- Docker desteği ve tek komutla kurulum eklenebilir

### Bu projeye doğrudan eklenebilecek öneriler
Kısa vadede en faydalı eklentiler:

1. `dataset/README.md`
   - kullanılan veri setinin kaynağı ve boyutu
2. `results/` içine örnek çıktı görselleri
3. `docs/flowchart.png` veya `mermaid` görselleştirmesi
4. gerçek doğruluk ölçümü için etiketli test seti
5. `comparison.png` ve `fps_series.png` dosyalarının örnek çıktıları
6. benchmark sonuçlarını tablo halinde veren ek bir markdown raporu

---

## 7. Kaynakça

### Kullanılan makaleler / yöntemsel arka plan
1. Viola, P., Jones, M.  
   **Rapid Object Detection using a Boosted Cascade of Simple Features**

2. SSD temelli yüz tespit yaklaşımı  
   OpenCV DNN örnek yüz dedektörü kaynakları

3. ResNet tabanlı derin öğrenme mimarileri

### Web kaynakları
- OpenCV resmi dokümantasyonu: https://opencv.org/
- OpenCV CascadeClassifier dokümantasyonu:
  https://docs.opencv.org/
- OpenCV DNN modülü:
  https://docs.opencv.org/master/d6/d0f/group__dnn.html

### Veri seti / model linkleri
- DNN `deploy.prototxt`:
  https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt
- DNN `res10_300x300_ssd_iter_140000.caffemodel`:
  https://github.com/opencv/opencv_3rdparty/raw/dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel

Önerilen veri setleri:

- FDDB: http://vis-www.cs.umass.edu/fddb/
- WIDER FACE: http://shuoyang1213.me/WIDERFACE/
- LFW: http://vis-www.cs.umass.edu/lfw/

---

## 8. Ekler

### Kod bağlantısı
Git deposu:

- https://github.com/reycodeart/face_detection_system

### Çalıştırma talimatı

#### Kurulum
```bash
pip install -r requirements.txt
```

#### GUI modu
```bash
python main.py
```

#### CLI - görüntü
```bash
python main.py --cli --mode image --source ornek.jpg --algo both
```

#### CLI - video
```bash
python main.py --cli --mode video --source ornek.mp4 --algo dnn
```

#### CLI - benchmark
```bash
python main.py --cli --mode benchmark --source images/ --algo both
```

### Parametreler
- `--algo`: `haar`, `dnn`, `both`
- `--output`: çıktı klasörü
- `--max_frames`: video modunda işlenecek maksimum kare sayısı
- `--dnn_conf`: DNN güven eşiği
- `--haar_scale`: Haar ölçek faktörü
- `--haar_neigh`: Haar minimum komşu değeri

---

## Genel Değerlendirme

Bu proje, yüz tespiti konusunda hem uygulamalı hem karşılaştırmalı bir çalışma ortaya koymaktadır. En güçlü tarafı, yalnızca bir dedektör sunmak yerine iki farklı yaklaşımı aynı çatı altında karşılaştırılabilir hale getirmesidir. Raporlama açısından en önemli eksik ise veri seti tanımının, örnek çıktı görsellerinin ve etiketli doğruluk analizinin repo içinde tam olarak belgelenmemiş olmasıdır.

Eğer bu proje bir ders ya da sunum için teslim edilecekse, bu rapora ek olarak aşağıdaki üç unsur mutlaka hazırlanmalıdır:

1. Örnek giriş ve çıkış görselleri
2. Kullanılan veri setinin net tanımı
3. Karşılaştırmalı sonuç tablosu ve grafik ekran görüntüleri

Bu üç ekleme ile proje raporu çok daha profesyonel ve tamamlanmış bir hale gelecektir.
