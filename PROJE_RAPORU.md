# Yuz Tespit Sistemi: Akademik Proje Raporu

## Ozet
Bu calismada Python ve OpenCV kullanilarak gelistirilmis moduler bir yuz tespit sistemi incelenmistir. Sistem; goruntu, video ve gercek zamanli webcam akislari uzerinde calisabilmekte; klasik goruntu isleme tabanli Haar Cascade yaklasimi ile derin ogrenme tabanli DNN (SSD + ResNet-10) yaklasimini ayni cati altinda karsilastirmali olarak sunmaktadir. Gelistirilen yapi, hem grafik arayuz (GUI) hem de komut satiri (CLI) uzerinden kullanilabilmekte; elde edilen ciktilar sure, FPS ve ortalama tespit sayisi gibi performans metrikleri ile raporlanabilmektedir. Projenin mevcut durumunda hiz acisindan Haar Cascade'in daha avantajli, tespit yogunlugu acisindan ise DNN tabanli yontemin daha guclu oldugu gozlenmistir. Bununla birlikte, sabit bir veri seti tanimi, etiketli dogrulama sonuclari ve ornek sonuc gorselleri eklenmesi halinde calisma akademik acidan daha guclu hale gelecektir.

**Anahtar Kelimeler:** yuz tespiti, OpenCV, Haar Cascade, DNN, SSD, ResNet, bilgisayarla gorme, performans analizi

---

## Abstract
This study analyzes a modular face detection system developed with Python and OpenCV. The system operates on images, videos, and real-time webcam streams, and compares a classical computer vision approach, Haar Cascade, with a deep learning based approach, DNN (SSD + ResNet-10), within the same architecture. The implementation supports both a graphical user interface (GUI) and a command-line interface (CLI), while reporting metrics such as inference time, FPS, and average detections per frame. Based on the currently available benchmark results, Haar Cascade provides a significant speed advantage, whereas the DNN-based method yields higher detection intensity. The study can be further strengthened academically by introducing a fixed dataset definition, labeled evaluation results, and real example outputs.

**Keywords:** face detection, OpenCV, Haar Cascade, DNN, SSD, ResNet, computer vision, benchmark analysis

---

## Icindekiler
1. Giris  
2. Problem Tanimi ve Calismanin Amaci  
3. Kullanilan Yontemler ve Teknolojiler  
4. Veri Seti ve Deney Duzeni  
5. Uygulama Asamalari  
6. Deneysel Sonuclar  
7. Tartisma  
8. Sonuc ve Gelecek Calismalar  
9. Kaynakca  
10. Ekler  

---

## 1. Giris
Bilgisayarla gorme alaninda yuz tespiti, guvenlik sistemlerinden insan-bilgisayar etkilesimine kadar pek cok uygulamanin temel bilesenlerinden biridir. Bu calismada amac, farkli kaynaklardan alinan goruntuler uzerinde insan yuzlerini otomatik olarak tespit eden bir sistem gelistirmek ve farkli yontemlerin performanslarini ayni altyapi uzerinde karsilastirmaktir.

Incelenen proje, klasik ve modern iki farkli yuz tespit paradigmasini ayni sistem icerisinde bulusturmaktadir:

- Haar Cascade tabanli klasik yuz tespiti
- OpenCV DNN modulu ile SSD + ResNet-10 tabanli derin ogrenme yaklasimi

Bu durum projeyi yalnizca uygulama odakli degil, ayni zamanda egitsel ve karsilastirmali bir calisma haline getirmektedir.

---

## 2. Problem Tanimi ve Calismanin Amaci

### 2.1 Problem tanimi
Calismada ele alinan temel problem, farkli goruntu kaynaklarinda bulunan insan yuzlerinin yeterli hiz ve kabul edilebilir tespit basarisi ile bulunmasidir. Bu problem, ozellikle asagidaki senaryolarda on plana cikmaktadir:

- Tek bir fotograf icerisindeki yuzlerin konumunun bulunmasi
- Video akisi boyunca kare bazli yuz tespiti
- Gercek zamanli kamera girdisinde yeterli FPS ile isleyebilme
- Farkli algoritmalarin hiz-dogruluk dengesinin karsilastirilmasi

### 2.2 Calismanin amaci
Calismanin temel amaci, iki farkli yuz tespit yontemini ayni yazilim mimarisi icerisinde birlestirmek ve kullaniciya hem uygulama hem de performans analizi seviyesinde karsilastirma imkani sunmaktir.

### 2.3 Uygulama alanlari
Gelistirilen sistem asagidaki uygulama alanlarinda temel bir altyapi sunmaktadir:

- guvenlik ve izleme sistemleri
- giris kontrol ve yoklama uygulamalari
- akilli kamera sistemleri
- fotograf ve video on isleme hatlari
- bilgisayarla gorme egitimi ve akademik calismalar

---

## 3. Kullanilan Yontemler ve Teknolojiler

### 3.1 Genel sistem mimarisi
Proje moduler bir yapiya sahiptir. Temel bilesenler su sekilde gruplanmistir:

| Bilesen | Gorev |
| --- | --- |
| `core/` | tespit algoritmalari, sonuc modeli ve performans profilleme |
| `gui/` | Tkinter tabanli masaustu arayuzu |
| `utils/` | goruntu, video ve disa aktarma yardimcilari |
| `tests/` | birim testleri |
| `results/` | ozet performans ciktisi |
| `docs/` | benchmark tablolari ve gorsel yer tutucular |

### 3.2 Haar Cascade yontemi
`core/haar_detector.py` dosyasinda gerceklestirilen bu yontem, Viola-Jones tabanli klasik bir yaklasimdir. OpenCV'nin `CascadeClassifier` yapisi ve `haarcascade_frontalface_default.xml` modeli kullanilmaktadir.

#### Islem adimlari
1. Girdi BGR formunda alinir.
2. Goruntu gri seviyeye donusturulur.
3. Gerekirse histogram esitleme uygulanir.
4. `detectMultiScale` ile cok olcekli tarama yapilir.
5. Tespit edilen kutular sonuc modeline aktarilir.

#### Guclu yonleri
- hizli calisma
- dusuk donanima uygunluk
- kurulum kolayligi

#### Zayif yonleri
- poz ve isik degisimlerine hassasiyet
- zorlayici sahnelerde dusen dogruluk

### 3.3 DNN (SSD + ResNet-10) yontemi
`core/dnn_detector.py` dosyasinda gerceklestirilen bu yontem, OpenCV DNN modulu ile Caffe formatli bir yuz tespit modelini kullanmaktadir.

Kullanilan model dosyalari:
- `deploy.prototxt`
- `res10_300x300_ssd_iter_140000.caffemodel`

#### Islem adimlari
1. Girdi kareden `blobFromImage` ile ag girdisi hazirlanir.
2. Ag girisine veri verilir.
3. `forward()` ile cikarim yapilir.
4. Guven skoru esigine gore sonuclar filtrelenir.
5. Kutular orijinal goruntu boyutuna olceklenir.
6. Sonuc modeli olusturulur.

#### Guclu yonleri
- daha tutarli tespit performansi
- guven skoru temelli filtreleme
- zor sahnelerde goreli olarak daha iyi davrani

#### Zayif yonleri
- CPU uzerinde daha yuksek gecikme
- model dosyasi bagimliligi

### 3.4 Kullanilan kutuphaneler ve araclar

| Kutuphane / Arac | Kullanim amaci |
| --- | --- |
| Python 3 | ana programlama dili |
| OpenCV | goruntu isleme, DNN, video okuma, cizim |
| NumPy | dizi ve matris islemleri |
| Matplotlib | benchmark grafigi ve FPS serisi |
| Pillow | GUI uzerinde goruntu donusumu |
| Tkinter | masaustu arayuzu |
| Pytest | birim testleri |

### 3.5 Yazilim mimarisi acisindan degerlendirme
Kod tabani; algilama, arayuz, profilleme ve disa aktarma sorumluluklarini ayri moduller halinde duzenlemektedir. Bu durum hem bakimi kolaylastirmakta hem de gelecekte yeni dedektorlerin eklenmesini kolay hale getirmektedir.

---

## 4. Veri Seti ve Deney Duzeni

### 4.1 Veri kaynagi
Proje dogrudan depo icinde sabitlenmis bir veri seti ile gelmemektedir. Sistem genel amacli tasarlanmis olup su kaynaklarla calisabilmektedir:

- tekil goruntu dosyalari
- video dosyalari
- webcam akisi
- benchmark modunda klasor bazli goruntu koleksiyonlari

Bu nedenle mevcut calisma, belirli bir akademik veri setine bagli olmaktan cok, genel amacli bir yuz tespit platformu olarak degerlendirilebilir.

### 4.2 Veri seti boyutu
`results/summary.txt` dosyasina dayali mevcut deney ciktisinda islenen veri miktari asagidaki gibidir:

| Algoritma | Islenen kare sayisi |
| --- | ---: |
| Haar Cascade | 715 |
| DNN (SSD + ResNet) | 714 |

Bu degerler, sistemin en az bir video veya akis uzerinde test edildigini gostermektedir; ancak veri setinin kesin kaynagi, cesitliligi ve etiket durumu repo icinde ayrintili sekilde belgelenmemistir.

### 4.3 Veri seti acisindan mevcut eksikler
Akademik bir rapor acisindan asagidaki eksikler tespit edilmistir:

- veri seti kaynagi acik degil
- ornek giris goruntuleri yok
- etiketli ground truth kutulari yok
- precision, recall ve F1 sonuclari fiilen raporlanmamis

### 4.4 Rapor icin gorsel yer tutucular
Mevcut depoda gercek ekran goruntuleri bulunmadigi icin rapora gorsel yer tutucular eklenmistir. Bunlar daha sonra gercek ciktilarla degistirilebilir.

**Sekil 1.** Ornek giris goruntusu yer tutucusu  
![Sekil 1 - Girdi Gorseli](docs/figures/input-placeholder.svg)

**Sekil 2.** Haar Cascade sonucu yer tutucusu  
![Sekil 2 - Haar Sonucu](docs/figures/output-haar-placeholder.svg)

**Sekil 3.** DNN sonucu yer tutucusu  
![Sekil 3 - DNN Sonucu](docs/figures/output-dnn-placeholder.svg)

**Sekil 4.** Karsilastirmali sonuc/grafik yer tutucusu  
![Sekil 4 - Karsilastirma](docs/figures/comparison-placeholder.svg)

### 4.5 Bu projeye eklenmesi onerilen veri duzeni
Akademik bir teslim icin asagidaki yapinin eklenmesi tavsiye edilmektedir:

- `sample_inputs/` klasorune 3-5 ornek giris goruntusu
- `sample_outputs/` klasorune Haar ve DNN ciktilari
- `dataset/README.md` benzeri bir veri tanim dosyasi
- etiketli test alt kumesi

---

## 5. Uygulama Asamalari

### 5.1 Calisma akisinin adimlari
Sistemin genel is akisinin ozeti asagidaki gibidir:

1. Kullanici kaynak turunu secer.
2. Sistem ilgili goruntu, video veya webcam akisini alir.
3. Kullanici algoritma secimini yapar.
4. Kare secilen dedektor(ler)e gonderilir.
5. Tespit kutulari goruntu uzerine cizilir.
6. Tespit sonuclari `DetectionResult` nesnesine kaydedilir.
7. `PerformanceProfiler` ile metrikler hesaplanir.
8. Sonuc GUI veya CLI uzerinden kullaniciya sunulur.
9. Ozet rapor, grafik ve CSV dosyalari disa aktarilabilir.

### 5.2 Blok diyagram / akis semasi

```mermaid
flowchart TD
    A[Kullanici kaynak secer] --> B{Kaynak tipi}
    B -->|Goruntu| C[Goruntu oku]
    B -->|Video| D[Video karelerini oku]
    B -->|Webcam| E[Kamera akisini oku]
    C --> F[Algoritma secimi]
    D --> F
    E --> F
    F -->|Haar| G[Haar Cascade]
    F -->|DNN| H[DNN SSD + ResNet]
    F -->|Her ikisi| I[Paralel karsilastirma]
    G --> J[Bounding box ciz]
    H --> J
    I --> J
    J --> K[Profiler kaydi]
    K --> L[Metrik ve grafik uretimi]
    L --> M[GUI / CLI ciktilari]
```

### 5.3 Uygulama asamalari tablosu

| Asama | Aciklama | Cikti |
| --- | --- | --- |
| Baslatma | GUI veya CLI acilir | uygulama ortami |
| Kaynak secimi | goruntu, video veya webcam secilir | girdi kaynagi |
| Algoritma secimi | Haar, DNN veya her ikisi belirlenir | isleme plani |
| Tespit | kare bazli yuz tespiti uygulanir | bounding box'lar |
| Gorsellestirme | kutular ve etiketler cizilir | anotasyonlu goruntu |
| Profilleme | sure ve tespit sayisi kaydedilir | performans kaydi |
| Raporlama | TXT, CSV, PNG ciktisi uretilir | deneysel rapor |

---

## 6. Deneysel Sonuclar

### 6.1 Mevcut benchmark verileri
Depoda bulunan `results/summary.txt` dosyasina gore elde edilen sonuclar Tablo 1'de sunulmaktadir.

**Tablo 1.** Haar Cascade ve DNN yontemlerinin performans karsilastirmasi

| Metrik | Haar Cascade | DNN (SSD + ResNet) |
| --- | ---: | ---: |
| Kare sayisi | 715 | 714 |
| Ortalama sure (ms) | 9.9108 | 28.6583 |
| Minimum sure (ms) | 1.8402 | 20.7550 |
| Maksimum sure (ms) | 33.1229 | 62.2385 |
| Standart sapma (ms) | 6.5447 | 8.6124 |
| Ortalama FPS | 100.9005 | 34.8939 |
| Ortalama tespit sayisi | 0.6965 | 0.8852 |

### 6.2 Nicel yorum
Mevcut sonuclara gore:

- Haar Cascade, DNN yontemine gore yaklasik **2.89 kat daha hizli** calismistir.
- DNN yontemi, ortalama tespit sayisinda Haar'a gore yaklasik **%27.09 daha yuksek** deger uretmistir.

Bu bulgular, klasik hiz-dogruluk dengesiyle uyumludur. Haar Cascade hiz odakli kullanimlar icin uygunken, DNN tabanli yontem daha istikrarli tespit kalitesi sunma potansiyeline sahiptir.

### 6.3 Benchmark tablosu ve sunum dosyasi
Raporu desteklemek uzere benchmark ozeti ayrica asagidaki dosyada verilmistir:

- `docs/benchmark_table.md`

### 6.4 Performans grafikleri
Kod yapisina gore sistem asagidaki ciktilari uretebilmektedir:

- `comparison.png`
- `fps_series.png`
- `raw_metrics.csv`
- `summary.txt`

Ancak bu dosyalarin kendileri depoda mevcut degildir. Bu nedenle raporda grafik gorselleri icin yer tutucu kullanilmistir.

### 6.5 Dogruluk metrikleri
`core/performance_profiler.py` dosyasinda su metrikleri hesaplayabilecek altyapi mevcuttur:

- IoU
- precision
- recall
- F1-score

Bununla birlikte, etiketli veri bulunmadigindan bu metrikler mevcut deney sonuclarinda kullanilmamistir.

---

## 7. Tartisma

### 7.1 Guclu yonler
Mevcut proje su acilardan gucludur:

1. Moduler yazilim mimarisi
2. Iki farkli algoritmanin ayni sistemde karsilastirilmasi
3. GUI ve CLI desteginin birlikte sunulmasi
4. Performans profilleme altyapisinin varligi
5. Birim testlerinin bulunmasi
6. Sonuc disa aktarma mekanizmalarinin mevcudiyeti

### 7.2 Zayif yonler
Mevcut proje su alanlarda gelistirilmeye aciktir:

1. Belgelenmis sabit veri setinin bulunmamasi
2. Gercek ornek cikti gorsellerinin eksikligi
3. Etiketli dogruluk degerlendirmesinin olmayisi
4. Sadece iki yuz tespit yontemi ile sinirli olmasi
5. Sunum/tez teslimi icin gerekli gorsel ve tablo setinin tam olmamasi

### 7.3 Akademik acidan degerlendirme
Proje, ders veya bitirme projesi seviyesinde teknik olarak yeterli bir temel sunmaktadir. Ancak tez veya akademik rapor seviyesinde daha guclu bir sunum icin asagidaki unsurlarin eklenmesi onemlidir:

- veri seti tanimi
- deney duzeni
- tekrarlanabilir benchmark kosullari
- gercek gorsel sonuc ornekleri
- dogruluk metrikleri

---

## 8. Sonuc ve Gelecek Calismalar

### 8.1 Sonuc
Bu calismada incelenen yuz tespit sistemi, klasik ve derin ogrenme tabanli yaklasimlari ayni uygulama ortaminda birlestirerek hem pratik kullanim hem de karsilastirmali analiz acisindan faydali bir altyapi sunmaktadir. Mevcut benchmark sonuclarina gore Haar Cascade hiz acisindan, DNN ise tespit yogunlugu acisindan daha avantajli gorunmektedir.

### 8.2 Gelecek calismalar
Sistemin gelistirilmesi icin asagidaki oneriler sunulabilir:

#### Teknik gelistirmeler
- MTCNN, RetinaFace veya YOLO tabanli dedektorlerin eklenmesi
- GPU destekli benchmark sonuclarinin dahil edilmesi
- islenmis video kaydi ozelliginin eklenmesi
- daha gelismis filtreleme ve takip modullerinin eklenmesi

#### Akademik gelistirmeler
- sabit veri seti secilmesi ve belgelenmesi
- precision, recall ve F1 skorlarinin gercek etiketlerle hesaplanmasi
- farkli parametre ayarlarinin etkisinin tablolasmasi
- grafik ve ornek cikti ekran goruntulerinin eklenmesi

#### Urunlestirme gelistirmeleri
- yuz tanima entegrasyonu
- takip modulu
- web arayuzu
- Docker tabanli dagitim

---

## 9. Kaynakca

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

6. Onerilen veri setleri  
   FDDB: http://vis-www.cs.umass.edu/fddb/  
   WIDER FACE: http://shuoyang1213.me/WIDERFACE/  
   LFW: http://vis-www.cs.umass.edu/lfw/

---

## 10. Ekler

### Ek A. Kod baglantisi
- https://github.com/reycodeart/face_detection_system

### Ek B. Calistirma talimati

#### Kurulum
```bash
python3 -m pip install -r requirements.txt
```

#### GUI modu
```bash
python3 main.py
```

#### CLI - goruntu
```bash
python3 main.py --cli --mode image --source ornek.jpg --algo both
```

#### CLI - video
```bash
python3 main.py --cli --mode video --source ornek.mp4 --algo dnn
```

#### CLI - benchmark
```bash
python3 main.py --cli --mode benchmark --source images/ --algo both
```

### Ek C. Raporu guclendirmek icin eklenmis dosyalar
- `docs/benchmark_table.md`
- `docs/figures/`
- `sample_inputs/README.md`
- `sample_outputs/README.md`

---

## Genel Degerlendirme
Bu rapor, projenin mevcut teknik yapisini akademik sunuma daha uygun hale getirmek amaciyla yeniden duzenlenmistir. Mevcut durumda sistem, hem uygulama hem de benchmark bakimindan anlamli bir temel sunmaktadir. Bununla birlikte, gercek gorseller, veri seti tanimi ve etiketli dogruluk sonuclari eklendiginde calisma cok daha guclu bir tez veya proje raporu niteligine kavusacaktir.
