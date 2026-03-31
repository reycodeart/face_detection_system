# Yuz Tespit Sistemi: Akademik Proje Raporu

## Ozet
Bu calismada Python ve OpenCV kullanilarak gelistirilmis moduler bir yuz tespit sistemi incelenmistir. Sistem; goruntu, video ve gercek zamanli webcam akislari uzerinde calisabilmekte; klasik goruntu isleme tabanli Haar Cascade yaklasimi ile derin ogrenme tabanli DNN (SSD + ResNet-10) yaklasimini ayni cati altinda karsilastirmali olarak sunmaktadir. Gelistirilen yapi, hem grafik arayuz (GUI) hem de komut satiri (CLI) uzerinden kullanilabilmekte; elde edilen ciktilar sure, FPS ve ortalama tespit sayisi gibi performans metrikleri ile raporlanabilmektedir. Bu guncel surumde, projeye kucuk ama gercek bir ornek veri kumesi, etiketli ground-truth kutulari, ornek giris/cikis gorselleri ve precision/recall/F1 tabanli dogruluk degerlendirmesi eklenmistir. Ayrica GUI akisinda analiz tamamlandiginda karsilastirma grafiginin otomatik olarak gosterilmesi saglanmistir.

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
Proje genel amacli tasarlanmis olup tekil goruntu, video, webcam ve benchmark klasoru ile calisabilmektedir. Buna ek olarak bu guncellemede repo icine iki seviyeli bir ornek veri kumesi dahil edilmistir:

- `dataset/sample_faces/images/`
- `dataset/sample_faces/labels/annotations.json`
- `dataset/sample_faces/README.md`
- `dataset/sample_faces_augmented/images/`
- `dataset/sample_faces_augmented/labels/annotations.json`
- `dataset/sample_faces_augmented/README.md`

Temel veri kumesi, acik erisimli portre gorsellerinden olusmakta ve her goruntu icin manuel ground-truth bounding box tanimi icermektedir. Buna ek olarak ayni temel goruntulerden otomatik veri artirma (augmentation) teknikleri ile turetilmis 51 goruntuluk etiketli bir benchmark kumesi hazirlanmistir.

Sistem halen asagidaki kaynaklarla da calisabilmektedir:

- tekil goruntu dosyalari
- video dosyalari
- webcam akisi
- benchmark modunda klasor bazli goruntu koleksiyonlari

Bu nedenle mevcut calisma, belirli bir akademik veri setine bagli olmaktan cok, genel amacli bir yuz tespit platformu olarak degerlendirilebilir.

### 4.2 Veri seti boyutu
Projede iki farkli veri durumu bulunmaktadir:

1. Daha once elde edilmis genel benchmark sonucu (`results/summary.txt`)
2. Bu guncelleme ile eklenen temel etiketli veri kumesi (`dataset/sample_faces`)
3. Veri artirma ile uretilmis 51 goruntuluk etiketli benchmark kumesi (`dataset/sample_faces_augmented`)

Genel benchmark icin:

| Algoritma | Islenen kare sayisi |
| --- | ---: |
| Haar Cascade | 715 |
| DNN (SSD + ResNet) | 714 |

Bu degerler, sistemin en az bir video veya akis uzerinde test edildigini gostermektedir.

Temel etiketli veri kumesi icin:

| Veri kumesi | Goruntu sayisi | Etiket durumu |
| --- | ---: | --- |
| `dataset/sample_faces` | 3 | elle etiketlenmis yuz kutulari |
| `dataset/sample_faces_augmented` | 51 | temel etiketlerden turetilmis korunmus kutular |

### 4.3 Veri seti icerigi ve tanimi
`dataset/sample_faces` veri kumesi, uc adet gercek portre gorselinden olusmaktadir. Her goruntu icin bir adet ana yuz kutusu tanimlanmistir. `dataset/sample_faces_augmented` ise bu uc temel gorselden turetilmis 51 goruntuluk bir veri kumesidir. Bu turetimde parlaklik, kontrast, blur, yatay cevirme ve kucuk acili donusumler uygulanmistir. Boylece mevcut projede, etiketlerin korunabildigi tekrar edilebilir ve daha buyuk bir benchmark kumesi elde edilmistir.

### 4.4 Veri seti acisindan mevcut eksikler
Akademik bir rapor acisindan halen asagidaki eksikler tespit edilmistir:

- veri kumesi 50+ goruntuye cikarilmis olsa da halen temel olarak 3 portreden turemistir
- farkli kisiler, pozlar ve kalabalik sahneler acisindan daha genis cesitlilik gereklidir
- WIDER FACE veya FDDB gibi daha buyuk veri setleri ile ek deneyler hala gereklidir

### 4.5 Ornek giris ve cikis gorselleri
Bu guncelleme ile birlikte gercek ornek giris ve cikis gorselleri proje icine eklenmistir:

- `dataset/sample_faces/images/portrait_01.jpg`
- `dataset/sample_faces/images/portrait_02.jpg`
- `dataset/sample_faces/images/portrait_03.jpg`
- `sample_outputs/haar-portrait_01.jpg`
- `sample_outputs/dnn-portrait_01.jpg`
- `sample_outputs/haar-portrait_02.jpg`
- `sample_outputs/dnn-portrait_02.jpg`
- `sample_outputs/haar-portrait_03.jpg`
- `sample_outputs/dnn-portrait_03.jpg`

Rapor icerisinde gosterim amacli ornekler:

**Sekil 1.** Ornek giris goruntusu  
![Sekil 1 - Girdi Gorseli](dataset/sample_faces/images/portrait_01.jpg)

**Sekil 2.** Haar Cascade sonucu  
![Sekil 2 - Haar Sonucu](sample_outputs/haar-portrait_01.jpg)

**Sekil 3.** DNN sonucu  
![Sekil 3 - DNN Sonucu](sample_outputs/dnn-portrait_01.jpg)

**Sekil 4.** Karsilastirma grafigi  
![Sekil 4 - Karsilastirma](results/sample_dataset_eval_augmented/comparison.png)

### 4.6 Bu projeye eklenmesi onerilen veri duzeni
Akademik teslimi daha da guclendirmek icin asagidaki genisletmeler tavsiye edilmektedir:

- daha buyuk ve farkli kisileri iceren bir test alt kumesi
- farkli isik ve poz durumlari
- coklu yuz ve kalabalik sahneler
- WIDER FACE veya FDDB tabanli ek deneyler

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

### 6.4 Etiketli dogruluk sonuclari
Bu guncellemede etiketli degerlendirme, 3 temel goruntuden turetilmis 51 goruntuluk `dataset/sample_faces_augmented` veri kumesi uzerinde tekrar calistirilmistir. Elde edilen sonuclar `results/sample_dataset_eval_augmented/evaluation_summary.md` dosyasinda yer almaktadir.

**Tablo 2.** 51 goruntuluk etiketli benchmark kumesi uzerinde precision / recall / F1 sonuclari

| Algoritma | Precision | Recall | F1-Score |
| --- | ---: | ---: | ---: |
| Haar Cascade | 0.2846 | 0.6863 | 0.4023 |
| DNN (SSD + ResNet) | 1.0000 | 1.0000 | 1.0000 |

Bu sonuc, 51 goruntuluk etiketli benchmark kumesinde DNN yonteminin daha kararlı ve temiz tespit verdigini; Haar yonteminin ise daha fazla yanlis pozitif uretme egiliminde oldugunu gostermektedir. Veri miktari arttikca Haar icin precision degerinin daha da baskilanmasi, bu yontemin zorlu donusumlerde daha fazla sahte tespit uretebildigini gostermektedir.

### 6.5 Performans grafikleri
Kod yapisina gore sistem asagidaki ciktilari uretebilmektedir:

- `comparison.png`
- `fps_series.png`
- `raw_metrics.csv`
- `summary.txt`
- `evaluation_summary.json`
- `evaluation_summary.md`

Bu guncelleme ile birlikte asagidaki dosyalar gercek olarak uretilmistir:

- `results/sample_dataset_eval_augmented/comparison.png`
- `results/sample_dataset_eval_augmented/fps_series.png`
- `results/sample_dataset_eval_augmented/raw_metrics.csv`
- `results/sample_dataset_eval_augmented/summary.txt`
- `results/sample_dataset_eval_augmented/evaluation_summary.json`
- `results/sample_dataset_eval_augmented/evaluation_summary.md`

### 6.6 Dogruluk metrikleri
`core/performance_profiler.py` dosyasinda su metrikleri hesaplayabilecek altyapi mevcuttur:

- IoU
- precision
- recall
- F1-score

Bu altyapi artik CLI benchmark akisinda aktif olarak kullanilmaktadir. `--gt` argumani verildiginde sistem, her goruntu icin ground-truth kutulari okuyup precision, recall ve F1 degerlerini hesaplamaktadir.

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

1. Etiketli veri kumesi 51 goruntuye cikarilmis olsa da temel olarak 3 ana portreden turetilmistir
2. Farkli kisi cesitliligi ve kalabalik sahne benchmark'i henuz sinirlidir
3. Sadece iki yuz tespit yontemi ile sinirli kalinmistir
4. Video-seviye dogruluk raporu henuz eklenmemistir
5. Daha cesitli sahne kosullarina ihtiyac vardir

### 7.3 Akademik acidan degerlendirme
Proje, ders veya bitirme projesi seviyesinde teknik olarak yeterli bir temel sunmaktadir. Bu guncelleme ile birlikte veri seti tanimi, ornek giris/cikis gorselleri, 51 goruntuluk etiketli benchmark kumesi ve precision/recall/F1 sonuclari eklenerek raporun akademik niteligi belirgin bicimde guclendirilmistir. Bununla birlikte tez seviyesinde daha guclu bir sunum icin asagidaki unsurlarin genisletilmesi onemlidir:

- farkli kisileri ve kalabalik sahneleri iceren daha buyuk veri seti tanimi
- tekrar edilebilir deney protokolu
- daha fazla gorsel sonuc ornegi
- kalabalik sahne testleri
- parametre duyarllik analizi

---

## 8. Sonuc ve Gelecek Calismalar

### 8.1 Sonuc
Bu calismada incelenen yuz tespit sistemi, klasik ve derin ogrenme tabanli yaklasimlari ayni uygulama ortaminda birlestirerek hem pratik kullanim hem de karsilastirmali analiz acisindan faydali bir altyapi sunmaktadir. Mevcut benchmark sonuclarina gore genel onceki deneylerde Haar Cascade hiz acisindan, DNN ise tespit yogunlugu acisindan daha avantajli gorunmektedir. Buna ek olarak bu guncellemede 3 temel gercek portreden turetilmis 51 goruntuluk etiketli benchmark kumesi uzerinde DNN yontemi precision=1.0, recall=1.0 ve F1=1.0 degerleri uretirken, Haar Cascade precision=0.2846, recall=0.6863 ve F1=0.4023 sonucunu vermistir. Bu da daha buyuk etiketli benchmark kumesinde DNN tabanli yaklasimin daha guvenilir davrandigini gostermektedir.

### 8.2 Gelecek calismalar
Sistemin gelistirilmesi icin asagidaki oneriler sunulabilir:

#### Teknik gelistirmeler
- MTCNN, RetinaFace veya YOLO tabanli dedektorlerin eklenmesi
- GPU destekli benchmark sonuclarinin dahil edilmesi
- islenmis video kaydi ozelliginin eklenmesi
- daha gelismis filtreleme ve takip modullerinin eklenmesi

#### Akademik gelistirmeler
- farkli kimlik ve sahne cesitliligine sahip daha buyuk veri seti secilmesi ve belgelenmesi
- precision, recall ve F1 skorlarinin daha buyuk gercek etiketli veri ile hesaplanmasi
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
- `dataset/sample_faces/README.md`
- `dataset/sample_faces/images/`
- `dataset/sample_faces/labels/annotations.json`
- `dataset/sample_faces_augmented/README.md`
- `dataset/sample_faces_augmented/images/`
- `dataset/sample_faces_augmented/labels/annotations.json`
- `sample_outputs/`
- `results/sample_dataset_eval/`
- `results/sample_dataset_eval_augmented/`
- `docs/benchmark_table.md`
- `docs/figures/`

---

## Genel Degerlendirme
Bu rapor, projenin mevcut teknik yapisini akademik sunuma daha uygun hale getirmek amaciyla yeniden duzenlenmistir. Guncel durumda sistem; gercek ornek girdi gorselleri, anotasyonlu cikti gorselleri, veri seti tanimi, etiketli ground-truth kutulari, 51 goruntuluk etiketli benchmark kumesi, precision/recall/F1 sonuclari ve otomatik acilan karsilastirma grafigi ile onceki surume gore belirgin bicimde daha tamamlanmis bir proje raporu niteligine ulasmistir. Bir sonraki mantikli asama, bu altyapiyi farkli kimlikler ve kalabalik sahneler iceren daha cesitli bir veri seti ile genisletmek olacaktir.
