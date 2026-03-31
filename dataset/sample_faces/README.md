 # Sample Faces Dataset

 Bu klasor, proje icin eklenmis kucuk bir ornek veri setini icerir.

 ## Amac
 Bu veri seti su ihtiyaclari karsilamak icin eklenmistir:
 - gercek ornek goruntuler sunmak
 - veri seti tanimini rapora dahil etmek
 - etiketli dogruluk degerlendirmesi yapmak
 - Haar Cascade ve DNN yontemlerini ayni veri uzerinde karsilastirmak

 ## Klasor yapisi
 - `images/`: ornek giris goruntuleri
 - `labels/`: her goruntu icin bounding box etiketleri

 ## Etiket formati
 Her JSON dosyasi su yapidadir:

 ```json
 {
   "image": "portrait_01.jpg",
   "source": "kaynak baglantisi veya aciklama",
   "license": "lisans bilgisi",
   "boxes": [
     [x, y, w, h]
   ]
 }
 ```

 Kutular `(x, y, w, h)` formatindadir.

 ## Veri seti icerigi
 Veri setinde su anda 3 adet portre goruntusu bulunmaktadir:
 - `portrait_01.jpg`
 - `portrait_02.jpg`
 - `portrait_03.jpg`

 Her goruntu icin tek bir ana yuz kutusu etiketlenmistir.

 ## Kaynak ve lisans
 Bu klasorde bulunan goruntuler, Wikimedia Commons uzerinden indirilen acik kullanimli portre ornekleridir. Her goruntuye ait kaynak bilgisi ilgili JSON etiket dosyasinda ayrica belirtilmistir.

 ## Ornek calistirma
 ```bash
 python3 main.py --cli --mode benchmark --source dataset/sample_faces/images --labels dataset/sample_faces/labels --algo both --output results/sample_eval
 ```

 Bu komut sonunda:
 - `comparison.png`
 - `fps_series.png`
 - `summary.txt`
 - `raw_metrics.csv`
 - `evaluation_summary.md`

 dosyalari uretilir.
