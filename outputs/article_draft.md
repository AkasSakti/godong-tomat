# Klasifikasi Penyakit Daun Tomat Menggunakan CNN, EfficientNetB0, dan InceptionResNetV2 pada Dataset Enam Kelas

## Abstrak

Penyakit daun tomat menjadi salah satu penyebab turunnya produktivitas karena gejala visual antarkelas sering mirip dan sulit dibedakan secara manual. Penelitian ini menyusun model klasifikasi citra daun tomat berbasis deep learning untuk enam kelas, yaitu early blight, healthy, late blight, yellow curl virus, leaf mold, dan septoria leaf spot. Dataset berasal dari Tomato Leaf Disease Dataset enam kelas yang tersusun dalam folder kelas dan dievaluasi melalui tiga notebook, yaitu CNN kustom, EfficientNetB0, dan InceptionResNetV2. Tahapan penelitian mencakup audit dataset, perubahan ukuran citra, normalisasi, pembagian data latih-validasi-uji, pelatihan model, serta evaluasi menggunakan akurasi, loss, dan laporan klasifikasi. Hasil terbaik diperoleh EfficientNetB0 dengan akurasi validasi 89,44% setelah 20 epoch. CNN kustom menghasilkan akurasi uji 70,69%, sedangkan InceptionResNetV2 hanya mencapai akurasi uji 45,76% dan menunjukkan indikasi underfitting pada konfigurasi pelatihan dua epoch. Temuan ini menunjukkan bahwa transfer learning yang ringan dan stabil lebih sesuai untuk dataset daun tomat seimbang dibanding arsitektur besar yang dilatih singkat. Model masih perlu diuji pada citra lapangan sebelum digunakan sebagai sistem bantu diagnosis petani. Selain itu, penelitian menekankan pentingnya dokumentasi dataset, konsistensi metrik, dan validasi eksternal agar hasil eksperimen dapat dibandingkan secara adil serta siap dikembangkan menjadi aplikasi praktis berbasis citra daun tomat lokal.

**Kata kunci:** Convolutional Neural Network; Daun tomat; Deep learning; EfficientNetB0; Klasifikasi penyakit

## 1. Pendahuluan

Tomat merupakan komoditas hortikultura bernilai ekonomi penting, tetapi produktivitasnya rentan turun akibat penyakit daun. Gejala penyakit seperti bercak awal, hawar daun, kapang daun, septoria, dan yellow curl virus dapat muncul sebagai perubahan warna, bercak nekrotik, keriting daun, atau pola lesi yang saling menyerupai. Kondisi tersebut membuat inspeksi visual manual bersifat subjektif, bergantung pada pengalaman pengamat, serta sulit dilakukan konsisten ketika populasi besar. Studi terbaru di jurnal nasional menunjukkan bahwa klasifikasi citra daun tomat dengan CNN, MLP, dan MobileNetV2 mulai banyak digunakan karena mampu mengekstraksi pola warna, tekstur, dan bentuk lesi secara otomatis [4], [5], [7].

Pendekatan deep learning menjadi relevan karena fitur pembeda penyakit daun tidak selalu mudah dirancang dengan ekstraksi manual. CNN kustom dapat mempelajari tepi, warna, dan tekstur secara bertingkat, sedangkan transfer learning memanfaatkan representasi visual dari model yang telah dilatih pada dataset besar. Penelitian pada daun tomat melaporkan bahwa Inception-V3 dengan optimizer Adam dapat mencapai akurasi tinggi pada skenario terkontrol [1], CNN dasar dapat dipakai untuk klasifikasi beberapa kategori penyakit [2], [8], dan VGG-19 memberi alternatif ekstraksi fitur yang lebih dalam [3]. Deteksi Fusarium dan MobileNetV2 memperluas skenario penyakit spesifik serta arsitektur ringan [9], [10]. Implementasi real-time berbasis Android menunjukkan bahwa model ringan menjadi penting saat sistem diarahkan ke perangkat lapangan [6].

Meski demikian, performa model tidak hanya ditentukan oleh arsitektur. Ukuran citra, pembagian data, jumlah epoch, augmentasi, optimizer, keseimbangan kelas, dan metrik evaluasi dapat menyebabkan hasil yang berbeda pada dataset serupa. Studi tanaman lain mendukung temuan ini: MobileNetV2, EfficientNet, DenseNet, dan CNN pada daun kopi, padi, jagung, cabai, kakao, jeruk, dan kelapa sawit memperlihatkan bahwa arsitektur ringan sering unggul ketika data terbatas atau targetnya sistem praktis [11], [12], [13]. Oleh karena itu, riset lokal pada folder ini penting karena membandingkan tiga jalur eksperimen utama pada dataset yang sama: CNN kustom, EfficientNetB0, dan InceptionResNetV2.

Selain aspek arsitektur, konteks riset Indonesia juga menuntut dokumentasi yang mudah direplikasi. Banyak artikel nasional melaporkan akurasi tinggi, tetapi tidak selalu menyajikan pemisahan data, jumlah citra per kelas, atau konsistensi test set secara rinci. Kondisi ini menyulitkan pembandingan langsung antarmodel, terutama ketika dataset yang digunakan berasal dari repositori publik tetapi telah mengalami augmentasi, penghapusan citra, atau perubahan label. Karena itu, artikel ini tidak memaksakan satu klaim performa absolut, melainkan membaca notebook sebagai artefak eksperimen. Angka akurasi dilaporkan sesuai sumber notebook, sedangkan distribusi lokal diaudit ulang dari folder yang tersedia. Pendekatan ini mengikuti kebutuhan penelitian terapan: model harus akurat, tetapi prosesnya juga harus dapat diperiksa ulang oleh peneliti lain, dosen pembimbing, atau pengembang aplikasi yang akan melanjutkan sistem ke tahap deployment. Dengan dasar tersebut, struktur IMRAD dipilih agar hubungan antara data, metode, hasil, dan tafsir dapat dibaca runtut serta mudah disunting menjadi format jurnal SINTA nasional pada tahap revisi akhir.

Kontribusi artikel ini adalah menyajikan naskah IMRAD berbahasa Indonesia berdasarkan file notebook penelitian, menyusun ringkasan dataset dan hasil eksperimen dalam tabel, serta menafsirkan perbedaan performa model dengan dukungan literatur SINTA 3 dan SINTA 4 lima tahun terakhir. Fokus evaluasi bukan hanya mencari akurasi tertinggi, melainkan memahami mengapa satu arsitektur lebih stabil daripada yang lain dan apa implikasinya jika model dikembangkan menjadi aplikasi bantu deteksi penyakit daun tomat.

## 2. Metode

Penelitian menggunakan pendekatan eksperimen komputasional berbasis citra. Sumber data adalah Tomato Leaf Disease Dataset enam kelas dari Kaggle yang tercantum pada `Link Dataset.txt`. Folder lokal berisi enam kelas penyakit/kondisi daun tomat, yaitu `Tomato_Early_blight`, `Tomato_Healthy`, `Tomato_leaf_late_blight`, `Tomato_leaf_yellow_curl_virus`, `Tomato_mold_leaf`, dan `Tomato_septora_leaf_spot`. Notebook EfficientNetB0 dan InceptionResNetV2 mencatat dataset eksperimen sebanyak 7.200 citra seimbang, sedangkan audit folder lokal menemukan 7.192 file karena kelas yellow curl virus berisi 1.192 citra.

![Distribusi citra daun tomat](figures/dataset_distribution.png)

**Gambar 1.** Distribusi citra daun tomat pada folder lokal.

**Tabel 1. Distribusi dataset pada folder lokal**

| Kelas | Jumlah citra |
|---|---:|
| Tomato_Early_blight | 1.200 |
| Tomato_Healthy | 1.200 |
| Tomato_leaf_late_blight | 1.200 |
| Tomato_leaf_yellow_curl_virus | 1.192 |
| Tomato_mold_leaf | 1.200 |
| Tomato_septora_leaf_spot | 1.200 |
| **Total lokal** | **7.192** |

Tiga eksperimen diambil dari notebook yang tersedia. Notebook CNN kustom menggunakan PyTorch dengan resize 224 x 224 piksel, normalisasi mean dan standar deviasi 0,5, batch size 32, split 70% data latih, 20% validasi, dan 10% uji. Arsitektur CNN terdiri atas empat blok konvolusi, ReLU, dropout, max pooling, global average pooling, dan tiga lapisan linear. Optimizer yang digunakan adalah Adam dengan learning rate 0,0001, CrossEntropyLoss, 20 epoch, dan early stopping.

Notebook EfficientNetB0 menggunakan Keras/TensorFlow, input 224 x 224 piksel, batch size 32, validation split 25%, dan 20 epoch. Model memanfaatkan bobot awal EfficientNetB0 tanpa kepala klasifikasi, lalu menambahkan lapisan klasifikasi untuk enam kelas. Notebook InceptionResNetV2 menggunakan input 150 x 150 piksel, pembagian 5.760 citra latih dan 1.440 citra validasi/uji, backbone InceptionResNetV2, global average pooling, batch normalization, dense layer, dropout, dan softmax enam kelas. Evaluasi dilakukan menggunakan akurasi, loss, confusion matrix, serta classification report sebagaimana umum digunakan pada penelitian klasifikasi citra pertanian [19], [20], [23].

**Tabel 2. Konfigurasi eksperimen dari notebook**

| Model | Framework | Input | Split utama | Epoch | Optimizer | Catatan |
|---|---|---:|---|---:|---|---|
| CNN kustom | PyTorch | 224 x 224 | 70:20:10 | 20 | Adam | Empat blok konvolusi dan global average pooling |
| EfficientNetB0 | Keras | 224 x 224 | 75:25 | 20 | Adam | Transfer learning, model terbaik disimpan |
| InceptionResNetV2 | Keras | 150 x 150 | 80:20 | 2 | Adam | Backbone besar, trainable params 955.014 |

### 2.1 Formulasi Matematis

Operasi utama pada CNN adalah konvolusi antara citra masukan dan kernel. Untuk fitur keluaran pada posisi \((i,j)\), operasi konvolusi dapat ditulis sebagai:

\[
Y_{i,j,k} = b_k + \sum_{c=1}^{C}\sum_{m=1}^{M}\sum_{n=1}^{N} X_{i+m,j+n,c} W_{m,n,c,k}
\]

di mana \(X\) adalah citra atau feature map masukan, \(W\) adalah kernel, \(b_k\) adalah bias kanal ke-\(k\), dan \(Y\) adalah feature map keluaran. Aktivasi non-linear menggunakan ReLU:

\[
f(x)=\max(0,x)
\]

Pada lapisan akhir, softmax mengubah logit \(z_i\) menjadi probabilitas kelas ke-\(i\):

\[
\hat{y_i} = \frac{e^{z_i}}{\sum_{j=1}^{K}e^{z_j}}
\]

Fungsi loss yang digunakan untuk klasifikasi multikelas adalah categorical cross-entropy:

\[
L = -\frac{1}{N}\sum_{n=1}^{N}\sum_{i=1}^{K} y_{n,i}\log(\hat{y}_{n,i})
\]

Parameter model diperbarui dengan optimizer Adam. Pembaruan momen pertama dan kedua ditulis sebagai:

\[
m_t = \beta_1 m_{t-1} + (1-\beta_1)g_t
\]

\[
v_t = \beta_2 v_{t-1} + (1-\beta_2)g_t^2
\]

\[
\theta_t = \theta_{t-1} - \alpha \frac{\hat{m}_t}{\sqrt{\hat{v}_t}+\epsilon}
\]

Evaluasi model menggunakan akurasi, precision, recall, dan F1-score:

\[
Accuracy = \frac{TP+TN}{TP+TN+FP+FN}
\]

\[
Precision = \frac{TP}{TP+FP}
\]

\[
Recall = \frac{TP}{TP+FN}
\]

\[
F1 = 2 \times \frac{Precision \times Recall}{Precision + Recall}
\]

## 3. Hasil

Eksperimen CNN kustom menunjukkan peningkatan bertahap dari akurasi latih 26,57% pada epoch pertama menjadi 68,79% pada epoch ke-20. Akurasi validasi naik dari 35,14% menjadi 70,97%, sedangkan evaluasi data uji menghasilkan loss 0,9497 dan akurasi 70,69%. Pola ini menunjukkan bahwa model belajar secara stabil, tetapi kapasitas representasinya belum cukup kuat untuk membedakan semua penyakit dengan presisi tinggi.

EfficientNetB0 memberikan hasil paling baik. Akurasi validasi meningkat dari 65,94% pada epoch pertama menjadi 89,44% pada epoch ke-20 dengan val_loss 0,3199. Model ini mencapai peningkatan cepat sejak awal pelatihan dan tetap stabil sampai epoch terakhir. Sebaliknya, InceptionResNetV2 menghasilkan akurasi uji 45,76% dengan loss 1,4660. Classification report pada notebook menunjukkan akurasi keseluruhan 0,17 pada matriks prediksi tertentu, dengan bias prediksi kuat pada kelas early blight. Ketidaksesuaian antara akurasi evaluasi dan laporan klasifikasi mengindikasikan perlunya audit ulang urutan label, generator data, dan kesesuaian preprocessing.

![Perbandingan performa model](figures/model_performance.png)

**Gambar 2.** Perbandingan performa model berdasarkan metrik utama pada notebook.

**Tabel 3. Ringkasan hasil eksperimen**

| Model | Metrik terbaik dari notebook | Loss | Akurasi |
|---|---|---:|---:|
| CNN kustom | Uji | 0,9497 | 70,69% |
| EfficientNetB0 | Validasi | 0,3199 | 89,44% |
| InceptionResNetV2 | Uji | 1,4660 | 45,76% |

Hasil tersebut menempatkan EfficientNetB0 sebagai kandidat utama untuk pengembangan lanjutan. CNN kustom tetap berguna sebagai baseline karena arsitekturnya lebih mudah dijelaskan dan tidak bergantung pada backbone pralatih. InceptionResNetV2 belum layak dijadikan model utama pada konfigurasi saat ini karena epoch pelatihan terlalu sedikit untuk menstabilkan kepala klasifikasi pada dataset enam kelas.

## 4. Pembahasan

Keunggulan EfficientNetB0 pada eksperimen ini sejalan dengan karakter transfer learning: fitur awal seperti tepi, tekstur, kontras, dan pola bentuk sudah tersedia dari pelatihan sebelumnya, sehingga model tidak perlu belajar dari nol. Pada dataset daun tomat yang relatif terstruktur, fitur tersebut cukup membantu memisahkan kelas sehat, bercak, kapang, dan virus. Studi terkait tomat juga menunjukkan bahwa arsitektur transfer learning seperti Inception-V3, VGG-19, MobileNetV2, dan CNN berbasis Android dapat memberi performa kompetitif jika preprocessing, augmentasi, dan optimizer disetel dengan baik [1], [3], [6]. Performa 89,44% tetap hati-hati karena langsung diambil dari notebook penelitian.

CNN kustom mencapai 70,69% pada data uji. Nilai ini wajar untuk baseline tanpa bobot pralatih. Kenaikan validasi sampai 70,97% menunjukkan model belajar, tetapi masih perlu augmentasi, regularisasi, penjadwalan learning rate, dan evaluasi per kelas. Penelitian pada daun padi, cabai, dan jagung menegaskan bahwa split data, augmentasi, dan pemilihan backbone dapat mengubah akurasi secara signifikan [16], [17], [33]. Kajian DenseNet pada cabai juga memperkuat pemilihan backbone sesuai gejala visual [30]. Karena dataset lokal hampir seimbang, masalah utama kemungkinan bukan ketimpangan kelas, melainkan kemiripan visual penyakit dan kapasitas fitur model.

Hasil InceptionResNetV2 perlu ditafsirkan dengan hati-hati. Arsitektur ini jauh lebih besar daripada EfficientNetB0 dan memiliki 55,29 juta parameter total, tetapi notebook hanya melatih dua epoch. Model besar dapat gagal mencapai performa optimal jika kepala klasifikasi belum konvergen, ukuran input terlalu kecil untuk detail lesi, atau pipeline generator tidak sinkron dengan urutan label. Classification report yang memusatkan prediksi pada early blight memperkuat dugaan adanya underfitting atau masalah evaluasi. Studi komparatif pada penyakit daun padi dan jagung juga menunjukkan bahwa arsitektur lebih besar tidak otomatis lebih baik; MobileNet atau EfficientNet varian tertentu dapat lebih stabil, cepat, dan akurat pada dataset pertanian [14], [15], [24].

Dari sisi aplikasi, EfficientNetB0 lebih menarik karena akurasinya tinggi dan ukuran modelnya relatif efisien. Sistem bantu diagnosis untuk petani membutuhkan inferensi cepat, kompatibilitas perangkat mobile, dan ketahanan pada citra lapangan dengan cahaya, sudut, latar, dan kualitas kamera yang bervariasi. Penelitian Android untuk daun tomat dan padi menunjukkan bahwa integrasi model ke perangkat lapangan memerlukan kompromi antara akurasi, ukuran model, dan kecepatan proses [6], [21], [27]. Kajian padi dan kelapa sawit juga mendukung arsitektur ringan pada tahap berikutnya [18], [26]. Karena dataset yang digunakan dalam folder ini sangat dominan citra terkurasi, validasi eksternal pada foto lapangan masih menjadi kebutuhan utama sebelum model digunakan sebagai rekomendasi agronomis.

Implikasi lain adalah kebutuhan menyelaraskan tujuan model dengan konteks penggunaan. Jika model ditujukan untuk skrining awal, akurasi tinggi pada validasi internal dapat diterima sebagai bukti awal. Namun, jika model dipakai untuk memberi rekomendasi tindakan budidaya, kesalahan prediksi antarpenyakit bisa berdampak pada pemilihan perlakuan yang keliru. Early blight, late blight, dan septoria leaf spot sama-sama menampilkan bercak daun, sehingga evaluasi per kelas harus menjadi prioritas. Dataset lapangan dengan variasi umur tanaman, tingkat keparahan gejala, dan latar belakang kebun akan membantu mengukur ketahanan model secara lebih realistis. Validasi semacam itu juga memperjelas apakah kesalahan berasal dari model, label, kualitas citra, atau pergeseran domain antara dataset dan kebun nyata berkelanjutan.

Secara metodologis, artikel ini juga menemukan dua hal yang perlu dibenahi pada riset berikutnya. Pertama, jumlah citra lokal tidak persis sama dengan catatan notebook, sehingga audit dataset harus dicatat dalam log eksperimen. Kedua, metrik setiap model belum sepenuhnya seragam: EfficientNetB0 dilaporkan dengan validasi, CNN dengan uji, dan InceptionResNetV2 dengan uji serta classification report yang tidak konsisten. Agar perbandingan lebih kuat, semua model sebaiknya diuji pada test set yang sama, memakai seed tetap, confusion matrix yang sama, dan metrik macro precision, macro recall, macro F1, serta akurasi. Praktik evaluasi semacam ini direkomendasikan dalam banyak studi klasifikasi penyakit daun berbasis CNN karena akurasi tunggal dapat menutupi kegagalan pada kelas tertentu [22], [25], [32]. Studi padi lain menekankan classification report, optimasi, dan pembeda kelas [28], [29], [31].

## 5. Kesimpulan

Penelitian ini menyimpulkan bahwa EfficientNetB0 merupakan model terbaik pada eksperimen folder riset daun tomat karena mencapai akurasi validasi 89,44% dengan loss 0,3199 setelah 20 epoch. CNN kustom berfungsi sebagai baseline yang cukup stabil dengan akurasi uji 70,69%, tetapi masih perlu peningkatan fitur dan regularisasi. InceptionResNetV2 belum menunjukkan performa memadai pada konfigurasi saat ini karena akurasi uji hanya 45,76% dan laporan klasifikasinya memperlihatkan bias prediksi.

Model yang paling layak dikembangkan adalah EfficientNetB0, terutama jika target lanjutannya adalah aplikasi bantu identifikasi penyakit daun tomat. Namun, sebelum diterapkan di lapangan, eksperimen perlu diseragamkan pada test set yang sama, ditambah validasi citra lapangan, confusion matrix per kelas, macro F1-score, serta audit label agar hasil tidak hanya tinggi pada data terkurasi tetapi juga andal pada kondisi nyata.

## Referensi

[1] A. Nurdin, D. S. Y. Kartika, and A. R. E. Najaf, "Klasifikasi Penyakit Daun Tomat dengan Metode Convolutional Neural Network Menggunakan Arsitektur Inception-V3," *Jurnal Ilmiah Informatika*, vol. 12, no. 2, pp. 114-119, 2024, doi: 10.33884/jif.v12i02.9162.

[2] W. F. Zalmi, P. H. Saputro, J. Sitanggang, and K. Leatemia, "Penerapan Convolutional Neural Network (CNN) untuk Klasifikasi Penyakit Daun Tomat," *Informatik: Jurnal Ilmu Komputer*, vol. 21, no. 2, 2025, doi: 10.52958/iftk.v21i2.11094.

[3] F. Handayani, Baidarus, Sunanto, B. A. Putra, C. Anggraini, and R. M. Taufiq, "Klasifikasi Citra Penyakit Daun Tomat Menggunakan Metode Convolutional Neural Network (CNN) dengan Arsitektur VGG-19," *Jurnal CoSciTech*, vol. 6, no. 3, 2026, doi: 10.37859/coscitech.v6i3.10699.

[4] M. Wahyuni, "Klasifikasi Penyakit Daun Tomat dengan Perbandingan Fungsi Aktivasi Multi Layer Perceptron," *Jurnal Minfo Polgan*, vol. 13, no. 2, 2024, doi: 10.33395/jmp.v13i2.14351.

[5] A. D. Shefira, "Klasifikasi Penyakit pada Daun Tomat Menggunakan Convolutional Neural Network," *Seminar Nasional Teknologi & Sains*, vol. 5, no. 1, pp. 211-217, 2026, doi: 10.29407/pp7es976.

[6] E. N. Rahmawati, T. Pinandita, M. A. Fitriani, and E. A. Pambudi, "Deteksi Penyakit Daun Tomat Real-Time pada Platform Android Berbasis Convolutional Neural Network," *Jurnal Pendidikan dan Teknologi Indonesia*, 2025, doi: 10.52436/1.jpti.964.

[7] R. A. Kurniawan, A. Sunyoto, and A. Nasiri, "Pengaruh Arsitektur Convolutional Neural Network untuk Klasifikasi Penyakit Daun Tomat," *TEKNIMEDIA: Teknologi Informasi dan Multimedia*, vol. 4, no. 2, 2023, doi: 10.46764/teknimedia.v4i2.111.

[8] R. Soekarta, N. Nurdjan, and A. Syah, "Klasifikasi Penyakit Tanaman Tomat Menggunakan Metode Convolutional Neural Network (CNN)," *Insect (Informatics and Security): Jurnal Teknik Informatika*, vol. 8, no. 2, pp. 143-151, 2023, doi: 10.33506/insect.v8i2.2356.

[9] D. D. Nanda and A. P. Wibowo, "Deteksi Otomatis Penyakit Layu Fusarium pada Daun Tomat Menggunakan Convolutional Neural Network Berbasis Ekstraksi Citra RGB," *Jurnal Informatika Teknologi dan Sains*, vol. 7, no. 4, 2025, doi: 10.51401/jinteks.v7i4.6918.

[10] A. P. Aryaputra, D. W. Widodo, and A. Sanjaya, "Klasifikasi Penyakit Daun Tomat Menggunakan Algoritma CNN MobileNetV2," *Prosiding SEMNAS INOTEK*, vol. 9, no. 1, 2025.

[11] A. S. Ardiansyah and A. Nugroho, "Klasifikasi Penyakit Daun Kopi dengan Arsitektur MobileNetV2," *Jurnal Ilmu Komputer dan Bisnis*, vol. 14, no. 1, pp. 66-73, 2023, doi: 10.47927/jikb.v14i1.622.

[12] D. Kurniawan, D. Triyanto, M. Wahyudi, L. Pujiastuti, Sumanto, and I. Chaidir, "Komparasi Algoritma K-Nearest Neighbor, Support Vector Machine, dan Neural Network untuk Klasifikasi Penyakit Daun Jeruk," *Jurnal Teknoinfo*, vol. 19, no. 2, pp. 288-294, 2025, doi: 10.33365/teknoinfo.v19i2.751.

[13] Sintia, N. Arifin, and C. N. Insani, "Implementasi MobileNetV2 pada Klasifikasi Penyakit Daun Bibit Kakao Berbasis Pengolahan Citra Digital," *Insect (Informatics and Security): Jurnal Teknik Informatika*, vol. 12, no. 1, 2026, doi: 10.33506/insect.v12i01.5396.

[14] R. M. Faz'rin, Martanto, Y. A. Wijaya, A. I. P. Sari, and N. D. Nuris, "Peningkatan Akurasi MobileNetV2 untuk Klasifikasi Penyakit Daun Jagung Berbasis Morfologi," *JSI (Jurnal Sistem Informasi) Universitas Suryadarma*, vol. 13, no. 1, 2026, doi: 10.35968/jsi.v13i1.1733.

[15] K. A. Tamayasa and L. J. E. Dewi, "Analisis Perbandingan Model Arsitektur MobileNetV2 dan EfficientNetB3 dalam Klasifikasi Penyakit Daun Jagung," *Jurnal Informatika dan Teknik Elektro Terapan*, vol. 14, no. 1, 2026, doi: 10.23960/jitet.v14i1.8624.

[16] F. N. Firdaus, "Analisis Kinerja MobileNetV2 dalam Klasifikasi Penyakit Daun Cabai Berdasarkan Citra," *Seminar Nasional Teknologi & Sains*, vol. 5, no. 1, 2026, doi: 10.29407/kjds0905.

[17] R. Jajila, N. A. Ramdhan, P. Wahyuningsih, and B. Irawan, "Optimasi MobileNetV2 dengan Transfer Learning untuk Klasifikasi Penyakit Daun Cabai," *Infotek: Jurnal Informatika dan Teknologi*, vol. 9, no. 1, pp. 296-307, 2026, doi: 10.29408/jit.v9i1.33812.

[18] H. P. Arianda and T. Y. Hadiwandra, "Implementation of Deep Learning for Disease Classification in Oil Palm Leaves Using the MobileNetV2 Architecture," *Jurnal CoSciTech*, vol. 6, no. 3, 2026, doi: 10.37859/coscitech.v6i3.10306.

[19] D. P. Ayuni, Jasril, M. Irsyad, F. Yanto, and S. Sanjaya, "Augmentasi Data pada Implementasi Convolutional Neural Network Arsitektur EfficientNet-B3 untuk Klasifikasi Penyakit Daun Padi," *ZONAsi: Jurnal Sistem Informasi*, vol. 5, no. 2, 2023, doi: 10.31849/zn.v5i2.13874.

[20] A. C. Milano, "Klasifikasi Penyakit Daun Padi Menggunakan Model Deep Learning EfficientNet-B6," *Jurnal Informatika dan Teknik Elektro Terapan*, vol. 12, no. 1, pp. 551-559, 2024, doi: 10.23960/jitet.v12i1.3855.

[21] B. Kusuma, T. I. Hermanto, and C. D. Lestari, "Optimasi dan Integrasi Convolutional Neural Network pada Aplikasi Android untuk Deteksi Penyakit Daun Padi," *Jurnal INSTEK*, vol. 9, no. 2, pp. 251-261, 2024, doi: 10.24252/instek.v9i2.49657.

[22] A. Suryadi and Suhirman, "Model Convolutional Neural Network Berbasis Data Lapangan untuk Deteksi Penyakit Daun Padi," *Edumatic: Jurnal Pendidikan Informatika*, vol. 9, no. 3, 2026, doi: 10.29408/edumatic.v9i3.32634.

[23] N. Istiqomah and Murinto, "Klasifikasi Penyakit Tanaman Padi Berbasis Citra Daun Menggunakan Convolutional Neural Network (CNN)," *Jurnal Sarjana Teknik Informatika*, vol. 12, no. 1, 2024, doi: 10.12928/jstie.v12i1.27314.

[24] M. Ulfi, M. I. A. Supriyanto, C. M. Sari, and S. A. Nuswantoro, "Identifikasi Penyakit pada Tanaman Padi Menggunakan Convolutional Neural Network (CNN)," *Jurnal Sains Komputer dan Teknologi Informasi*, vol. 7, no. 2, 2025, doi: 10.33084/jsakti.v7i2.10061.

[25] T. Y. Al Rajab and N. Nafiiyah, "Evaluasi Kinerja Model CNN Berbasis Transfer Learning dalam Klasifikasi Penyakit Daun Padi," *Jurnal Sistem Komputer dan Informatika (JSON)*, vol. 7, no. 3, 2026, doi: 10.30865/json.v7i3.9539.

[26] E. F. Pangestu and B. Irawan, "Klasifikasi Penyakit Tanaman Padi Menggunakan Metode Convolutional Neural Network dengan Arsitektur MobileNetV2," *Jurnal Informatika dan Teknik Elektro Terapan*, vol. 14, no. 1, 2026, doi: 10.23960/jitet.v14i1.8900.

[27] T. Turahman, E. Hasmin, and K. Aryasa, "Analisis Perbandingan Metode Convolutional Neural Network (CNN) dan MobileNet dalam Klasifikasi Penyakit Daun Padi," *Jurnal JTIK (Jurnal Teknologi Informasi dan Komunikasi)*, vol. 9, no. 1, pp. 368-377, 2025, doi: 10.35870/jtik.v9i1.3218.

[28] W. Ismawan and A. C. Fauzan, "Implementasi Algoritma Convolutional Neural Network untuk Klasifikasi Penyakit Daun pada Tanaman Padi," *JIK: Jurnal Ilmu Komputer*, 2025.

[29] P. Novantara, R. L. Firmansyah, and M. Arismawati, "Deteksi Hama Penyakit Daun Padi dengan Menggunakan Teknik Optimasi Deep Learning Convolutional Neural Network," *bit-Tech*, vol. 7, no. 3, 2025, doi: 10.32877/bt.v7i3.2284.

[30] N. U. Khasanah and M. Fachrie, "Klasifikasi Jenis Penyakit Tanaman Cabai Menggunakan Arsitektur DenseNet201," *SINTECH (Science and Information Technology) Journal*, vol. 7, no. 3, 2024, doi: 10.31598/sintechjournal.v7i3.1708.

[31] S. Suhendar, A. Purnama, and E. Fauzi, "Deteksi Penyakit pada Daun Tanaman Padi Menggunakan Metode Convolutional Neural Network," *Jurnal Ilmiah Informatika Global*, vol. 14, no. 3, pp. 62-67, 2023, doi: 10.36982/jiig.v14i3.3478.

[32] S. Azizah, A. I. Pradana, and D. Hartanti, "Identifikasi Kesehatan Daun Tanaman Padi Menggunakan Klasifikasi Biner Sehat dan Tidak Sehat dengan Algoritma Convolutional Neural Network (CNN) di Kabupaten Klaten," *Komputika: Jurnal Sistem Komputer*, vol. 13, no. 2, 2024, doi: 10.34010/komputika.v13i2.12771.

[33] F. Y. A'La, N. Ngaeni, A. B. Setiawan, R. A. S. Prayoga, H. Imaduddin, and A. N. Hidayati, "Improving Convolutional Neural Network Accuracy with Data Augmentation in Rice Leaf Disease Detection," in *2025 International Conference on Applied Artificial Intelligence, Data Engineering and Sciences (ICAIDES)*, Jakarta, Indonesia, 2025, pp. 1-5, doi: 10.1109/ICAIDES67265.2025.11404086.
