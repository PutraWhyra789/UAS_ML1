# Klasifikasi Digit Tulisan Tangan 0-9

Proyek UAS Machine Learning untuk klasifikasi angka tulisan tangan 0-9 dari 100 citra foto asli. Eksperimen membandingkan model Machine Learning dari UTS dengan model Deep Learning tambahan pada UAS menggunakan 5-Fold Stratified Cross-Validation dan augmentasi data latih.

## Ringkasan Hasil

| Peringkat | Model | Rata-rata Akurasi | Deviasi standar |
|:---:|---|:---:|:---:|
| 1 | ResNet18 (Transfer Learning) | 98.00% | 4.00% |
| 2 | MobileNetV2 (Transfer Learning) | 97.00% | 4.00% |
| 3 | Custom CNN | 96.00% | 2.00% |
| 4 | SVM (Baseline UTS) | 83.00% | 7.48% |
| 5 | Random Forest | 69.00% | 6.63% |
| 6 | SVM + PCA | 31.00% | 11.58% |

`outputs/best_model.pth` berisi model terbaik secara dinamis berdasarkan `outputs/model_comparison.csv`. Pada hasil saat ini, model terbaik adalah **ResNet18**. Untuk demo Streamlit dan CLI, proyek memakai **MobileNetV2** melalui `outputs/mobilenetv2.pth` karena akurasinya masih tinggi dan modelnya lebih ringan untuk demo interaktif.

## Struktur Proyek

```text
Dataset/                     Dataset citra digit 0-9, 10 gambar per kelas
outputs/                     Hasil eksperimen, model, grafik, dan evaluasi
src/                         Kode eksperimen dan utilitas
app.py                       Demo Streamlit
predict.py                   Demo prediksi melalui CLI
experiment.ipynb             Notebook eksperimen
README.md                    Dokumentasi proyek
```

## File Penting

| File | Fungsi |
|---|---|
| `src/run_experiment.py` | Menjalankan eksperimen 5-Fold CV, menyimpan metrik, dan memilih `best_model.pth` secara dinamis |
| `src/save_final_plots.py` | Melatih model akhir dan menyimpan grafik/XAI |
| `src/save_best_model.py` | Utilitas penyimpanan model terbaik |
| `src/check_data.py` | Memeriksa struktur dan distribusi dataset |
| `src/test_speed.py` | Menguji waktu inferensi model |
| `outputs/model_comparison.csv` | Tabel hasil evaluasi semua model |
| `outputs/best_model_info.json` | Metadata model terbaik yang tersimpan |
| `outputs/best_model.pth` | Bobot model terbaik saat ini, yaitu ResNet18 |
| `outputs/mobilenetv2.pth` | Bobot MobileNetV2 untuk demo Streamlit dan CLI |
| `outputs/model_comparison.png` | Grafik perbandingan akurasi model |
| `outputs/confusion_matrix_*.png` | Confusion matrix setiap model |

## Setup

Proyek menggunakan Python dengan `uv`. Jika environment sudah tersedia, perintah dapat dijalankan langsung dengan `uv run`.

```bash
uv pip install torch torchvision numpy pandas matplotlib scikit-learn seaborn pillow jupyter nbconvert lime scikit-image captum streamlit streamlit-drawable-canvas
```

## Menjalankan Eksperimen

Eksperimen utama:

```bash
uv run python src/run_experiment.py
```

Membuat grafik akhir, model demo, dan visualisasi XAI:

```bash
uv run python src/save_final_plots.py
```

## Demo

Demo Streamlit:

```bash
uv run streamlit run app.py
```

Demo CLI:

```bash
uv run python predict.py Dataset/5/5_10.jpg
```

Kedua demo memakai MobileNetV2 dari `outputs/mobilenetv2.pth`.

## Metodologi

- Dataset berisi 100 gambar digit tulisan tangan, 10 gambar untuk setiap kelas 0-9.
- Evaluasi memakai 5-Fold Stratified Cross-Validation.
- Augmentasi offline diterapkan hanya pada data latih setiap fold.
- Model Machine Learning: SVM baseline UTS, SVM + PCA, dan Random Forest.
- Model Deep Learning: Custom CNN, ResNet18, dan MobileNetV2.
- Interpretasi model memakai Grad-CAM dan LIME.
