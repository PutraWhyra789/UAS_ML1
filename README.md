# Klasifikasi Digit Tulisan Tangan (0-9)

Proyek UAS Machine Learning — klasifikasi angka tulisan tangan 0-9 menggunakan 6 model pembanding dengan 5-Fold Stratified Cross-Validation dan augmentasi data.

## Ringkasan Hasil

| Peringkat | Model | Rata-rata Akurasi (5-Fold CV) |
|:---:|---|:---:|
| 1 | ResNet18 (Transfer Learning) | 98.00% |
| 2 | MobileNetV2 (Transfer Learning) | 97.00% |
| 3 | Custom CNN (from scratch) | 96.00% |
| 4 | SVM (Tanpa PCA) — Baseline UTS | 83.00% |
| 5 | Random Forest | 69.00% |
| 6 | SVM + PCA | 31.00% |

Model produksi demo Streamlit: **MobileNetV2** (97.00%) disimpan di `outputs/mobilenetv2.pth`.
Model terbaik PyTorch dari hasil CV: **ResNet18** (98.00%) disimpan di `outputs/best_model.pth` saat eksperimen dijalankan ulang.

## Struktur Direktori

```
├── Dataset/              # Dataset citra digit 0-9 (100 gambar)
├── outputs/              # Hasil eksperimen (grafik, model, CSV)
│   ├── mobilenetv2.pth   # Bobot model produksi demo (MobileNetV2)
│   ├── best_model.pth    # Bobot model PyTorch terbaik dari hasil CV
│   ├── best_model_info.json
│   ├── model_comparison.png
│   ├── confusion_matrix_*.png
│   ├── gradcam_resnet18_digit.png
│   ├── lime_resnet18_digit.png
│   └── model_comparison.csv
├── src/                  # Kode sumber eksperimen
│   ├── run_experiment.py     # Eksperimen utama (5-Fold CV)
│   ├── save_final_plots.py   # Training model produksi + visualisasi XAI
│   ├── create_notebook.py    # Generator Jupyter Notebook
│   ├── check_data.py         # Inspeksi dataset
│   └── test_speed.py         # Benchmark kecepatan
├── app.py                # Aplikasi Streamlit (unggah gambar + prediksi)
├── predict.py            # Demo CLI (prediksi dari terminal)
├── experiment.ipynb      # Jupyter Notebook eksperimen
├── PLAN.md               # Laporan eksperimen lengkap
├── VALIDASI_REFERENSI_JURNAL.md  # Validasi referensi jurnal
├── RANCANGAN.md          # Rancangan awal eksperimen
└── uv.lock               # Lock file dependensi
```

## Setup

Proyek menggunakan **Python 3.12** dengan **uv** sebagai package manager.

```bash
# Virtual environment sudah tersedia di .venv
# Install dependensi
uv pip install -r <(uv pip freeze)

# Atau instal langsung paket utama
uv pip install torch torchvision numpy pandas matplotlib scikit-learn seaborn pillow jupyter nbconvert lime scikit-image captum streamlit streamlit-drawable-canvas
```

## Menjalankan Eksperimen

### Eksperimen utama (5-Fold Cross-Validation):
```bash
uv run python src/run_experiment.py
```

### Training model produksi + visualisasi Grad-CAM & LIME:
```bash
uv run python src/save_final_plots.py
```

### Notebook Jupyter:
```bash
uv run python src/create_notebook.py   # Generate ulang notebook
uv run jupyter nbconvert --to notebook --execute --inplace experiment.ipynb
```

## Demo

### Aplikasi Web (Streamlit):
```bash
uv run streamlit run app.py
```
Unggah gambar digit tulisan tangan (JPG/PNG) untuk mendapatkan prediksi.

### CLI:
```bash
uv run python predict.py Dataset/5/5_10.jpg
```

## Dataset

100 citra tulisan tangan angka 0-9 (10 gambar per kelas). Setiap citra difoto dari tulisan tangan asli di kertas, bukan sintetis. Pembagian data: 60% latih, 20% validasi, 20% uji (terstratifikasi).

## Metodologi

- **Validasi**: 5-Fold Stratified Cross-Validation — setiap gambar diuji tepat satu kali.
- **Augmentasi**: Offline 10x lipat hanya pada data training (rotasi, translasi, skala, jitter warna). Data uji tidak di-augmentasi untuk mencegah kebocoran data.
- **Hyperparameter Tuning**: Nested GridSearchCV (3-Fold inner CV) untuk SVM dan Random Forest di setiap lipatan.
- **XAI**: Grad-CAM (perbandingan 3 model CNN) dan LIME (perbandingan SVM baseline vs Custom CNN).

## Referensi Jurnal

| ID | Artikel | Tahun |
|:---:|---|:---:|
| R1 | Ramesh et al., *KHDR using PCA and SVM Classifier* | 2022 |
| R2 | Senthil et al., *Efficient CNN with squirrel optimizer* | 2021 |
| R3 | Shawon et al., *Bengali Handwritten Digit Recognition with XAI* | 2022 |
| R4 | Chen et al., *Assessing Four Neural Networks on MNIST* | 2024 |

Detail validasi referensi: `VALIDASI_REFERENSI_JURNAL.md`
