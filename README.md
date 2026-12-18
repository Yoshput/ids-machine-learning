# Intrusion Detection System (IDS) dengan Machine Learning

Implementasi ulang notebook Kaggle **[Understanding Intrusion Detection](https://www.kaggle.com/code/anirudh257/understanding-intrusion-detection)** menggunakan dataset **[what0919/intrusion-detection](https://www.kaggle.com/datasets/what0919/intrusion-detection)** (`Train_data.csv` 125.973 baris, `test_data.csv` 10.000 baris, 5 kelas: `normal`, `dos`, `r2l`, `probe`, `u2r`).

## Struktur Proyek
- `understanding_intrusion_detection.py` — Skrip Python implementasi ulang pipeline (preprocessing, seleksi fitur 3 tahap, pelatihan & evaluasi 6 model ML).
- `understanding_intrusion_detection.ipynb` — Notebook referensi asli yang dipelajari.
- `requirements.txt` — Dependensi Python.

## Alur Pipeline
1. **Preprocessing:** Drop `Unnamed: 0` pada data uji, `LabelEncoder` untuk `protocol_type` dan target `xAttack`, serta menghapus `num_outbound_cmds` (standar deviasi = 0) → 40 fitur.
2. **Seleksi Fitur 3 Tahap:**
   - Menghapus 9 fitur dengan standar deviasi terkecil (`stdrop`) → 31 fitur.
   - Mengambil gabungan Top-12 *feature importance* dari 4 model ensemble (AdaBoost, RandomForest, ExtraTrees, GradientBoosting) → 22 fitur.
   - Menghapus 3 fitur berkorelasi tinggi (`flag`, `dst_host_serror_rate`, `serror_rate`) → 19 fitur final.
3. **Model yang Dievaluasi:** `LinearRegression` (baseline), `AdaBoostClassifier`, `RandomForestClassifier`, `ExtraTreesClassifier`, `GradientBoostingClassifier`, dan `MLPClassifier`.

## Cara Menjalankan
```bash
pip install -r requirements.txt
# Letakkan Train_data.csv dan test_data.csv ke folder data/
python understanding_intrusion_detection.py
```
