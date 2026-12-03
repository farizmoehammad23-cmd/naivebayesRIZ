# Naive Bayes Streamlit Dashboard

Dashboard klasifikasi menggunakan Gaussian Naive Bayes.

## Fitur
- Upload dataset CSV
- Pilih kolom target dan fitur prediktor
- Menangani fitur numerik dan kategorik
- Imputasi missing value melalui pipeline
- Train-test split dengan stratifikasi
- Evaluasi Accuracy, Precision, Recall, F1-score
- Confusion matrix dan classification report
- Unduh hasil prediksi
- Prediksi satu data baru melalui form

## Menjalankan di komputer lokal

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy melalui GitHub ke Streamlit Community Cloud
1. Buat repository baru di GitHub.
2. Upload `app.py`, `requirements.txt`, dan `README.md` ke root repository.
3. Buka https://share.streamlit.io/ dan login dengan GitHub.
4. Pilih **Create app**, lalu pilih repository dan branch.
5. Isi Main file path dengan `app.py`.
6. Klik **Deploy**.

Dataset tidak perlu diunggah ke GitHub. Pengguna aplikasi dapat mengunggah CSV langsung melalui dashboard.
