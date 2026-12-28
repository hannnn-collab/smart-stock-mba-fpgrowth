# Smart Stock & POS Analytics — Market Basket Analysis (FP-Growth)

Dashboard analitik interaktif berbasis **Streamlit** dan **Plotly** untuk analisis pola asosiasi pembelian pelanggan (*Market Basket Analysis*) menggunakan algoritma **FP-Growth**, dikembangkan dalam konteks studi kasus **Smart Stock & POS System — PT Handita**.

## Fitur Utama

1. **Ringkasan & EDA**: Metrik pra-pemrosesan (sesuai Tabel 4.1), KPI cards dengan mini *sparkline*, 15 produk terlaris, distribusi ukuran keranjang, tren transaksi bulanan, dan ekspor CSV.
2. **Eksplorasi FP-Growth & Uji Sensitivitas**:
   - Toolbar preset cepat (`Proposal 0.001 / 0.1`, `Sensitif`, `Ketat`, dan `Kustom`).
   - Tabel aturan asosiasi interaktif dengan progress bar untuk `Confidence` & `Lift` (format 4 desimal) dan pencarian produk.
   - Visualisasi *Scatter Plot* (Support vs Confidence vs Lift), **Network Graph asosiasi produk interaktif**, serta matriks & heatmap uji sensitivitas 20 kombinasi parameter (Tabel 4.2).
3. **Simulasi Bundling POS (`@st.fragment`)**: Simulator keranjang kasir real-time untuk seluruh produk, tombol preset keranjang populer, rekomendasi *cross-selling* lengkap dengan saran bisnis (Paket Bundling / Penataan Rak / Evaluasi Konteks), dan *fallback* transparan saat aturan kosong.
4. **Benchmark FP-Growth vs Apriori (`@st.fragment`)**: Pengujian waktu eksekusi *on-demand* pada beberapa nilai `min_support` dengan `low_memory=True`, verifikasi 100% kesesuaian jumlah itemset, grafik perbandingan runtime, rasio *speedup*, dan ekspor CSV.
5. **Data & Upload CSV Kustom**: Unggah data transaksi POS sendiri dengan pemetaan kolom fleksibel (*auto-detect* 1 kolom `No_Struk`/`Invoice_ID` atau gabungan 2 kolom `Member + Tanggal`), pratinjau data, dan template CSV contoh.

## Menjalankan Secara Lokal

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy ke Streamlit Community Cloud

1. Buka [share.streamlit.io](https://share.streamlit.io) dan masuk menggunakan akun GitHub.
2. Klik **Create app** → pilih repositori `smart-stock-mba-fpgrowth`.
3. Pilih branch `main` dan file utama `app.py`.
4. Klik **Deploy!** — aplikasi akan otomatis ter-build dan mendapatkan URL `*.streamlit.app`.

---

**Kredit Akademik**: Handy Wahyu Pratama (`A11.2024.15815`) — Data Mining (*Penerapan Algoritma FP-Growth untuk Analisis Pola Asosiasi Pembelian Pelanggan pada Dataset Groceries*).
