# Paradoks “Hadir Fisik tetapi Pasif” (*Silent Attenders*) dalam Pembelajaran Berbasis LMS

Repositori data terbuka (*open data*) dan kode reproduksibilitas untuk manuskrip penelitian:

> **Kurniawan, Y., & Payong, M. R. (2026).** *Paradoks “Hadir Fisik tetapi Pasif” (Silent Attenders) dalam Pembelajaran Berbasis LMS: Analisis Empiris Hubungan Presensi, Interaksi Sesi, dan Capaian Akademik Mahasiswa.* Program Studi Pendidikan Guru Sekolah Dasar, Fakultas Ilmu Pendidikan, Universitas Katolik Indonesia Santu Paulus Ruteng.

---

## Struktur Repositori

```text
silent-attenders-lms-paradox/
├── data/
│   └── dataset_silent_attenders_edukati_435mhs.csv          # Dataset teranonimisasi (N = 435 mahasiswa)
├── src/
│   └── analisis_silent_attenders.py                        # Skrip lengkap komparatif, TOST, sensitivitas & regresi
├── results/
│   ├── tables/
│   │   ├── tabel1_perbandingan_tipologi.csv                # Tabel 1: Statistik deskriptif, Kruskal-Wallis, ANOVA, Chi-Square
│   │   ├── tabel1b_uji_posthoc_mannwhitney_33uji.csv       # Uji lanjut Mann-Whitney U & koreksi Holm-Bonferroni (33 uji)
│   │   ├── tabel1c_uji_kesetaraan_tost_bootstrap.csv       # Uji kesetaraan TOST (±5,0 poin) & IK 95% Welch/Bootstrap
│   │   ├── tabel2_analisis_sensitivitas_ambang.csv         # Tabel 2: Analisis sensitivitas 10 kombinasi ambang batas
│   │   ├── tabel3_regresi_ols_hierarkis.csv              # Tabel 3: Regresi OLS hierarkis (Nilai Akhir, UAS, Pra-UAS) & HC3
│   │   ├── tabel3b_regresi_logistik_risiko.csv             # Regresi logistik biner status risiko akademik (Odds Ratio)
│   │   └── tabel3c_uji_ketahanan_robustness.csv            # Robustness checks (Course FE, Class FE, Mixed Model)
│   └── figures/
│       ├── Gambar1_Tipologi_Silent_Attenders.png           # Gambar 1: Pemetaan tipologi (jitter) & boxplot Nilai Akhir (300 DPI)
│       └── Gambar2_Risiko_dan_Komponen_Evaluasi.png        # Gambar 2: Proporsi risiko gagal & profil komponen evaluasi (300 DPI)
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Deskripsi Dataset (`dataset_silent_attenders_edukati_435mhs.csv`)

Dataset mencakup **435 catatan mahasiswa unik** (*anonymized*) pada **10 kelas paralel** dan **3 mata kuliah** (*Penelitian Pendidikan*, *Konsep Dasar Fisika SD*, dan *Komunikasi Pendidikan*) di Program Studi Pendidikan Guru Sekolah Dasar (PGSD), Universitas Katolik Indonesia Santu Paulus Ruteng, yang diekstraksi dari sistem **Edukati SEVIMA** selama 11 sesi pertemuan pra-UAS:

| Kolom | Tipe | Deskripsi |
| :--- | :--- | :--- |
| `student_id` | String | Kode identitas mahasiswa teranonimisasi (`MHS_001` – `MHS_435`) |
| `course_id` / `course_name` | String | Kode (`MK_1`–`MK_3`) dan nama mata kuliah |
| `class_id` / `sks` | String / Int | Kode kelas paralel (`KLS_01` – `KLS_10`) dan bobot SKS |
| `ses_presensi_pct` | Float | Persentase presensi sesi pertemuan pra-UAS (0–100%, diskret kelipatan 1/11) |
| `ses_interaksi_pct` | Float | Persentase interaksi aktif sesi pada Edukati SEVIMA (0–100%) |
| `ses_feedback_pct` | Float | Persentase responsivitas umpan balik formatif (0–100%) |
| `lms_total_clicks` | Int | Total klik aktivitas belajar di Edukati SEVIMA |
| `access_interval_std_days` | Float | Simpangan baku selang waktu antar-akses LMS (hari) |
| `avg_hours_before_deadline` | Float | Rata-rata waktu pengumpulan tugas sebelum tenggat (jam) |
| `tugas_avg`, `quiz_avg`, `uts_score`, `uas_score` | Float | Komponen evaluasi akademik (skala 0–100) |
| `nilai_akhir` | Float | Nilai akhir kumulatif mata kuliah (skala 0–100) |
| `nilai_pra_uas_keseluruhan` | Float | Indeks tertimbang Tugas (20%), Kuis (15%), dan UTS (30%) dinormalkan ke 0–100 |
| `skor_pra_uas_kuis_uts` | Float | Indeks evaluasi pra-UAS murni Kuis (15%) dan UTS (30%) dinormalkan ke 0–100 |
| `status_risiko` | Int | Indikator risiko akademik (`1` = Nilai Akhir < 65,0; `0` = Lulus ≥ 65,0) |
| `tipologi_partisipasi` | String | Klasifikasi utama (`Hadir Aktif`, `Silent Attenders`, `Presensi Rendah`) |
| `kode_tipologi` | Int | Kode numerik tipologi (`1` = Hadir Aktif, `2` = Silent Attenders, `3` = Presensi Rendah) |

---

## Cara Menjalankan Reproduksi Analisis

1. Kloning repositori ini dan masuk ke direktori proyek:
   ```bash
   git clone https://github.com/yohaneskurniawan/silent-attenders-lms-paradox.git
   cd silent-attenders-lms-paradox
   ```
2. Instal dependensi Python:
   ```bash
   pip install -r requirements.txt
   ```
3. Jalankan skrip analisis utama:
   ```bash
   python src/analisis_silent_attenders.py
   ```
Seluruh tabel luaran CSV (`results/tables/`) dan grafik beresolusi tinggi (`results/figures/`) akan otomatis direproduksi.
