"""
Analisis Empiris Paradoks "Hadir Fisik tetapi Pasif" (Silent Attenders)
dalam Pembelajaran Berbasis Edukati SEVIMA

Penulis: Yohanes Kurniawan & Marselus Ruben Payong
Afiliasi: Program Studi Pendidikan Guru Sekolah Dasar, Fakultas Ilmu Pendidikan,
          Universitas Katolik Indonesia Santu Paulus Ruteng
Dataset: N = 435 mahasiswa unik pada 10 kelas paralel dan 3 mata kuliah

Skrip ini mereproduksi seluruh analisis dalam manuskrip Revisi 3:
1. Statistik deskriptif & uji komparatif (Kruskal-Wallis H, ANOVA F, Chi-Square).
2. Uji lanjut berpasangan Mann-Whitney U dengan koreksi Holm-Bonferroni di seluruh
   keluarga 33 uji (11 indikator x 3 pasangan kelompok).
3. Analisis perbandingan khusus Silent Attenders vs. Presensi Rendah: selisih rerata,
   IK 95% Welch & bootstrap 5.000 resampel (seed 42), serta uji kesetaraan
   Two One-Sided Tests (TOST) pada margin ±5,0 poin.
4. Analisis sensitivitas komprehensif pada 10 kombinasi ambang batas presensi (80%, 85%)
   dan interaksi (20%, 25%, 30%, 35%, 40%).
5. Regresi linier berganda hierarkis (OLS untuk Nilai Akhir, Skor UAS, dan Evaluasi
   Pra-UAS Murni Kuis-UTS) lengkap dengan beta terstandardisasi, VIF, dan galat baku
   robust HC3.
6. Uji ketahanan model (robustness checks): Nilai Pra-UAS Keseluruhan, Course Fixed
   Effects, Class Fixed Effects (10 kelas), Random-Intercept Mixed Model, dan Regresi
   Logistik Biner untuk status risiko akademik (Odds Ratio).
7. Visualisasi publikasi resolusi tinggi (300 DPI) untuk Gambar 1 dan Gambar 2.
"""

import os
import warnings
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.outliers_influence import variance_inflation_factor
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns


def muat_dan_validasi_data(path_csv: str) -> pd.DataFrame:
    """Memuat dataset teranonimisasi dan menghitung indeks evaluasi pra-UAS."""
    df = pd.read_csv(path_csv)

    kondisi_aktif = (df["ses_presensi_pct"] >= 85.0) & (df["ses_interaksi_pct"] >= 30.0)
    kondisi_silent = (df["ses_presensi_pct"] >= 85.0) & (df["ses_interaksi_pct"] < 30.0)
    kondisi_rendah = df["ses_presensi_pct"] < 85.0

    df["tipologi_partisipasi"] = np.select(
        [kondisi_aktif, kondisi_silent, kondisi_rendah],
        ["Hadir Aktif", "Silent Attenders", "Presensi Rendah"],
        default="Lainnya",
    )
    urutan = ["Hadir Aktif", "Silent Attenders", "Presensi Rendah"]
    df["tipologi_partisipasi"] = pd.Categorical(
        df["tipologi_partisipasi"], categories=urutan, ordered=True
    )

    # Indeks pra-UAS sesuai Subbab 2.2
    df["nilai_pra_uas_keseluruhan"] = (
        0.20 * df["tugas_avg"] + 0.15 * df["quiz_avg"] + 0.30 * df["uts_score"]
    ) / 0.65
    df["skor_pra_uas"] = (0.15 * df["quiz_avg"] + 0.30 * df["uts_score"]) / 0.45
    return df


def analisis_komparatif_dan_posthoc(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Menghitung Tabel 1 (Kruskal-Wallis, ANOVA, Chi-Square) dan 33 uji Mann-Whitney U (Holm)."""
    variabel_uji = [
        ("ses_presensi_pct", "Presensi Sesi (%)"),
        ("ses_interaksi_pct", "Interaksi Aktif Sesi (%)"),
        ("ses_feedback_pct", "Responsivitas Umpan Balik (%)"),
        ("lms_total_clicks", "Total Klik Aktivitas LMS"),
        ("access_interval_std_days", "Ketidakteraturan Akses (SD Hari)"),
        ("avg_hours_before_deadline", "Waktu Kumpul Sebelum DL (Jam)"),
        ("tugas_avg", "Rata-rata Nilai Tugas"),
        ("quiz_avg", "Rata-rata Nilai Kuis"),
        ("uts_score", "Skor Ujian Tengah Semester (UTS)"),
        ("uas_score", "Skor Ujian Akhir Semester (UAS)"),
        ("nilai_akhir", "Nilai Akhir Mata Kuliah"),
    ]

    g_aktif = df[df["tipologi_partisipasi"] == "Hadir Aktif"]
    g_silent = df[df["tipologi_partisipasi"] == "Silent Attenders"]
    g_rendah = df[df["tipologi_partisipasi"] == "Presensi Rendah"]

    baris_tabel1 = []
    baris_posthoc = []

    for col, label in variabel_uji:
        kw_h, kw_p = stats.kruskal(g_aktif[col], g_silent[col], g_rendah[col])
        f_stat, f_p = stats.f_oneway(g_aktif[col], g_silent[col], g_rendah[col])

        baris_tabel1.append({
            "Indikator": label,
            "Hadir_Aktif_Mean": round(g_aktif[col].mean(), 2),
            "Hadir_Aktif_SD": round(g_aktif[col].std(), 2),
            "Silent_Attenders_Mean": round(g_silent[col].mean(), 2),
            "Silent_Attenders_SD": round(g_silent[col].std(), 2),
            "Presensi_Rendah_Mean": round(g_rendah[col].mean(), 2),
            "Presensi_Rendah_SD": round(g_rendah[col].std(), 2),
            "Kruskal_Wallis_H": round(kw_h, 2),
            "p_value_KW": f"{kw_p:.4e}",
            "ANOVA_F": round(f_stat, 2),
            "p_value_ANOVA": f"{f_p:.4e}",
        })

        pasangan = [
            ("Hadir Aktif vs. Silent Attenders", g_aktif[col], g_silent[col]),
            ("Hadir Aktif vs. Presensi Rendah", g_aktif[col], g_rendah[col]),
            ("Silent Attenders vs. Presensi Rendah", g_silent[col], g_rendah[col]),
        ]
        for nama_pasangan, s1, s2 in pasangan:
            u_val, p_val = stats.mannwhitneyu(s1, s2, alternative="two-sided")
            baris_posthoc.append({
                "Indikator": label,
                "Pasangan_Kelompok": nama_pasangan,
                "MannWhitney_U": round(u_val, 1),
                "p_raw": round(p_val, 6),
            })

    # Koreksi Holm-Bonferroni di seluruh keluarga 33 uji (11 indikator x 3 pasangan)
    df_posthoc = pd.DataFrame(baris_posthoc)
    df_posthoc["p_Holm_33uji"] = multipletests(df_posthoc["p_raw"], method="holm")[1].round(6)

    # Uji Chi-Square status risiko akademik (Nilai Akhir < 65,0)
    ct_risiko = pd.crosstab(df["tipologi_partisipasi"], df["status_risiko"])
    chi2, p_chi, dof, _ = stats.chi2_contingency(ct_risiko)

    baris_tabel1.append({
        "Indikator": "Proporsi Risiko Gagal (< 65,0) (%)",
        "Hadir_Aktif_Mean": round(g_aktif["status_risiko"].mean() * 100, 1),
        "Hadir_Aktif_SD": np.nan,
        "Silent_Attenders_Mean": round(g_silent["status_risiko"].mean() * 100, 1),
        "Silent_Attenders_SD": np.nan,
        "Presensi_Rendah_Mean": round(g_rendah["status_risiko"].mean() * 100, 1),
        "Presensi_Rendah_SD": np.nan,
        "Kruskal_Wallis_H": round(chi2, 2),
        "p_value_KW": f"{p_chi:.4e}",
        "ANOVA_F": np.nan,
        "p_value_ANOVA": "",
    })

    return pd.DataFrame(baris_tabel1), df_posthoc


def uji_kesetaraan_tost_dan_bootstrap(df: pd.DataFrame, margin: float = 5.0) -> pd.DataFrame:
    """Menguji selisih rerata, IK 95% Welch & bootstrap, serta TOST (±5,0 poin) Silent vs. Rendah."""
    silent_na = df[df["tipologi_partisipasi"] == "Silent Attenders"]["nilai_akhir"].to_numpy()
    rendah_na = df[df["tipologi_partisipasi"] == "Presensi Rendah"]["nilai_akhir"].to_numpy()

    n1, n2 = len(silent_na), len(rendah_na)
    diff = silent_na.mean() - rendah_na.mean()
    se = np.sqrt(silent_na.var(ddof=1) / n1 + rendah_na.var(ddof=1) / n2)
    df_welch = (silent_na.var(ddof=1) / n1 + rendah_na.var(ddof=1) / n2) ** 2 / (
        (silent_na.var(ddof=1) / n1) ** 2 / (n1 - 1)
        + (rendah_na.var(ddof=1) / n2) ** 2 / (n2 - 1)
    )
    t_crit = stats.t.ppf(0.975, df_welch)
    ci_welch_low, ci_welch_high = diff - t_crit * se, diff + t_crit * se

    # Bootstrap 5.000 resampel (seed 42)
    rng = np.random.default_rng(42)
    boot_diffs = [
        rng.choice(silent_na, size=n1, replace=True).mean()
        - rng.choice(rendah_na, size=n2, replace=True).mean()
        for _ in range(5000)
    ]
    ci_boot_low, ci_boot_high = np.percentile(boot_diffs, [2.5, 97.5])

    # Two One-Sided Tests (TOST) pada margin ±5,0 poin
    t_lower = (diff - (-margin)) / se
    p_lower = 1.0 - stats.t.cdf(t_lower, df_welch)
    t_upper = (diff - margin) / se
    p_upper = stats.t.cdf(t_upper, df_welch)
    p_tost = max(p_lower, p_upper)

    return pd.DataFrame([{
        "Perbandingan": "Silent Attenders - Presensi Rendah (Nilai Akhir)",
        "n_Silent": n1,
        "n_Rendah": n2,
        "Selisih_Rerata": round(diff, 2),
        "SE_Welch": round(se, 3),
        "df_Welch": round(df_welch, 2),
        "IK95_Welch_Low": round(ci_welch_low, 2),
        "IK95_Welch_High": round(ci_welch_high, 2),
        "IK95_Boot5000_Low": round(ci_boot_low, 2),
        "IK95_Boot5000_High": round(ci_boot_high, 2),
        "Margin_TOST": margin,
        "t_lower": round(t_lower, 3),
        "p_lower": round(p_lower, 4),
        "t_upper": round(t_upper, 3),
        "p_upper": round(p_upper, 4),
        "p_TOST": round(p_tost, 4),
    }])


def analisis_sensitivitas_ambang(df: pd.DataFrame) -> pd.DataFrame:
    """Menghasilkan Tabel 2: analisis sensitivitas pada 10 kombinasi ambang presensi & interaksi."""
    kombinasi = [
        (80.0, 20.0),
        (80.0, 25.0),
        (80.0, 30.0),
        (80.0, 35.0),
        (80.0, 40.0),
        (85.0, 20.0),
        (85.0, 25.0),
        (85.0, 30.0),
        (85.0, 35.0),
        (85.0, 40.0),
    ]
    baris = []
    for p_thr, i_thr in kombinasi:
        aktif = df[(df["ses_presensi_pct"] >= p_thr) & (df["ses_interaksi_pct"] >= i_thr)]
        silent = df[(df["ses_presensi_pct"] >= p_thr) & (df["ses_interaksi_pct"] < i_thr)]
        rendah = df[df["ses_presensi_pct"] < p_thr]

        _, p_as = stats.mannwhitneyu(aktif["nilai_akhir"], silent["nilai_akhir"], alternative="two-sided")
        _, p_sr = stats.mannwhitneyu(silent["nilai_akhir"], rendah["nilai_akhir"], alternative="two-sided")

        diff_sr = silent["nilai_akhir"].mean() - rendah["nilai_akhir"].mean()
        se_diff = np.sqrt(
            silent["nilai_akhir"].var(ddof=1) / len(silent)
            + rendah["nilai_akhir"].var(ddof=1) / len(rendah)
        )
        df_w = (
            silent["nilai_akhir"].var(ddof=1) / len(silent)
            + rendah["nilai_akhir"].var(ddof=1) / len(rendah)
        ) ** 2 / (
            (silent["nilai_akhir"].var(ddof=1) / len(silent)) ** 2 / (len(silent) - 1)
            + (rendah["nilai_akhir"].var(ddof=1) / len(rendah)) ** 2 / (len(rendah) - 1)
        )
        t_crit = stats.t.ppf(0.975, df_w)
        ci_low, ci_high = diff_sr - t_crit * se_diff, diff_sr + t_crit * se_diff

        baris.append({
            "Ambang_Presensi_Pct": p_thr,
            "Ambang_Interaksi_Pct": i_thr,
            "n_Hadir_Aktif": len(aktif),
            "n_Silent_Attenders": len(silent),
            "n_Presensi_Rendah": len(rendah),
            "Mean_NA_Aktif": round(aktif["nilai_akhir"].mean(), 2),
            "Mean_NA_Silent": round(silent["nilai_akhir"].mean(), 2),
            "Mean_NA_Rendah": round(rendah["nilai_akhir"].mean(), 2),
            "Selisih_Silent_vs_Rendah": round(diff_sr, 2),
            "IK95_Selisih_SR": f"[{ci_low:.2f}; {ci_high:.2f}]",
            "p_MW_Aktif_vs_Silent": round(p_as, 4),
            "p_MW_Silent_vs_Rendah": round(p_sr, 4),
            "Risiko_Gagal_Silent_Pct": round(silent["status_risiko"].mean() * 100, 1),
            "Risiko_Gagal_Rendah_Pct": round(rendah["status_risiko"].mean() * 100, 1),
        })
    return pd.DataFrame(baris)


def analisis_regresi_dan_robustness(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Menjalankan OLS hierarkis (Tabel 3), regresi logistik biner, dan uji ketahanan model."""
    prediktor = ["ses_presensi_pct", "ses_interaksi_pct", "ses_feedback_pct"]
    X = sm.add_constant(df[prediktor])

    vif_map = {
        prediktor[i]: round(variance_inflation_factor(X.values, i + 1), 2)
        for i in range(len(prediktor))
    }
    vif_map["const"] = np.nan

    df_z = df[prediktor].apply(stats.zscore)
    X_z = sm.add_constant(df_z)

    hasil_ols = []
    targets = [
        ("nilai_akhir", "Model 1: Nilai Akhir"),
        ("uas_score", "Model 2: Skor UAS"),
        ("skor_pra_uas", "Model 3: Pra-UAS (Kuis-UTS)"),
    ]
    for target, nama_model in targets:
        m_step1 = sm.OLS(df[target], sm.add_constant(df[["ses_presensi_pct"]])).fit()
        model = sm.OLS(df[target], X).fit()
        model_hc3 = model.get_robustcov_results(cov_type="HC3")
        model_z = sm.OLS(stats.zscore(df[target]), X_z).fit()
        f_change, p_change, _ = model.compare_f_test(m_step1)
        delta_r2 = model.rsquared - m_step1.rsquared

        for idx_p, param_name in enumerate(model.params.index):
            hasil_ols.append({
                "Model": nama_model,
                "Variabel": param_name,
                "Koefisien_B": round(model.params[param_name], 3),
                "Std_Error": round(model.bse[param_name], 3),
                "SE_Robust_HC3": round(model_hc3.bse[idx_p], 3),
                "p_Robust_HC3": f"{model_hc3.pvalues[idx_p]:.4e}",
                "Beta_Terstandardisasi": round(model_z.params[param_name], 3) if param_name != "const" else np.nan,
                "t_hitung": round(model.tvalues[param_name], 2),
                "p_value": round(model.pvalues[param_name], 6),
                "VIF": vif_map.get(param_name, np.nan),
                "R_squared": round(model.rsquared, 4),
                "Adj_R_squared": round(model.rsquared_adj, 4),
                "Delta_R2_vs_Presensi": round(delta_r2, 4),
                "F_change": round(f_change, 2),
                "F_statistik": round(model.fvalue, 2),
            })

    # Regresi Logistik Biner untuk Status Risiko Ketidaklulusan (Nilai Akhir < 65,0)
    logit_mod = smf.logit(
        "status_risiko ~ ses_presensi_pct + ses_interaksi_pct + ses_feedback_pct", data=df
    ).fit(disp=False)
    ci_or = np.exp(logit_mod.conf_int())
    hasil_logit = []
    for k in logit_mod.params.index:
        hasil_logit.append({
            "Variabel": k,
            "Koefisien_B": round(logit_mod.params[k], 3),
            "Std_Error": round(logit_mod.bse[k], 3),
            "z_hitung": round(logit_mod.tvalues[k], 2),
            "p_value": round(logit_mod.pvalues[k], 6),
            "Odds_Ratio": round(np.exp(logit_mod.params[k]), 3),
            "OR_CI95_Low": round(ci_or.loc[k, 0], 3),
            "OR_CI95_High": round(ci_or.loc[k, 1], 3),
            "McFadden_R2": round(logit_mod.prsquared, 3),
            "LLR_Chi2": round(logit_mod.llr, 2),
        })

    # Robustness Checks Tambahan
    rob_rows = []
    # (a) Nilai Pra-UAS Keseluruhan
    m_pra_all = smf.ols(
        "nilai_pra_uas_keseluruhan ~ ses_presensi_pct + ses_interaksi_pct + ses_feedback_pct", data=df
    ).fit()
    for p_name in ["ses_presensi_pct", "ses_interaksi_pct", "ses_feedback_pct"]:
        rob_rows.append({
            "Spesifikasi": "Nilai Pra-UAS Keseluruhan (Tugas+Kuis+UTS)",
            "Prediktor": p_name,
            "B": round(m_pra_all.params[p_name], 3),
            "SE": round(m_pra_all.bse[p_name], 3),
            "p_value": round(m_pra_all.pvalues[p_name], 6),
            "R2": round(m_pra_all.rsquared, 4),
        })

    # (b) Course Fixed Effects
    m_course_fe = smf.ols(
        "nilai_akhir ~ ses_presensi_pct + ses_interaksi_pct + ses_feedback_pct + C(course_id)", data=df
    ).fit()
    for p_name in ["ses_presensi_pct", "ses_interaksi_pct", "ses_feedback_pct"]:
        rob_rows.append({
            "Spesifikasi": "Nilai Akhir + Course Fixed Effects (3 MK)",
            "Prediktor": p_name,
            "B": round(m_course_fe.params[p_name], 3),
            "SE": round(m_course_fe.bse[p_name], 3),
            "p_value": round(m_course_fe.pvalues[p_name], 6),
            "R2": round(m_course_fe.rsquared, 4),
        })

    # (c) Class Fixed Effects (10 kelas paralel)
    m_class_fe = smf.ols(
        "nilai_akhir ~ ses_presensi_pct + ses_interaksi_pct + ses_feedback_pct + C(class_id)", data=df
    ).fit()
    for p_name in ["ses_presensi_pct", "ses_interaksi_pct", "ses_feedback_pct"]:
        rob_rows.append({
            "Spesifikasi": "Nilai Akhir + Class Fixed Effects (10 Kelas)",
            "Prediktor": p_name,
            "B": round(m_class_fe.params[p_name], 3),
            "SE": round(m_class_fe.bse[p_name], 3),
            "p_value": round(m_class_fe.pvalues[p_name], 6),
            "R2": round(m_class_fe.rsquared, 4),
        })

    # (d) Random-Intercept Mixed Model (klaster class_id)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m_mixed = smf.mixedlm(
            "nilai_akhir ~ ses_presensi_pct + ses_interaksi_pct + ses_feedback_pct",
            data=df,
            groups=df["class_id"],
        ).fit(reml=False)
    for p_name in ["ses_presensi_pct", "ses_interaksi_pct", "ses_feedback_pct"]:
        rob_rows.append({
            "Spesifikasi": "Nilai Akhir + Random-Intercept Mixed Model (class_id)",
            "Prediktor": p_name,
            "B": round(m_mixed.params[p_name], 3),
            "SE": round(m_mixed.bse[p_name], 3),
            "p_value": round(m_mixed.pvalues[p_name], 6),
            "R2": np.nan,
        })

    return pd.DataFrame(hasil_ols), pd.DataFrame(hasil_logit), pd.DataFrame(rob_rows)


def buat_visualisasi(df: pd.DataFrame, out_dir: str) -> None:
    """Menghasilkan Gambar 1 dan Gambar 2 (300 DPI) yang sinkron dengan manuskrip Revisi 3."""
    sns.set_theme(style="whitegrid", font_scale=1.0)
    palette_grp = ["#1E40AF", "#D97706", "#DC2626"]
    order_grp = ["Hadir Aktif", "Silent Attenders", "Presensi Rendah"]
    label_grp = ["Hadir Aktif (n=243)", "Silent Attenders (n=20)", "Presensi Rendah (n=172)"]

    rng = np.random.default_rng(42)
    df = df.copy()
    df["presensi_jitter"] = df["ses_presensi_pct"] + rng.uniform(-0.85, 0.85, size=len(df))

    # --- Gambar 1: Pemetaan Kuadran Tipologi & Distribusi Nilai Akhir ---
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=300)
    for grp_name, lbl_txt, col_hex in zip(order_grp, label_grp, palette_grp):
        sub = df[df["tipologi_partisipasi"] == grp_name]
        axes[0].scatter(
            sub["presensi_jitter"],
            sub["ses_interaksi_pct"],
            label=lbl_txt,
            color=col_hex,
            alpha=0.78,
            s=36,
            edgecolors="white",
            linewidth=0.4,
        )
    axes[0].axvline(85.0, color="#334155", linestyle="--", linewidth=1.2)
    axes[0].axhline(30.0, color="#334155", linestyle=":", linewidth=1.2)
    axes[0].annotate(
        "Zona Silent Attenders\n(Presensi ≥85%, Interaksi <30%)",
        xy=(90.9, 24.0),
        xytext=(66.5, 11.5),
        arrowprops=dict(arrowstyle="->", color="#B45309", lw=1.3),
        fontsize=8.5,
        fontweight="bold",
        color="#92400E",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#FEF3C7", edgecolor="#F59E0B"),
    )
    axes[0].set_title("A. Pemetaan Tipologi Presensi vs. Interaksi Edukati SEVIMA", fontweight="bold", fontsize=11)
    axes[0].set_xlabel("Persentase Presensi Sesi (%, dengan jitter visual)")
    axes[0].set_ylabel("Persentase Interaksi Aktif Sesi (%)")
    axes[0].legend(loc="upper left", fontsize=8.5, frameon=True)

    sns.boxplot(
        data=df,
        x="tipologi_partisipasi",
        y="nilai_akhir",
        palette=palette_grp,
        width=0.48,
        ax=axes[1],
        boxprops=dict(alpha=0.85),
    )
    axes[1].axhline(65.0, color="#DC2626", linestyle="--", linewidth=1.3, label="Batas Kelulusan (65,0)")
    means_na = df.groupby("tipologi_partisipasi", observed=False)["nilai_akhir"].mean()
    for i, m_val in enumerate(means_na):
        axes[1].scatter(
            i, m_val, color="white", edgecolor="black", zorder=5, s=45,
            label="Rerata Kelompok" if i == 0 else "",
        )
        axes[1].annotate(f"M = {m_val:.2f}", (i, m_val + 1.8), ha="center", fontsize=8.5, fontweight="bold")
    axes[1].set_title("B. Perbandingan Nilai Akhir Berdasarkan Tipologi Partisipasi", fontweight="bold", fontsize=11)
    axes[1].set_xlabel("Tipologi Partisipasi Mahasiswa")
    axes[1].set_ylabel("Nilai Akhir Mata Kuliah (Skala 0–100)")
    axes[1].set_xticks([0, 1, 2])
    axes[1].set_xticklabels(["Hadir Aktif\n(n = 243)", "Silent Attenders\n(n = 20)", "Presensi Rendah\n(n = 172)"], fontsize=9)
    axes[1].legend(loc="lower left", fontsize=8.5)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "Gambar1_Tipologi_Silent_Attenders.png"), dpi=300)
    plt.close()

    # --- Gambar 2: Proporsi Risiko Ketidaklulusan & Profil Komponen Evaluasi ---
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=300)
    risk_pct = df.groupby("tipologi_partisipasi", observed=False)["status_risiko"].mean() * 100
    bars = axes[0].bar(
        ["Hadir Aktif\n(n = 243)", "Silent Attenders\n(n = 20)", "Presensi Rendah\n(n = 172)"],
        risk_pct.values,
        color=palette_grp,
        width=0.5,
        edgecolor="#1E293B",
    )
    for b in bars:
        h = b.get_height()
        axes[0].annotate(f"{h:.1f}%", (b.get_x() + b.get_width() / 2, h + 1.5), ha="center", fontweight="bold")
    axes[0].set_ylim(0, 68)
    axes[0].set_title("A. Proporsi Mahasiswa Berisiko Akademik (Nilai < 65,0)", fontweight="bold", fontsize=11)
    axes[0].set_ylabel("Persentase Mahasiswa Berisiko (%)")
    axes[0].text(
        0.5, 0.88, "Uji Chi-Square: χ² = 88,01 (df = 2, p < 0,001)",
        transform=axes[0].transAxes, ha="center", fontsize=9,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#F1F5F9", edgecolor="#94A3B8"),
    )

    comp_df = df.groupby("tipologi_partisipasi", observed=False)[["tugas_avg", "quiz_avg", "uts_score", "uas_score"]].mean().reset_index()
    comp_melt = comp_df.melt(id_vars="tipologi_partisipasi", var_name="Komponen", value_name="Rerata")
    comp_melt["Komponen"] = comp_melt["Komponen"].map({"tugas_avg": "Tugas", "quiz_avg": "Kuis", "uts_score": "UTS", "uas_score": "UAS"})
    sns.barplot(data=comp_melt, x="Komponen", y="Rerata", hue="tipologi_partisipasi", palette=palette_grp, ax=axes[1], edgecolor="#1E293B")
    for container in axes[1].containers:
        axes[1].bar_label(container, fmt="%.1f", fontsize=7.8, padding=2)
    axes[1].set_ylim(40, 88)
    axes[1].set_title("B. Profil Capaian Komponen Evaluasi Akademik", fontweight="bold", fontsize=11)
    axes[1].set_xlabel("Komponen Evaluasi Pembelajaran")
    axes[1].set_ylabel("Rerata Skor (0–100)")
    axes[1].legend(title="Tipologi Partisipasi", fontsize=8, title_fontsize=8.5, loc="upper right")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "Gambar2_Risiko_dan_Komponen_Evaluasi.png"), dpi=300)
    plt.close()


if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_file = os.path.join(base_dir, "data", "dataset_silent_attenders_edukati_435mhs.csv")
    tables_dir = os.path.join(base_dir, "results", "tables")
    figures_dir = os.path.join(base_dir, "results", "figures")
    os.makedirs(tables_dir, exist_ok=True)
    os.makedirs(figures_dir, exist_ok=True)

    df_analisis = muat_dan_validasi_data(data_file)
    tabel1_df, posthoc_df = analisis_komparatif_dan_posthoc(df_analisis)
    tost_df = uji_kesetaraan_tost_dan_bootstrap(df_analisis, margin=5.0)
    tabel2_sens_df = analisis_sensitivitas_ambang(df_analisis)
    tabel3_ols_df, logit_df, robust_df = analisis_regresi_dan_robustness(df_analisis)

    tabel1_df.to_csv(os.path.join(tables_dir, "tabel1_perbandingan_tipologi.csv"), index=False)
    posthoc_df.to_csv(os.path.join(tables_dir, "tabel1b_uji_posthoc_mannwhitney_33uji.csv"), index=False)
    tost_df.to_csv(os.path.join(tables_dir, "tabel1c_uji_kesetaraan_tost_bootstrap.csv"), index=False)
    tabel2_sens_df.to_csv(os.path.join(tables_dir, "tabel2_analisis_sensitivitas_ambang.csv"), index=False)
    tabel3_ols_df.to_csv(os.path.join(tables_dir, "tabel3_regresi_ols_hierarkis.csv"), index=False)
    logit_df.to_csv(os.path.join(tables_dir, "tabel3b_regresi_logistik_risiko.csv"), index=False)
    robust_df.to_csv(os.path.join(tables_dir, "tabel3c_uji_ketahanan_robustness.csv"), index=False)
    buat_visualisasi(df_analisis, figures_dir)

    print("Reproduksi analisis lengkap selesai. Seluruh tabel dan gambar tersimpan di folder results/.")
