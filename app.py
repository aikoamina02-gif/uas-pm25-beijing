"""
UAS Machine Learning
Aplikasi Web Streamlit: Prediksi Konsentrasi PM2.5 di Beijing
Dataset: Air Quality (Beijing PM2.5) - PRSA Data 2010-2014
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

# ---------------------------------------------------------------------------
# Konfigurasi halaman
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Prediksi PM2.5 Beijing",
    page_icon="🌫️",
    layout="wide",
)

DATA_PATH = Path(__file__).parent / "PRSA_data_2010_1_1-2014_12_31.csv"
TARGET = "pm2.5"
NUM_FEATURES = ["month", "day", "hour", "DEWP", "TEMP", "PRES", "Iws", "Is", "Ir"]
CAT_FEATURES = ["cbwd"]

KETERANGAN_KOLOM = {
    "No": "Nomor urut baris",
    "year": "Tahun pengamatan",
    "month": "Bulan pengamatan",
    "day": "Hari pengamatan",
    "hour": "Jam pengamatan",
    "pm2.5": "Konsentrasi PM2.5 (µg/m³) - **variabel target**",
    "DEWP": "Titik embun / Dew Point (°C)",
    "TEMP": "Suhu udara (°C)",
    "PRES": "Tekanan udara (hPa)",
    "cbwd": "Arah angin gabungan (NW, NE, SE, cv = calm/variable)",
    "Iws": "Akumulasi kecepatan angin (m/s)",
    "Is": "Akumulasi jam salju",
    "Ir": "Akumulasi jam hujan",
}


# ---------------------------------------------------------------------------
# Fungsi bantu (di-cache agar aplikasi cepat)
# ---------------------------------------------------------------------------
@st.cache_data
def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH, na_values=["NA"])
    df["datetime"] = pd.to_datetime(df[["year", "month", "day", "hour"]])
    return df


@st.cache_data
def preprocess(df: pd.DataFrame):
    """Hapus baris target kosong, one-hot encoding arah angin."""
    data = df.dropna(subset=[TARGET]).copy()
    X = pd.get_dummies(data[NUM_FEATURES + CAT_FEATURES], columns=CAT_FEATURES)
    y = data[TARGET]
    return X, y


def kategori_pm25(nilai: float) -> str:
    """Kategori kualitas udara berdasarkan konsentrasi PM2.5 (acuan AQI US EPA)."""
    if nilai <= 12:
        return "Baik"
    if nilai <= 35.4:
        return "Sedang"
    if nilai <= 55.4:
        return "Tidak sehat bagi kelompok sensitif"
    if nilai <= 150.4:
        return "Tidak sehat"
    if nilai <= 250.4:
        return "Sangat tidak sehat"
    return "Berbahaya"


@st.cache_resource
def train_models(test_size: float, seed: int):
    df = load_data()
    X, y = preprocess(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed
    )

    scaler = StandardScaler().fit(X_train)
    Xtr_s, Xte_s = scaler.transform(X_train), scaler.transform(X_test)

    models = {
        "Linear Regression": (LinearRegression(), True),
        "Decision Tree": (
            DecisionTreeRegressor(max_depth=10, min_samples_leaf=5, random_state=seed),
            False,
        ),
        "Random Forest": (
            RandomForestRegressor(
                n_estimators=100,
                max_depth=15,
                min_samples_leaf=5,
                n_jobs=-1,
                random_state=seed,
            ),
            False,
        ),
    }

    hasil, fitted, preds = [], {}, {}
    for nama, (model, pakai_scaler) in models.items():
        Xa, Xb = (Xtr_s, Xte_s) if pakai_scaler else (X_train, X_test)
        model.fit(Xa, y_train)
        y_pred = model.predict(Xb)
        hasil.append(
            {
                "Model": nama,
                "MAE": mean_absolute_error(y_test, y_pred),
                "RMSE": np.sqrt(mean_squared_error(y_test, y_pred)),
                "R²": r2_score(y_test, y_pred),
            }
        )
        fitted[nama] = (model, pakai_scaler)
        preds[nama] = y_pred

    return {
        "hasil": pd.DataFrame(hasil).set_index("Model"),
        "models": fitted,
        "scaler": scaler,
        "columns": list(X.columns),
        "y_test": y_test.reset_index(drop=True),
        "preds": preds,
        "n_train": len(X_train),
        "n_test": len(X_test),
    }


# ---------------------------------------------------------------------------
# Sidebar / navigasi
# ---------------------------------------------------------------------------
st.sidebar.title("🌫️ PM2.5 Beijing")
halaman = st.sidebar.radio(
    "Menu",
    [
        "🏠 Beranda",
        "📂 Dataset",
        "📊 Exploratory Data Analysis",
        "🧹 Preprocessing",
        "🤖 Modeling & Evaluasi",
        "🔮 Prediksi",
    ],
)
st.sidebar.markdown("---")
st.sidebar.caption(
    "**UAS Machine Learning**  \n"
    "Aiko Amina Febryana  \n"
    "NIM 241011402978  \n"
    "Kelas 05TPLK004"
)

df = load_data()

# ---------------------------------------------------------------------------
# 1. Beranda
# ---------------------------------------------------------------------------
if halaman == "🏠 Beranda":
    st.title("Prediksi Konsentrasi PM2.5 di Beijing")
    st.subheader("Aplikasi Web Machine Learning dengan Streamlit")

    st.markdown(
        """
        Aplikasi ini dibuat sebagai tugas **UAS Machine Learning**. Alurnya mengikuti
        tahapan standar proyek ML: *memahami data → EDA → preprocessing → modeling →
        evaluasi metrik → prediksi*, lalu di-*deploy* gratis melalui **GitHub** dan
        **Streamlit Community Cloud**.

        ### Latar belakang
        **PM2.5** adalah partikel udara berdiameter kurang dari 2,5 mikron yang dapat
        masuk jauh ke dalam paru-paru. Konsentrasinya yang tinggi berkaitan dengan
        gangguan pernapasan dan penyakit jantung. Beijing dikenal pernah mengalami
        episode polusi udara yang parah, sehingga memantau dan memprediksi PM2.5 sangat
        penting bagi kesehatan masyarakat.

        ### Tujuan
        Membangun model **regresi** yang memprediksi konsentrasi PM2.5 (µg/m³)
        berdasarkan kondisi cuaca (suhu, titik embun, tekanan, angin, hujan/salju)
        dan waktu pengamatan.
        """
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Jumlah baris", f"{len(df):,}")
    c2.metric("Jumlah kolom", df.shape[1] - 1)
    c3.metric("Periode", f"{df['year'].min()} - {df['year'].max()}")
    c4.metric("Rata-rata PM2.5", f"{df[TARGET].mean():.1f} µg/m³")

    st.info("Gunakan menu di sebelah kiri untuk berpindah antar tahapan.")

# ---------------------------------------------------------------------------
# 2. Dataset
# ---------------------------------------------------------------------------
elif halaman == "📂 Dataset":
    st.title("📂 Dataset")
    st.markdown(
        """
        **Air Quality (Beijing PM2.5)** berisi data per jam kondisi cuaca dan polusi
        udara di Beijing, China, dari **1 Januari 2010 hingga 31 Desember 2014**
        (data PRSA dari US Embassy di Beijing).
        """
    )

    st.markdown("#### Keterangan kolom")
    st.table(
        pd.DataFrame(
            {"Kolom": KETERANGAN_KOLOM.keys(), "Keterangan": KETERANGAN_KOLOM.values()}
        )
    )

    st.markdown("#### Cuplikan data")
    n = st.slider("Jumlah baris ditampilkan", 5, 100, 10)
    st.dataframe(df.drop(columns="datetime").head(n), width="stretch")

    st.markdown("#### Informasi umum")
    c1, c2 = st.columns(2)
    with c1:
        st.write("**Tipe data**")
        st.dataframe(
            df.drop(columns="datetime").dtypes.astype(str).rename("Tipe"),
            width="stretch",
        )
    with c2:
        st.write("**Statistik deskriptif**")
        st.dataframe(
            df.drop(columns=["datetime", "No"]).describe().T.round(2),
            width="stretch",
        )

# ---------------------------------------------------------------------------
# 3. EDA
# ---------------------------------------------------------------------------
elif halaman == "📊 Exploratory Data Analysis":
    st.title("📊 Exploratory Data Analysis (EDA)")

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            "Missing value",
            "Distribusi",
            "Tren waktu",
            "Pengaruh cuaca",
            "Korelasi",
        ]
    )

    with tab1:
        st.markdown("#### Nilai yang hilang (missing value)")
        mv = df.drop(columns="datetime").isna().sum()
        mv = mv[mv > 0]
        if mv.empty:
            st.success("Tidak ada missing value.")
        else:
            total = len(df)
            st.dataframe(
                pd.DataFrame(
                    {
                        "Jumlah kosong": mv,
                        "Persentase (%)": (mv / total * 100).round(2),
                    }
                ),
                width="stretch",
            )
            st.warning(
                f"Kolom target **pm2.5** memiliki {int(mv['pm2.5']):,} nilai kosong "
                f"({mv['pm2.5'] / total * 100:.2f}%). Baris ini akan dibuang saat "
                "preprocessing karena target tidak dapat diprediksi/dilatih tanpa nilai aktual."
            )

    with tab2:
        st.markdown("#### Distribusi variabel")
        kolom = st.selectbox(
            "Pilih variabel numerik",
            [TARGET, "DEWP", "TEMP", "PRES", "Iws", "Is", "Ir"],
        )
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        sns.histplot(df[kolom].dropna(), bins=50, kde=True, ax=ax[0], color="#4c78a8")
        ax[0].set_title(f"Histogram {kolom}")
        sns.boxplot(x=df[kolom].dropna(), ax=ax[1], color="#f58518")
        ax[1].set_title(f"Boxplot {kolom}")
        st.pyplot(fig)
        plt.close(fig)

        st.markdown("#### Kategori kualitas udara (berdasarkan PM2.5)")
        kat = df[TARGET].dropna().apply(kategori_pm25).value_counts()
        urutan = [
            "Baik",
            "Sedang",
            "Tidak sehat bagi kelompok sensitif",
            "Tidak sehat",
            "Sangat tidak sehat",
            "Berbahaya",
        ]
        kat = kat.reindex(urutan).fillna(0)
        fig, ax = plt.subplots(figsize=(9, 4))
        sns.barplot(x=kat.values, y=kat.index, ax=ax, color="#54a24b")
        ax.set_xlabel("Jumlah jam")
        st.pyplot(fig)
        plt.close(fig)

        st.markdown("#### Distribusi arah angin")
        fig, ax = plt.subplots(figsize=(6, 3.5))
        sns.countplot(data=df, x="cbwd", ax=ax, color="#4c78a8")
        st.pyplot(fig)
        plt.close(fig)

    with tab3:
        st.markdown("#### Rata-rata PM2.5 berdasarkan waktu")
        c1, c2 = st.columns(2)
        with c1:
            bulanan = df.groupby(["year", "month"])[TARGET].mean().reset_index()
            bulanan["periode"] = pd.to_datetime(
                bulanan[["year", "month"]].assign(day=1)
            )
            fig, ax = plt.subplots(figsize=(7, 4))
            ax.plot(bulanan["periode"], bulanan[TARGET], color="#e45756")
            ax.set_title("Rata-rata PM2.5 per bulan")
            ax.set_ylabel("µg/m³")
            plt.xticks(rotation=45)
            st.pyplot(fig)
            plt.close(fig)
        with c2:
            per_jam = df.groupby("hour")[TARGET].mean()
            fig, ax = plt.subplots(figsize=(7, 4))
            ax.plot(per_jam.index, per_jam.values, marker="o", color="#4c78a8")
            ax.set_title("Rata-rata PM2.5 per jam dalam sehari")
            ax.set_xlabel("Jam")
            ax.set_ylabel("µg/m³")
            st.pyplot(fig)
            plt.close(fig)

        per_bulan = df.groupby("month")[TARGET].mean()
        fig, ax = plt.subplots(figsize=(10, 3.5))
        sns.barplot(x=per_bulan.index, y=per_bulan.values, ax=ax, color="#72b7b2")
        ax.set_title("Rata-rata PM2.5 per bulan (musiman)")
        ax.set_xlabel("Bulan")
        ax.set_ylabel("µg/m³")
        st.pyplot(fig)
        plt.close(fig)
        st.caption(
            "Pola musiman terlihat: konsentrasi cenderung lebih tinggi pada musim dingin "
            "(sekitar Desember-Februari), antara lain karena pemanas ruangan."
        )

    with tab4:
        st.markdown("#### Hubungan PM2.5 dengan faktor cuaca")
        fitur = st.selectbox("Pilih faktor", ["TEMP", "DEWP", "PRES", "Iws"])
        sampel = df.dropna(subset=[TARGET]).sample(5000, random_state=42)
        fig, ax = plt.subplots(figsize=(8, 4.5))
        sns.scatterplot(
            data=sampel, x=fitur, y=TARGET, alpha=0.3, s=15, ax=ax, color="#4c78a8"
        )
        ax.set_title(f"PM2.5 vs {fitur} (sampel 5.000 titik)")
        st.pyplot(fig)
        plt.close(fig)

        st.markdown("#### PM2.5 berdasarkan arah angin")
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.boxplot(
            data=df.dropna(subset=[TARGET]),
            x="cbwd",
            y=TARGET,
            ax=ax,
            showfliers=False,
            color="#f58518",
        )
        st.pyplot(fig)
        plt.close(fig)

    with tab5:
        st.markdown("#### Matriks korelasi")
        kolom_korelasi = ["pm2.5", "DEWP", "TEMP", "PRES", "Iws", "Is", "Ir"]
        corr = df[kolom_korelasi].corr()
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
        st.pyplot(fig)
        plt.close(fig)
        st.caption(
            "Korelasi PM2.5 dengan kecepatan angin (Iws) bernilai negatif: angin yang "
            "kencang membantu menyebarkan polutan sehingga konsentrasinya turun."
        )

# ---------------------------------------------------------------------------
# 4. Preprocessing
# ---------------------------------------------------------------------------
elif halaman == "🧹 Preprocessing":
    st.title("🧹 Preprocessing Data")

    st.markdown(
        """
        Tahapan yang dilakukan:
        1. **Menangani missing value**: baris dengan `pm2.5` kosong dibuang.
        2. **Seleksi fitur**: kolom `No` (nomor urut) dan `year` tidak dipakai sebagai
           fitur. `No` hanya penomoran, sedangkan `year` tidak berlaku untuk prediksi
           di tahun yang belum pernah dilihat model.
        3. **Encoding**: kolom kategorikal `cbwd` diubah dengan *one-hot encoding*.
        4. **Pembagian data**: data dibagi menjadi data latih dan data uji.
        5. **Scaling**: `StandardScaler` dipakai untuk Linear Regression (model berbasis
           pohon tidak membutuhkannya).
        """
    )

    X, y = preprocess(df)
    c1, c2, c3 = st.columns(3)
    c1.metric("Baris sebelum", f"{len(df):,}")
    c2.metric("Baris sesudah", f"{len(X):,}")
    c3.metric("Baris dibuang", f"{len(df) - len(X):,}")

    st.markdown("#### Fitur hasil preprocessing (X)")
    st.dataframe(X.head(10), width="stretch")
    st.write(f"Jumlah fitur: **{X.shape[1]}**")
    st.markdown("#### Target (y)")
    st.dataframe(y.head(10).to_frame(), width="stretch")

# ---------------------------------------------------------------------------
# 5. Modeling & Evaluasi
# ---------------------------------------------------------------------------
elif halaman == "🤖 Modeling & Evaluasi":
    st.title("🤖 Modeling & Evaluasi")

    st.sidebar.markdown("### Pengaturan model")
    test_size = st.sidebar.slider("Proporsi data uji", 0.1, 0.4, 0.2, 0.05)
    seed = st.sidebar.number_input("Random state", 0, 9999, 42)

    with st.spinner("Melatih model..."):
        res = train_models(test_size, int(seed))

    st.write(
        f"Data latih: **{res['n_train']:,}** baris | Data uji: **{res['n_test']:,}** baris"
    )

    st.markdown("#### Metrik evaluasi")
    st.dataframe(
        res["hasil"].style.format("{:.3f}").highlight_max(subset=["R²"], color="#c7e9c0")
        .highlight_min(subset=["MAE", "RMSE"], color="#c7e9c0"),
        width="stretch",
    )
    with st.expander("Apa arti metrik ini?"):
        st.markdown(
            """
            - **MAE** (*Mean Absolute Error*): rata-rata selisih absolut prediksi dengan
              nilai sebenarnya (µg/m³). Semakin kecil semakin baik.
            - **RMSE** (*Root Mean Squared Error*): akar rata-rata kuadrat error; lebih
              sensitif terhadap kesalahan besar. Semakin kecil semakin baik.
            - **R²**: proporsi variasi PM2.5 yang dapat dijelaskan model. Nilai mendekati
              1 berarti model semakin baik.
            """
        )

    terbaik = res["hasil"]["R²"].idxmax()
    st.success(
        f"Model terbaik berdasarkan R²: **{terbaik}** "
        f"(R² = {res['hasil'].loc[terbaik, 'R²']:.3f}, "
        f"MAE = {res['hasil'].loc[terbaik, 'MAE']:.2f} µg/m³)."
    )

    st.markdown("#### Perbandingan model")
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    res["hasil"]["R²"].plot.bar(ax=ax[0], color="#4c78a8", rot=0)
    ax[0].set_title("R² (lebih tinggi lebih baik)")
    res["hasil"][["MAE", "RMSE"]].plot.bar(ax=ax[1], rot=0)
    ax[1].set_title("Error (lebih rendah lebih baik)")
    st.pyplot(fig)
    plt.close(fig)

    st.markdown("#### Aktual vs prediksi")
    pilih = st.selectbox("Pilih model", list(res["models"].keys()), index=2)
    y_test, y_pred = res["y_test"], res["preds"][pilih]
    c1, c2 = st.columns(2)
    with c1:
        fig, ax = plt.subplots(figsize=(5.5, 5))
        idx = np.random.default_rng(0).choice(len(y_test), 3000, replace=False)
        ax.scatter(y_test.iloc[idx], y_pred[idx], s=8, alpha=0.4)
        lim = [0, max(y_test.max(), y_pred.max())]
        ax.plot(lim, lim, "r--", label="Prediksi sempurna")
        ax.set_xlabel("Aktual")
        ax.set_ylabel("Prediksi")
        ax.legend()
        st.pyplot(fig)
        plt.close(fig)
    with c2:
        fig, ax = plt.subplots(figsize=(5.5, 5))
        sns.histplot(y_test - y_pred, bins=60, kde=True, ax=ax, color="#e45756")
        ax.set_title("Distribusi residual (aktual - prediksi)")
        st.pyplot(fig)
        plt.close(fig)

    model_pohon = res["models"].get("Random Forest")[0]
    st.markdown("#### Pentingnya fitur (Random Forest)")
    imp = pd.Series(model_pohon.feature_importances_, index=res["columns"]).sort_values()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    imp.plot.barh(ax=ax, color="#54a24b")
    st.pyplot(fig)
    plt.close(fig)

# ---------------------------------------------------------------------------
# 6. Prediksi
# ---------------------------------------------------------------------------
elif halaman == "🔮 Prediksi":
    st.title("🔮 Prediksi PM2.5")
    st.write("Masukkan kondisi cuaca dan waktu, lalu model akan memperkirakan konsentrasi PM2.5.")

    res = train_models(0.2, 42)
    nama_model = st.selectbox("Model", list(res["models"].keys()), index=2)

    c1, c2, c3 = st.columns(3)
    with c1:
        bulan = st.slider("Bulan", 1, 12, 1)
        hari = st.slider("Hari", 1, 31, 15)
        jam = st.slider("Jam", 0, 23, 8)
    with c2:
        temp = st.slider("Suhu / TEMP (°C)", -20.0, 42.0, 5.0)
        dewp = st.slider("Titik embun / DEWP (°C)", -40.0, 28.0, -5.0)
        pres = st.slider("Tekanan / PRES (hPa)", 990.0, 1050.0, 1020.0)
    with c3:
        arah = st.selectbox("Arah angin (cbwd)", ["NW", "NE", "SE", "cv"])
        iws = st.slider("Kecepatan angin / Iws (m/s)", 0.0, 300.0, 10.0)
        salju = st.slider("Jam salju / Is", 0, 27, 0)
        hujan = st.slider("Jam hujan / Ir", 0, 36, 0)

    if st.button("Prediksi", type="primary"):
        baris = {
            "month": bulan,
            "day": hari,
            "hour": jam,
            "DEWP": dewp,
            "TEMP": temp,
            "PRES": pres,
            "Iws": iws,
            "Is": salju,
            "Ir": hujan,
        }
        for kolom in res["columns"]:
            if kolom.startswith("cbwd_"):
                baris[kolom] = kolom == f"cbwd_{arah}"
        x_input = pd.DataFrame([baris])[res["columns"]].astype(float)

        model, pakai_scaler = res["models"][nama_model]
        if pakai_scaler:
            x_input = res["scaler"].transform(x_input)
        hasil = float(max(model.predict(x_input)[0], 0))

        st.metric("Prediksi PM2.5", f"{hasil:.1f} µg/m³")
        st.info(f"Kategori kualitas udara: **{kategori_pm25(hasil)}**")
        st.caption(
            "Catatan: model hanya memakai data cuaca dan waktu, tanpa data PM2.5 jam "
            "sebelumnya, sehingga hasilnya berupa perkiraan."
        )
