"""
Aplikasi Naive Bayes dengan Streamlit
Jalankan:  streamlit run naive_bayes_app.py
Install :  pip install streamlit scikit-learn pandas numpy matplotlib
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from sklearn.compose import ColumnTransformer
from sklearn.datasets import load_breast_cancer, load_iris, load_wine
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import BernoulliNB, CategoricalNB, GaussianNB, MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    KBinsDiscretizer,
    MinMaxScaler,
    OrdinalEncoder,
)

st.set_page_config(page_title="Naive Bayes Classifier", page_icon="📊", layout="wide")
st.title("📊 Aplikasi Naive Bayes Classifier")
st.caption("Upload data atau pakai dataset contoh, latih model, evaluasi, lalu prediksi data baru.")


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
@st.cache_data
def load_sample(name: str) -> pd.DataFrame:
    loader = {"Iris": load_iris, "Wine": load_wine, "Breast Cancer": load_breast_cancer}[name]
    d = loader(as_frame=True)
    df = d.frame.copy()
    df["target"] = df["target"].map(dict(enumerate(d.target_names)))
    return df


st.sidebar.header("1. Data")
source = st.sidebar.radio("Sumber data", ["Dataset contoh", "Upload CSV/Excel"])

if source == "Dataset contoh":
    sample_name = st.sidebar.selectbox("Pilih dataset", ["Iris", "Wine", "Breast Cancer"])
    df = load_sample(sample_name)
else:
    up = st.sidebar.file_uploader("Upload file", type=["csv", "xlsx", "xls"])
    if up is None:
        st.info("Silakan upload file CSV/Excel di sidebar, atau pilih dataset contoh.")
        st.stop()
    if up.name.lower().endswith(".csv"):
        df = pd.read_csv(up, sep=None, engine="python")  # deteksi pemisah otomatis
    else:
        df = pd.read_excel(up)

df = df.dropna().reset_index(drop=True)

with st.expander("Lihat data", expanded=False):
    st.write(f"Ukuran data: {df.shape[0]} baris × {df.shape[1]} kolom")
    st.dataframe(df, use_container_width=True)

# ----------------------------------------------------------------------------
# Pengaturan model
# ----------------------------------------------------------------------------
st.sidebar.header("2. Variabel")
target_col = st.sidebar.selectbox("Kolom target (kelas)", df.columns, index=len(df.columns) - 1)
feature_options = [c for c in df.columns if c != target_col]
features = st.sidebar.multiselect("Kolom fitur", feature_options, default=feature_options)

if not features:
    st.warning("Pilih minimal satu fitur.")
    st.stop()

st.sidebar.header("3. Model")
model_name = st.sidebar.selectbox(
    "Jenis Naive Bayes",
    ["Gaussian", "Multinomial", "Bernoulli", "Categorical"],
    help=(
        "Gaussian: fitur numerik kontinu. Multinomial: data count/non-negatif. "
        "Bernoulli: fitur biner. Categorical: fitur kategorik/diskrit."
    ),
)
test_size = st.sidebar.slider("Proporsi data uji", 0.1, 0.5, 0.2, 0.05)
random_state = st.sidebar.number_input("Random state", 0, 9999, 42)
alpha = 1.0
n_bins = 5
if model_name != "Gaussian":
    alpha = st.sidebar.number_input("Laplace smoothing (alpha)", 0.0, 10.0, 1.0, 0.1)
if model_name == "Categorical":
    n_bins = st.sidebar.slider("Jumlah bin untuk fitur numerik", 2, 10, 5)
var_smoothing = 1e-9
if model_name == "Gaussian":
    var_smoothing = st.sidebar.number_input(
        "var_smoothing", min_value=1e-12, max_value=1.0, value=1e-9, format="%.1e"
    )

X = df[features].copy()
y = df[target_col].astype(str)

num_cols = X.select_dtypes(include="number").columns.tolist()
cat_cols = [c for c in features if c not in num_cols]


def build_pipeline() -> Pipeline:
    enc = lambda: OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    clip0 = FunctionTransformer(lambda a: np.clip(a, 0, None))

    if model_name == "Gaussian":
        pre = ColumnTransformer(
            [("num", "passthrough", num_cols), ("cat", enc(), cat_cols)],
            sparse_threshold=0,
        )
        clf = GaussianNB(var_smoothing=var_smoothing)
        return Pipeline([("pre", pre), ("clf", clf)])

    if model_name in ("Multinomial", "Bernoulli"):
        pre = ColumnTransformer(
            [("num", "passthrough", num_cols), ("cat", enc(), cat_cols)],
            sparse_threshold=0,
        )
        scale = MinMaxScaler(clip=True)  # pastikan non-negatif (0-1)
        clf = (
            MultinomialNB(alpha=alpha)
            if model_name == "Multinomial"
            else BernoulliNB(alpha=alpha, binarize=0.5)
        )
        return Pipeline([("pre", pre), ("scale", scale), ("clf", clf)])

    # Categorical
    transformers = []
    if num_cols:
        transformers.append(
            (
                "num",
                KBinsDiscretizer(n_bins=n_bins, encode="ordinal", strategy="uniform"),
                num_cols,
            )
        )
    if cat_cols:
        transformers.append(("cat", enc(), cat_cols))
    pre = ColumnTransformer(transformers, sparse_threshold=0)
    max_cat = max([n_bins] + [X[c].nunique() for c in cat_cols]) + 1
    clf = CategoricalNB(alpha=alpha, min_categories=max_cat)
    return Pipeline([("pre", pre), ("clip", clip0), ("clf", clf)])


# ----------------------------------------------------------------------------
# Latih model
# ----------------------------------------------------------------------------
if y.nunique() < 2:
    st.error("Kolom target harus punya minimal 2 kelas.")
    st.stop()

stratify = y if y.value_counts().min() >= 2 else None
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=test_size, random_state=int(random_state), stratify=stratify
)

try:
    model = build_pipeline()
    model.fit(X_train, y_train)
except Exception as e:
    st.error(f"Gagal melatih model: {e}")
    st.stop()

y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
classes = model.classes_

tab1, tab2, tab3 = st.tabs(["📈 Evaluasi", "🔍 Parameter Model", "🎯 Prediksi Baru"])

# ----------------------------------------------------------------------------
# Tab 1: Evaluasi
# ----------------------------------------------------------------------------
with tab1:
    c1, c2, c3 = st.columns(3)
    c1.metric("Akurasi (data uji)", f"{acc:.2%}")
    c2.metric("Data latih", len(X_train))
    c3.metric("Data uji", len(X_test))

    left, right = st.columns(2)
    with left:
        st.subheader("Confusion Matrix")
        cm = confusion_matrix(y_test, y_pred, labels=classes)
        fig, ax = plt.subplots(figsize=(5, 4))
        ConfusionMatrixDisplay(cm, display_labels=classes).plot(ax=ax, cmap="Blues", colorbar=False)
        plt.xticks(rotation=45)
        st.pyplot(fig)
    with right:
        st.subheader("Classification Report")
        rep = pd.DataFrame(
            classification_report(y_test, y_pred, output_dict=True, zero_division=0)
        ).T
        st.dataframe(rep.style.format("{:.3f}"), use_container_width=True)

    st.subheader("Hasil prediksi data uji")
    hasil = X_test.copy()
    hasil["Aktual"] = y_test.values
    hasil["Prediksi"] = y_pred
    hasil["Benar?"] = hasil["Aktual"] == hasil["Prediksi"]
    st.dataframe(hasil, use_container_width=True)
    st.download_button(
        "⬇️ Unduh hasil (CSV)",
        hasil.to_csv(index=False).encode("utf-8"),
        "hasil_prediksi_naive_bayes.csv",
        "text/csv",
    )

# ----------------------------------------------------------------------------
# Tab 2: Parameter model
# ----------------------------------------------------------------------------
with tab2:
    clf = model.named_steps["clf"]
    st.subheader("Prior P(Kelas)")
    prior = pd.DataFrame(
        {"Kelas": classes, "Prior": np.exp(clf.class_log_prior_)
         if hasattr(clf, "class_log_prior_") else clf.class_prior_}
    )
    st.dataframe(prior, use_container_width=True, hide_index=True)

    feat_names = num_cols + cat_cols
    if model_name == "Gaussian":
        st.subheader("Mean (θ) tiap fitur per kelas")
        st.dataframe(pd.DataFrame(clf.theta_, index=classes, columns=feat_names))
        st.subheader("Varians (σ²) tiap fitur per kelas")
        st.dataframe(pd.DataFrame(clf.var_, index=classes, columns=feat_names))
    elif model_name in ("Multinomial", "Bernoulli"):
        st.subheader("Log probabilitas fitur per kelas")
        st.dataframe(pd.DataFrame(clf.feature_log_prob_, index=classes, columns=feat_names))
    else:
        st.info(
            "CategoricalNB menyimpan tabel probabilitas per fitur (feature_log_prob_). "
            "Pilih fitur di bawah untuk melihatnya."
        )
        idx = st.selectbox("Fitur", range(len(feat_names)), format_func=lambda i: feat_names[i])
        st.dataframe(
            pd.DataFrame(np.exp(clf.feature_log_prob_[idx]), index=classes).style.format("{:.3f}")
        )

# ----------------------------------------------------------------------------
# Tab 3: Prediksi data baru
# ----------------------------------------------------------------------------
with tab3:
    st.subheader("Masukkan nilai fitur")
    cols = st.columns(3)
    new_row = {}
    for i, f in enumerate(features):
        with cols[i % 3]:
            if f in num_cols:
                new_row[f] = st.number_input(
                    f, value=float(X[f].mean()), min_value=None, max_value=None, key=f"in_{f}"
                )
            else:
                new_row[f] = st.selectbox(f, sorted(X[f].astype(str).unique()), key=f"in_{f}")

    if st.button("Prediksi", type="primary"):
        new_df = pd.DataFrame([new_row])[features]
        pred = model.predict(new_df)[0]
        proba = model.predict_proba(new_df)[0]
        st.success(f"Prediksi kelas: **{pred}**")
        proba_df = pd.DataFrame({"Kelas": classes, "Probabilitas": proba}).sort_values(
            "Probabilitas", ascending=False
        )
        st.dataframe(
            proba_df.style.format({"Probabilitas": "{:.2%}"}),
            use_container_width=True,
            hide_index=True,
        )
        st.bar_chart(proba_df.set_index("Kelas"))
