import io
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

st.set_page_config(
    page_title="Naive Bayes Dashboard",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Naive Bayes Classification Dashboard")
st.write(
    "Aplikasi klasifikasi menggunakan **Gaussian Naive Bayes**. "
    "Unggah dataset CSV, tentukan kolom target, latih model, lalu evaluasi hasilnya."
)

@st.cache_data
def load_data(file_bytes):
    return pd.read_csv(io.BytesIO(file_bytes))

def make_download(dataframe):
    return dataframe.to_csv(index=False).encode("utf-8")

uploaded_file = st.sidebar.file_uploader("Unggah dataset (CSV)", type=["csv"])

if uploaded_file is None:
    st.info("Silakan unggah file CSV melalui panel di sebelah kiri untuk memulai.")
    st.markdown("""
    **Format dataset yang disarankan**
    - Satu baris mewakili satu observasi.
    - Kolom target berisi kelas yang ingin diprediksi.
    - Fitur boleh berupa numerik maupun kategorik.
    - Nilai kosong akan ditangani melalui imputasi di dalam pipeline.
    """)
    st.stop()

try:
    df = load_data(uploaded_file.getvalue())
except Exception as error:
    st.error(f"Dataset gagal dibaca: {error}")
    st.stop()

if df.empty or len(df.columns) < 2:
    st.error("Dataset harus memiliki minimal dua kolom dan tidak boleh kosong.")
    st.stop()

st.subheader("1. Eksplorasi Dataset")
col1, col2, col3 = st.columns(3)
col1.metric("Jumlah baris", f"{len(df):,}")
col2.metric("Jumlah kolom", len(df.columns))
col3.metric("Total nilai kosong", f"{int(df.isna().sum().sum()):,}")

with st.expander("Lihat data", expanded=True):
    st.dataframe(df.head(20), use_container_width=True)

with st.expander("Ringkasan dataset"):
    summary = pd.DataFrame({
        "Tipe Data": df.dtypes.astype(str),
        "Missing Value": df.isna().sum(),
        "Jumlah Nilai Unik": df.nunique(dropna=True)
    })
    st.dataframe(summary, use_container_width=True)

st.sidebar.header("Pengaturan Model")
target_col = st.sidebar.selectbox(
    "Pilih kolom target (kelas)",
    options=list(df.columns),
    index=len(df.columns) - 1
)

test_size = st.sidebar.slider(
    "Proporsi data testing",
    min_value=0.10, max_value=0.40, value=0.20, step=0.05
)
random_state = st.sidebar.number_input(
    "Random state", min_value=0, max_value=99999, value=42, step=1
)

candidate_features = [c for c in df.columns if c != target_col]
selected_features = st.sidebar.multiselect(
    "Pilih fitur prediktor",
    options=candidate_features,
    default=candidate_features
)

if not selected_features:
    st.warning("Pilih minimal satu fitur prediktor.")
    st.stop()

model_df = df[selected_features + [target_col]].copy()
model_df = model_df.dropna(subset=[target_col])
model_df[target_col] = model_df[target_col].astype(str)

class_counts = model_df[target_col].value_counts()
if len(class_counts) < 2:
    st.error("Kolom target harus memiliki minimal dua kelas.")
    st.stop()

if class_counts.min() < 2:
    st.error(
        "Setiap kelas pada kolom target harus memiliki minimal dua data "
        "agar pembagian data stratified dapat dilakukan. Periksa distribusi kelas."
    )
    st.stop()

X = model_df[selected_features].copy()
y = model_df[target_col].copy()

numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
categorical_features = [c for c in selected_features if c not in numeric_features]

numeric_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
])

transformers = []
if numeric_features:
    transformers.append(("numeric", numeric_pipeline, numeric_features))
if categorical_features:
    transformers.append(("categorical", categorical_pipeline, categorical_features))

preprocessor = ColumnTransformer(
    transformers=transformers,
    remainder="drop",
    verbose_feature_names_out=False
)

model = Pipeline(steps=[
    ("preprocessing", preprocessor),
    ("classifier", GaussianNB())
])

try:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=float(test_size),
        random_state=int(random_state),
        stratify=y
    )
except Exception as error:
    st.error(f"Pembagian data gagal: {error}")
    st.stop()

if st.button("🚀 Latih Model Naive Bayes", type="primary", use_container_width=True):
    try:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        st.session_state["nb_model"] = model
        st.session_state["nb_features"] = selected_features
        st.session_state["nb_target"] = target_col
        st.session_state["nb_X_test"] = X_test
        st.session_state["nb_y_test"] = y_test
        st.session_state["nb_y_pred"] = y_pred
        st.session_state["nb_classes"] = model.named_steps["classifier"].classes_
        st.success("Model berhasil dilatih dan dievaluasi.")
    except Exception as error:
        st.error(f"Model gagal dilatih: {error}")

if "nb_model" not in st.session_state:
    st.info("Klik **Latih Model Naive Bayes** untuk melihat hasil evaluasi.")
    st.stop()

# Pastikan hasil yang tersimpan masih sesuai dengan konfigurasi saat ini.
if (st.session_state.get("nb_features") != selected_features or
        st.session_state.get("nb_target") != target_col):
    st.warning("Pengaturan fitur/target berubah. Latih ulang model untuk memperbarui hasil.")
    st.stop()

model = st.session_state["nb_model"]
y_test = st.session_state["nb_y_test"]
y_pred = st.session_state["nb_y_pred"]
classes = st.session_state["nb_classes"]

st.divider()
st.subheader("2. Evaluasi Model")

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average="weighted", zero_division=0)
recall = recall_score(y_test, y_pred, average="weighted", zero_division=0)
f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)

m1, m2, m3, m4 = st.columns(4)
m1.metric("Accuracy", f"{accuracy:.4f}")
m2.metric("Precision", f"{precision:.4f}")
m3.metric("Recall", f"{recall:.4f}")
m4.metric("F1-Score", f"{f1:.4f}")

left, right = st.columns(2)
with left:
    st.markdown("**Confusion Matrix**")
    cm = confusion_matrix(y_test, y_pred, labels=classes)
    fig, ax = plt.subplots(figsize=(7, 5))
    image = ax.imshow(cm, interpolation="nearest")
    ax.set_title("Confusion Matrix")
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("Actual label")
    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=45, ha="right")
    ax.set_yticklabels(classes)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center")
    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

with right:
    st.markdown("**Classification Report**")
    report = classification_report(
        y_test, y_pred, output_dict=True, zero_division=0
    )
    report_df = pd.DataFrame(report).transpose()
    st.dataframe(report_df.round(4), use_container_width=True)

st.subheader("3. Hasil Prediksi Data Testing")
result_df = st.session_state["nb_X_test"].copy()
result_df["Aktual"] = y_test.values
result_df["Prediksi"] = y_pred
result_df["Status"] = np.where(
    result_df["Aktual"].astype(str) == pd.Series(y_pred, index=result_df.index).astype(str),
    "Benar", "Salah"
)
st.dataframe(result_df, use_container_width=True)
st.download_button(
    "⬇️ Unduh hasil prediksi (CSV)",
    data=make_download(result_df),
    file_name="hasil_prediksi_naive_bayes.csv",
    mime="text/csv"
)

st.subheader("4. Prediksi Data Baru")
st.write("Masukkan nilai fitur untuk memperoleh prediksi kelas.")
with st.form("prediction_form"):
    input_values = {}
    input_cols = st.columns(2)
    for i, feature in enumerate(selected_features):
        with input_cols[i % 2]:
            if feature in numeric_features:
                valid_values = pd.to_numeric(X[feature], errors="coerce").dropna()
                default_value = float(valid_values.median()) if not valid_values.empty else 0.0
                input_values[feature] = st.number_input(
                    feature, value=default_value
                )
            else:
                choices = X[feature].dropna().astype(str).unique().tolist()
                if choices:
                    input_values[feature] = st.selectbox(feature, choices)
                else:
                    input_values[feature] = st.text_input(feature)
    predict_button = st.form_submit_button("Prediksi kelas")

if predict_button:
    new_data = pd.DataFrame([input_values], columns=selected_features)
    try:
        prediction = model.predict(new_data)[0]
        st.success(f"Prediksi kelas: **{prediction}**")
        if hasattr(model.named_steps["classifier"], "predict_proba"):
            probabilities = model.predict_proba(new_data)[0]
            probability_df = pd.DataFrame({
                "Kelas": classes,
                "Probabilitas": probabilities
            }).sort_values("Probabilitas", ascending=False)
            st.dataframe(probability_df, use_container_width=True)
    except Exception as error:
        st.error(f"Prediksi gagal: {error}")

st.caption(
    "Catatan: aplikasi ini menggunakan Gaussian Naive Bayes. "
    "Fitur numerik distandardisasi dan fitur kategorik diubah menjadi one-hot encoding. "
    "Seluruh preprocessing dipelajari hanya dari data training melalui pipeline."
)
