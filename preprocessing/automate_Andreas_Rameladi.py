import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
import os

def preprocess_data(
    input_path='../namadataset_raw/student-mat.csv',
    output_folder='../preprocessing/math_preprocessing',
    output_csv='student-mat_preprocessed.csv'
):
    print("=== Mulai Proses Preprocessing Dataset ===")

    # 1️⃣ Pastikan folder output ada
    os.makedirs(output_folder, exist_ok=True)

    # 2️⃣ Load dataset (dataset student-mat memakai delimiter ;)
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"File {input_path} tidak ditemukan!")

    df = pd.read_csv(input_path, sep=';')
    df.columns = df.columns.str.strip()

    print(f"Dataset dimuat: {df.shape[0]} baris, {df.shape[1]} kolom")

    # 3️⃣ Tangani missing values
    imputer = SimpleImputer(strategy='most_frequent')
    df[df.columns] = imputer.fit_transform(df)

    # 4️⃣ Hapus duplikasi
    before = df.shape[0]
    df = df.drop_duplicates()
    print(f"Duplikat dihapus: {before - df.shape[0]} baris")

    # 5️⃣ Label encoding PER KOLOM
    cat_cols = df.select_dtypes(include=['object']).columns
    label_encoders = {}

    for col in cat_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        label_encoders[col] = le

    print(f"Label encoding selesai untuk kolom: {list(cat_cols)}")

    # 6️⃣ Scaling numerik
    scaler = StandardScaler()
    num_cols = df.select_dtypes(include=['int64', 'float64']).columns

    if len(num_cols) > 0:
        df[num_cols] = scaler.fit_transform(df[num_cols])
        print(f"Scaling selesai untuk kolom: {list(num_cols)}")
    else:
        print("Tidak ada kolom numerik untuk scaling.")

    # 7️⃣ Pisahkan fitur dan target
    if 'G3' not in df.columns:
        raise ValueError("Kolom target 'G3' tidak ditemukan!")

    X = df.drop(columns=['G3'])
    y = df['G3']

    # 8️⃣ Split train-test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print(f"Split selesai → Train: {X_train.shape}, Test: {X_test.shape}")

    # 9️⃣ Simpan dataset hasil preprocessing ke CSV
    output_csv_path = os.path.join(output_folder, output_csv)
    df.to_csv(output_csv_path, index=False)

    print(f"Dataset preprocessing disimpan ke: {output_csv_path}")
    print("=== Preprocessing Selesai ===")

    return df, X_train, X_test, y_train, y_test


if __name__ == "__main__":
    preprocess_data()
