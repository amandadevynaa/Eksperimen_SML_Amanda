import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, StandardScaler
from pathlib import Path

def resolve_dataset_path(file_path):
    candidate = Path(file_path)
    search_paths = [candidate]

    if not candidate.is_absolute():
        script_dir = Path(__file__).resolve().parent
        search_paths.extend(
            [
                script_dir / candidate,
                script_dir.parent / candidate,
                script_dir.parent.parent / candidate,
            ]
        )

    for path in search_paths:
        if path.exists():
            return path

    raise FileNotFoundError(f"File tidak ditemukan di '{file_path}'")

def preprocess_iris(file_path):
    print("="*60)
    print("MEMUAT DATASET")
    print("="*60)
    try:
        # Memuat dataset Iris dari file path
        resolved_path = resolve_dataset_path(file_path)
        df = pd.read_csv(resolved_path)
        df.columns = df.columns.str.strip()
        
        # Menghapus kolom Id karena tidak diperlukan untuk analisis
        if 'Id' in df.columns:
            df = df.drop('Id', axis=1)
            
        print("Dataset berhasil dimuat dan kolom Id telah dihapus.")
        print(f"Bentuk awal dataset: {df.shape}")
    except FileNotFoundError:
        print(f"File tidak ditemukan di '{file_path}'")
        return None
    except Exception as e:
        print(f"Error saat memuat dataset: {e}")
        return None

    print("\n" + "="*60)
    print("EXPLORATORY DATA ANALYSIS (EDA)")
    print("="*60)
    
    # Cek Missing Values
    print("MELAKUKAN CEK MISSING VALUE")
    missing = df.isnull().sum()
    print(missing)

    # Cek Duplikat
    print("\nCEK DUPLIKAT PADA DATASET")
    duplicate = df.duplicated().sum()
    print(duplicate)

    # Distribusi Target Variable (Species)
    print("\nDISTRIBUSI TARGET VARIABLE (SPECIES)")
    print(f"\nJumlah per Kelas:\n{df['Species'].value_counts()}")
    print(f"\nPersentase:\n{(df['Species'].value_counts() / len(df) * 100).round(2)}%")

    # Visualisasi distribusi Species dengan grafik batang dan lingkaran
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    warna = ['skyblue', 'salmon', 'lightgreen']

    # Bar plot
    df['Species'].value_counts().plot(kind='bar', ax=axes[0], color=warna)
    axes[0].set_title('Distribusi Species', fontsize=12, fontweight='bold')
    axes[0].set_ylabel('Jumlah')
    axes[0].set_xticklabels(df['Species'].value_counts().index, rotation=0)

    # Pie chart
    df['Species'].value_counts().plot(kind='pie', ax=axes[1], autopct='%1.1f%%', colors=warna)
    axes[1].set_title('Persentase Species', fontsize=12, fontweight='bold')
    axes[1].set_ylabel('')

    plt.tight_layout()
    plt.show()

    # Visualisasi Heatmap Korelasi antar variabel numerik
    correlation_matrix = df.select_dtypes(include=['float64', 'int64']).corr()

    plt.figure(figsize=(8, 6))
    sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, 
                fmt='.2f', square=True, linewidths=1)
    plt.title('Heatmap Korelasi Antar Variabel', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.show()

    # Mengambil list fitur numerik untuk visualisasi distribusi
    fitur_numerik = df.columns[:-1]

    # Distribusi Fitur-fitur Numerik dengan histogram
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.ravel()

    for idx, column in enumerate(fitur_numerik):
        axes[idx].hist(df[column], bins=20, color='skyblue', edgecolor='black', alpha=0.7)
        axes[idx].set_title(f'Distribusi {column}', fontweight='bold')
        axes[idx].set_xlabel(column)
        axes[idx].set_ylabel('Frekuensi')

    plt.tight_layout()
    plt.show()

    # Box plot untuk deteksi letak outlier pada data
    print("\nBOX PLOT - DETEKSI OUTLIER")
    fig, axes = plt.subplots(1, 4, figsize=(16, 5))
    axes = axes.ravel()

    for idx, column in enumerate(fitur_numerik):
        axes[idx].boxplot(df[column], vert=True)
        axes[idx].set_title(f'Box Plot {column}', fontweight='bold')
        axes[idx].set_ylabel('Nilai')

    plt.tight_layout()
    plt.show()


    print("\n" + "="*60)
    print("DATA CLEANING & PREPROCESSING")
    print("="*60)

    # Menghapus data kosong jika ditemukan
    df = df.dropna()

    # Menghapus baris data yang duplikat
    df = df.drop_duplicates()

    # Menghapus baris data yang terdeteksi sebagai outlier menggunakan metode IQR
    Q1 = df.select_dtypes(include=['float64', 'int64']).quantile(0.25)
    Q3 = df.select_dtypes(include=['float64', 'int64']).quantile(0.75)
    IQR = Q3 - Q1
    kondisi_non_outlier = ~((df.select_dtypes(include=['float64', 'int64']) < (Q1 - 1.5 * IQR)) | 
                            (df.select_dtypes(include=['float64', 'int64']) > (Q3 + 1.5 * IQR))).any(axis=1)
    df = df[kondisi_non_outlier]

    # Mengubah teks kategori Species menjadi nilai angka numerik
    encoder = LabelEncoder()
    df['Species_Encoded'] = encoder.fit_transform(df['Species'])
    df = df.drop('Species', axis=1)
    df = df.rename(columns={'Species_Encoded': 'Species'})

    # Menstandarisasi skala seluruh fitur numerik menggunakan StandardScaler
    scaler = StandardScaler()
    df[fitur_numerik] = scaler.fit_transform(df[fitur_numerik])
    print("Proses pembersihan, penanganan outlier, encoding, dan standarisasi selesai.")

    print("\n" + "="*60)
    print("MENYIMPAN HASIL")
    print("="*60)
    output_dir = Path(__file__).resolve().parent
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / "iris_preprocessing.csv"
    df.to_csv(output_file, index=False)
    print(f"Data hasil preprocessing disimpan ke: {output_file}")
    print(f"Shape akhir: {df.shape}")
    print("="*60)
    print("DATA SIAP DILATIH")
    print("="*60)
    
    return df

# Contoh penggunaan fungsi automasi
if __name__ == "__main__":
    processed_df = preprocess_iris('../Iris.csv')
    if processed_df is not None:
        print("\n5 DATA TERATAS SETELAH PREPROCESSING")
        print(processed_df.head())
