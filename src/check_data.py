"""Cetak angka dataset untuk mengisi [N_raw] dan [N] di Bab Metodologi.
Jalankan dari folder src:  python check_data.py"""
from data import FEATURE_COLUMNS, load_data

df = load_data()
s = df.attrs["stats"]
print("\nN_raw (baris asli)         :", s["raw"])
print("N (lagu unik, bersih)      :", s["unique"])
print("Jumlah genre               :", s["n_genres"])
print("Jumlah fitur (n)           :", len(FEATURE_COLUMNS))
print("Lagu yang ada di >1 genre  :", int((df['genres'].str.len() > 1).sum()))
print("\nBeberapa baris:\n", df[["track_name", "artists", "genres"]].head(3).to_string(index=False))