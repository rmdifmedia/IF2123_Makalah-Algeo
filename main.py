from src.data import load_dataset, get_feature_matrix

# Membaca dan membersihkan dataset.
songs = load_dataset()

# Mengubah fitur audio menjadi matriks angka.
X = get_feature_matrix(songs)

print("Jumlah lagu:", len(songs))
print("Jumlah fitur:", X.shape[1])
print("Bentuk matriks:", X.shape)

print("\nContoh data lagu:")
print(songs.head())

print("\nContoh matriks fitur:")
print(X[:5])