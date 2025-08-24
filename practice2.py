import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans


# Fungsi untuk membaca data per kolom dari file
def baca_tabel_per_kolom(file_path):
    with open(file_path, "r") as f:
        lines = [line.strip().split() for line in f if line.strip()]

        # Ambil header (baris pertama)
        header = lines[0]
        data = lines[1:]

        # Siapkan dictionary kosong per kolom
        kolom = {h: [] for h in header}

        # Isi kolom dengan data
        for row in data:
            for i, h in enumerate(header):
                nilai = row[i]
                try:
                    # coba ubah ke float
                    kolom[h].append(float(nilai))
                except ValueError:
                    # kalau bukan angka, simpan string
                    kolom[h].append(nilai)

        return kolom


# Panggil fungsi baca data
file_path = "data3.txt"
hasil = baca_tabel_per_kolom(file_path)

# Tampilkan hasil per kolom
print("NO :", hasil["NO"])
print("NAMA :", hasil["NAMA"])
print("MTK01 :", hasil["MTK01"])
print("MTK02 :", hasil["MTK02"])
print("MTK03 :", hasil["MTK03"])

# Ambil data untuk scatter plot
x = hasil["MTK01"]
y = hasil["MTK02"]
z = hasil["MTK03"]

# Buat scatter plot
plt.scatter(x, y, z)
plt.title("Scatter Plot nilai mata kuliah")
plt.grid(True)
plt.show()

data = np.array(list(zip(x, y, z)))
inertias = []
k = range(1,11)

for i in k:
    kmeans = KMeans(n_clusters=i)
    kmeans.fit(data)
    inertias.append(kmeans.inertia_)

plt.plot(range(1,11), inertias, marker='o')
plt.title('Elbow method')
plt.xlabel('Number of clusters')
plt.ylabel('Inertia')
plt.show()

kmeans = KMeans(n_clusters=4)
kmeans.fit(data)

plt.scatter(x, y, z, c=kmeans.labels_)
plt.show()


