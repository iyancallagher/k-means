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
file_path = "data2.txt"
hasil = baca_tabel_per_kolom(file_path)

# Tampilkan hasil per kolom
print("NO :", hasil["NO"])
print("NAMA :", hasil["NAMA"])
print("BERAT BADAN :", hasil["BERAT_BADAN"])
print("TINGGI BADAN :", hasil["TINGGI_BADAN"])

# Ambil data untuk scatter plot
x = hasil["TINGGI_BADAN"]
y = hasil["BERAT_BADAN"]

# Buat scatter plot
plt.scatter(x, y, c="blue", marker="o")
plt.xlabel("Tinggi Badan (cm)")
plt.ylabel("Berat Badan (kg)")
plt.title("Scatter Plot Tinggi vs Berat Badan")
plt.grid(True)
plt.show()

data = np.array(list(zip(x, y)))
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

plt.scatter(x, y, c=kmeans.labels_)
plt.show()


