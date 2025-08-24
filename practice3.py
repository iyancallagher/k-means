import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans
from mpl_toolkits.mplot3d import Axes3D


# Fungsi untuk membaca data per kolom dari file
def baca_tabel_per_kolom(file_path):
    with open(file_path, "r") as f:
        lines = [line.strip().split() for line in f if line.strip()]
        # ambil header dan data
        header = lines[0]
        data   = lines[1:]

        # data dengan format dictionary
        kolom = {h: [] for h in header}

        # isi kolom dengan data
        for row in data:
            for i, h in enumerate(header):
                nilai = row[i]
                try:
                    # mengubah ke float
                    kolom[h].append(float(nilai))
                except ValueError:
                    kolom[h].append(nilai)

    return kolom


# --- Program utama ---
file_path = "data4.txt"
hasil = baca_tabel_per_kolom(file_path)

# Ambil variabel dengan nama jelas
no             = hasil["NO"]
nama           = hasil["NAMA"]
berat_badan    = hasil["BERAT_BADAN"]
tinggi_badan   = hasil["TINGGI_BADAN"]
lingkar_pinggang = hasil["LINGKAR_PINGGANG"]
tekanan_darah  = hasil["TEKANAN_DARAH"]

# --- Scatter plot awal ---
plt.scatter(berat_badan, tinggi_badan, c=lingkar_pinggang, s=tekanan_darah,
            cmap="viridis", alpha=0.7)
plt.xlabel("Berat Badan")
plt.ylabel("Tinggi Badan")
plt.title("Scatter Plot: Berat vs Tinggi")
plt.colorbar(label="Lingkar Pinggang")
plt.grid(True)
plt.show()

# --- KMeans Clustering (4 cluster) ---
data = np.array(list(zip(berat_badan, tinggi_badan, lingkar_pinggang)))

kmeans = KMeans(n_clusters=4, random_state=42)
kmeans.fit(data)

labels = kmeans.labels_
centers = kmeans.cluster_centers_

# --- Scatter plot hasil clustering (2D) ---
plt.scatter(berat_badan, tinggi_badan, c=labels, cmap="rainbow", alpha=0.7)
plt.scatter(centers[:,0], centers[:,1], c="black", marker="x", s=200, label="Centroid")
plt.xlabel("Berat Badan")
plt.ylabel("Tinggi Badan")
plt.title("Clustering KMeans (4 Cluster) - 2D")
plt.legend()
plt.show()

# --- Scatter plot hasil clustering (3D) ---
fig = plt.figure(figsize=(8,6))
ax = fig.add_subplot(111, projection='3d')

ax.scatter(berat_badan, tinggi_badan, lingkar_pinggang, c=labels, cmap="rainbow", s=50)
ax.scatter(centers[:,0], centers[:,1], centers[:,2], c="black", marker="x", s=200, label="Centroid")

ax.set_xlabel("Berat Badan")
ax.set_ylabel("Tinggi Badan")
ax.set_zlabel("Lingkar Pinggang")
ax.set_title("Clustering KMeans (4 Cluster) - 3D")
plt.legend()
plt.show()
