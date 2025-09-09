
import numpy as np
# file_ = "Parent_Visium_Human_Glioblastoma_filtered_feature_bc_matrix/filtered_feature_bc_matrix/matrix.mtx.gz"
file_ = "GSM8452584_P1T1_umi_counts.mtx.gz"
## read mtx file

from scipy.io import mmread

matrix = mmread(file_)

print(matrix.shape)
print(f"Matrix type: {type(matrix)}")
print(f"Matrix format: {matrix.format}")

# Convert to CSR format for efficient row operations
matrix = matrix.tocsr()

# Preprocess the data to reduce noise
print("Preprocessing data...")

# 1. Filter genes: keep only genes expressed in at least 10 cells
gene_counts = np.array((matrix > 0).sum(axis=1)).flatten()
expressed_genes = gene_counts >= 10
matrix_filtered = matrix[expressed_genes, :]
print(f"Kept {expressed_genes.sum()} genes out of {len(expressed_genes)}")

# 2. Log transform: log1p(counts) to reduce dynamic range
matrix_log = matrix_filtered.copy()
matrix_log.data = np.log1p(matrix_log.data)

# 3. Center the data (subtract row means)
from scipy.sparse import csr_matrix
gene_means = np.array(matrix_log.mean(axis=1)).flatten()
matrix_centered = matrix_log.copy()
# Subtract mean from each row
for i in range(matrix_centered.shape[0]):
    row_start = matrix_centered.indptr[i]
    row_end = matrix_centered.indptr[i+1]
    matrix_centered.data[row_start:row_end] -= gene_means[i]

## perform svd on preprocessed matrix
from scipy.sparse.linalg import svds

# Use sparse SVD - compute only top k singular values/vectors
k = min(50, min(matrix_centered.shape) - 1) 
u, s, vh = svds(matrix_centered, k=k)

print(u.shape)
print(s.shape)
print(vh.shape)
print(f"Singular values range: {s.min():.2e} to {s.max():.2e}")
print(f"U matrix range: {u.min():.2e} to {u.max():.2e}")
print(f"VH matrix range: {vh.min():.2e} to {vh.max():.2e}")

# Does D ≈ U*S*V^H? (won't be perfect since we only kept top components)
reconstructed = u @ np.diag(s) @ vh
error = (matrix_centered - reconstructed).max()
print(f"Reconstruction error: {error:.1f} ( {k}/{min(matrix_centered.shape)} components)")

# Are U and V^H orthonormal? (should be nearly perfect)
u_ortho_error = np.max(np.abs(u.T @ u - np.eye(u.shape[1])))
vh_ortho_error = np.max(np.abs(vh @ vh.T - np.eye(vh.shape[0])))
print(f"U orthogonality error: {u_ortho_error:.1e} ✓")
print(f"V^H orthogonality error: {vh_ortho_error:.1e} ✓")

print(f"Biggest singular values: {s[-3:]}")

## plot heatmaps
import matplotlib.pyplot as plt

# svds returns values in ascending order, so largest are at the end
# Sort in descending order (largest first)
idx = np.argsort(s)[::-1]
u_sorted, s_sorted, vh_sorted = u[:, idx], s[idx], vh[idx, :]

# Plot three matrices with better scaling
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

# Show only first 5 components for better visibility
n_comp = 5
u_top = u_sorted[:, :n_comp]
vh_top = vh_sorted[:n_comp, :]

# Use percentile-based scaling for better contrast
u_vmin, u_vmax = np.percentile(u_top, [5, 95])
vh_vmin, vh_vmax = np.percentile(vh_top, [5, 95])

im1 = axes[0].imshow(u_top, cmap='RdBu_r', aspect='auto', vmin=u_vmin, vmax=u_vmax)
axes[0].set_title(f'U (top {n_comp} components)'); plt.colorbar(im1, ax=axes[0])

im2 = axes[1].imshow(np.diag(s_sorted), cmap='viridis', aspect='auto')
axes[1].set_title('S'); plt.colorbar(im2, ax=axes[1])

im3 = axes[2].imshow(vh_top, cmap='RdBu_r', aspect='auto', vmin=vh_vmin, vmax=vh_vmax)
axes[2].set_title(f'V^H (top {n_comp} components)'); plt.colorbar(im3, ax=axes[2])

plt.tight_layout()
plt.savefig("svd.png")

## Create PCA scatterplot (PC1 vs PC2)
print("Creating PCA plot...")

plt.figure(figsize=(10, 8))

# Color points by distance from origin (overall "activity")
distances = np.sqrt(vh_sorted[0,:]**2 + vh_sorted[1,:]**2)

scatter = plt.scatter(vh_sorted[0, :], vh_sorted[1, :], 
                     c=distances, cmap='plasma', 
                     alpha=0.7, s=2)
plt.xlabel(f'PC1 ({s_sorted[0]:.0f})')
plt.ylabel(f'PC2 ({s_sorted[1]:.0f})')
plt.title('PCA: PC1 vs PC2 (Each point = 1 cell/spot)')
plt.colorbar(scatter, label='Distance from Origin')
plt.grid(True, alpha=0.3)

# Add some interpretation
plt.text(0.02, 0.98, f'Total cells/spots: {vh_sorted.shape[1]:,}', 
         transform=plt.gca().transAxes, verticalalignment='top',
         bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

plt.savefig("pca_plot.png", dpi=300)
print("Saved PCA plot to pca_plot.png")

# Also create a variance explained plot
plt.figure(figsize=(10, 6))
var_explained = (s_sorted**2) / np.sum(s_sorted**2) * 100
plt.subplot(1, 2, 1)
plt.bar(range(1, len(s_sorted)+1), var_explained)
plt.xlabel('Principal Component')
plt.ylabel('Variance Explained (%)')
plt.title('Variance Explained by Each PC')
plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
plt.plot(range(1, len(s_sorted)+1), np.cumsum(var_explained), 'bo-')
plt.xlabel('Principal Component')
plt.ylabel('Cumulative Variance Explained (%)')
plt.title('Cumulative Variance Explained')
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("variance_explained.png", dpi=300)
print("Saved variance plots to variance_explained.png")

