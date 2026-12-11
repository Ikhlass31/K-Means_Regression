"""
TP 1 - K-means (Master SETI 2026-2027)

Contents:
  1. Data generation (Gaussian clouds)
  2. Euclidean distance (any dimension)
  3. K-means implemented from scratch
  4. Visualization
  5. Experiments: 2 clusters, 6 clusters, wrong K, close / different-density clouds
  6. Image segmentation on colour (R, G, B)
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.distance import cdist
from skimage import io

np.random.seed(0)  # reproducible results


# ---------------------------------------------------------------------------
# 1. Data generation
# ---------------------------------------------------------------------------
def generate_data(centers, std, n_points):
    """Generate one Gaussian cloud per center.

    centers  : list of centers, e.g. [[0, 0], [5, 5]]
    std      : standard deviation (one value, or one value per cloud)
    n_points : number of points per cloud (one value, or one per cloud)
    Returns X (n_samples x n_features) and the true labels y.
    """
    n_clouds = len(centers)
    if np.isscalar(std):
        std = [std] * n_clouds
    if np.isscalar(n_points):
        n_points = [n_points] * n_clouds

    X, y = [], []
    for k in range(n_clouds):
        cloud = np.random.normal(centers[k], std[k], size=(n_points[k], len(centers[k])))
        X.append(cloud)
        y.append(np.full(n_points[k], k))
    return np.vstack(X), np.concatenate(y)


# ---------------------------------------------------------------------------
# 2. Euclidean distance (works in any dimension)
# ---------------------------------------------------------------------------
def distance(X, P):
    """Euclidean distance between every example of X and every prototype of P.

    X : (n_samples x d), P : (K x d)
    Returns D : (n_samples x K), D[i, k] = ||X[i] - P[k]||
    """
    return cdist(X, P, metric="euclidean")


# ---------------------------------------------------------------------------
# 3. K-means
# ---------------------------------------------------------------------------
def kmeans(X, K, threshold=1e-4, max_iter=100, show=False):
    """K-means clustering.

    X : examples (n_samples x d), K : number of clusters
    Returns:
      C     : list of K arrays, C[k] = examples of cluster k
      Pm    : final prototypes (K x d)
      Index : boolean matrix (n_samples x K), Index[i, k] = True if i is in cluster k
    """
    n = X.shape[0]

    # Step 1 - Initialisation: K random examples become the prototypes
    Pc = X[np.random.choice(n, K, replace=False)].copy()

    for it in range(max_iter):
        # Step 2 - Distance from every point to every prototype
        D = distance(X, Pc)

        # Step 3 - Assignment: point i goes to cluster k if D[i, k] == min(D[i, :])
        Dmin = np.amin(D, axis=1, keepdims=True)
        Index = (D == Dmin)
        # in case of a tie, keep only the first cluster
        Index = Index & (np.cumsum(Index, axis=1) == 1)
        C = [X[Index[:, k]] for k in range(K)]

        # Step 4 - Update: new prototypes = centres of gravity of the clusters
        Pm = Pc.copy()
        for k in range(K):
            if len(C[k]) > 0:          # an empty cluster keeps its old prototype
                Pm[k] = C[k].mean(axis=0)

        if show:
            plot_clusters(C, Pm, title=f"Iteration {it + 1}")

        # Step 5 - Stopping criterion: did the prototypes move?
        if np.linalg.norm(Pm - Pc) <= threshold:
            print(f"K-means converged in {it + 1} iterations")
            return C, Pm, Index
        Pc = Pm

    print(f"K-means stopped after max_iter = {max_iter} iterations")
    return C, Pm, Index


def inertia(C, P):
    """Sum of squared distances between each point and its prototype (lower = better)."""
    return sum(np.sum((C[k] - P[k]) ** 2) for k in range(len(C)))


def kmeans_best(X, K, n_init=10, **kwargs):
    """Run k-means n_init times (different random inits) and keep the lowest inertia.
    Reduces the risk of getting stuck in a bad local minimum."""
    best = None
    for _ in range(n_init):
        C, P, Index = kmeans(X, K, **kwargs)
        J = inertia(C, P)
        if best is None or J < best[0]:
            best = (J, C, P, Index)
    print(f"Best inertia over {n_init} runs: {best[0]:.1f}")
    return best[1], best[2], best[3]


# ---------------------------------------------------------------------------
# 4. Visualization
# ---------------------------------------------------------------------------
def plot_clusters(C, P, title="", filename=None):
    """Plot each cluster with its own colour and the prototypes as black crosses."""
    plt.figure(figsize=(6, 5))
    for k in range(len(C)):
        if len(C[k]) > 0:
            plt.scatter(C[k][:, 0], C[k][:, 1], s=10, label=f"Cluster {k + 1}")
    plt.scatter(P[:, 0], P[:, 1], c="black", marker="x", s=150, linewidths=3,
                label="Prototypes")
    plt.title(title)
    plt.xlabel("x1")
    plt.ylabel("x2")
    plt.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1, 1))
    plt.grid(alpha=0.3)
    if filename:
        plt.savefig(filename, dpi=120, bbox_inches="tight")
    plt.show()


# ---------------------------------------------------------------------------
# 6. Image segmentation on colour
# ---------------------------------------------------------------------------
def image_to_matrix(img):
    """[M][N][3] image  ->  [M*N][3] matrix (one row per pixel: R, G, B)."""
    M, N, _ = img.shape
    return img.reshape(M * N, 3).astype(float), M, N


def segment_image(img, K):
    """Run k-means on the pixel colours and rebuild an image with K colours."""
    X, M, N = image_to_matrix(img[:, :, :3])      # drop alpha channel if present
    C, P, Index = kmeans(X, K, threshold=0.5, max_iter=300)   # pixel values are in [0, 255]

    # each pixel takes the colour of its prototype (mean colour of its cluster)
    labels = np.argmax(Index, axis=1)
    X_new = P[labels]

    # [M*N][3] -> [M][N][3]
    return X_new.reshape(M, N, 3).astype(np.uint8)


# ---------------------------------------------------------------------------
# 5. Experiments
# ---------------------------------------------------------------------------
if __name__ == "__main__":

    # --- Case 1: 2 clusters in dimension 2 ---
    X, y = generate_data(centers=[[0, 0], [5, 5]], std=1.0, n_points=200)
    C, P, _ = kmeans(X, K=2)
    plot_clusters(C, P, "K-means - 2 clusters", "fig_2clusters.png")

    # --- Case 2: 6 clusters in dimension 2 ---
    # (replace by the dataset of the archive if available, e.g. X = np.loadtxt("file.txt"))
    centers6 = [[0, 0], [6, 0], [12, 0], [0, 6], [6, 6], [12, 6]]
    X6, y6 = generate_data(centers6, std=1.0, n_points=150)
    # one single run: may fall into a local minimum (depends on the random init)
    C, P, _ = kmeans(X6, K=6)
    plot_clusters(C, P, "K-means - 6 clusters (single run)", "fig_6clusters_single.png")
    # best of 10 runs
    C, P, _ = kmeans_best(X6, K=6, n_init=10)
    plot_clusters(C, P, "K-means - 6 clusters (best of 10 runs)", "fig_6clusters.png")

    # --- Exploration 1: K different from the real number of groups ---
    for K in [3, 9]:
        C, P, _ = kmeans_best(X6, K=K)
        plot_clusters(C, P, f"6 real groups, K = {K}", f"fig_6groups_K{K}.png")

    # --- Exploration 2: close clouds ---
    Xc, _ = generate_data(centers=[[0, 0], [2, 2]], std=1.0, n_points=200)
    C, P, _ = kmeans(Xc, K=2)
    plot_clusters(C, P, "Close clouds", "fig_close.png")

    # --- Exploration 3: different densities and sizes ---
    Xd, _ = generate_data(centers=[[0, 0], [4, 0]], std=[0.3, 2.0], n_points=[50, 400])
    C, P, _ = kmeans(Xd, K=2)
    plot_clusters(C, P, "Different densities", "fig_density.png")

    # --- Image segmentation for several K ---
    # fruits and vegetables image of the TP subject
    img = io.imread("legumes.png")[:, :, :3]   # 213 x 284 image, R, G, B only
    Ks = [2, 4, 8, 16]
    fig, axes = plt.subplots(1, len(Ks) + 1, figsize=(18, 4))
    axes[0].imshow(img)
    axes[0].set_title("Original")
    for ax, K in zip(axes[1:], Ks):
        seg = segment_image(img, K)
        io.imsave(f"segmented_K{K}.png", seg)
        ax.imshow(seg)
        ax.set_title(f"K = {K}")
    for ax in axes:
        ax.axis("off")
    plt.savefig("fig_segmentation.png", dpi=120, bbox_inches="tight")
    plt.show()
