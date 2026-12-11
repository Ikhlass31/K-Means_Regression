# Master SETI 2026-2027 — Machine learning labs

Lab work (TP) for the supervised / unsupervised learning module of the M2 SETI, Université Paris-Saclay.
Each lab contains a Google Colab notebook and the same code as a Python script.

| Lab | Topic | Main methods |
| --- | --- | --- |
| [TP1_Kmeans](TP1_Kmeans) | Clustering and colour image segmentation | K-means implemented from scratch, multiple initialisations, choice of K |
| [TP2_Regression](TP2_Regression) | Regression and model complexity | Polynomial models (training vs test error), MLP neural network on a 2D sinus cardinal |

## Repository structure

```
TP1_Kmeans/
├── TP1_C0_Kmeans_.ipynb     # Colab notebook
├── tp_kmeans.py             # same code as a script
└── legumes.png              # image used for the colour segmentation
TP2_Regression/
├── Regression_C0.ipynb      # Colab notebook
├── tp2_regression.py        # same code as a script
└── sinc_dim2_input.csv      # 200 training inputs for the MLP
```

## Running the code

**Google Colab:** open a notebook (File > Upload notebook, or open it directly from GitHub), then Runtime > Run all.
The notebook asks you to upload the data file (`legumes.png` for TP1, `sinc_dim2_input.csv` for TP2).

**Locally:**

```bash
pip install numpy scipy matplotlib scikit-image scikit-learn
cd TP1_Kmeans && python tp_kmeans.py
cd ../TP2_Regression && python tp2_regression.py
```

Run each script from inside its own folder, so that it finds its data file.
Results are reproducible (`np.random.seed(0)`).

## Main results

- **TP1 — K-means:** perfect recovery of well-separated clusters. A single run can fall into a local minimum (24 % error on 6 clusters); keeping the best of 10 runs fixes it (0.3 % error). The elbow method recovers K = 6. Colour quantisation with 8 to 16 colours gives an image close to the original.
- **TP2 — Regression:** the optimal polynomial degree is 5 for 20 noisy samples; it increases with the number of samples and decreases with the noise level. The MLP reaches a test MSE of about 1e-3 with 30 to 80 hidden neurons.
