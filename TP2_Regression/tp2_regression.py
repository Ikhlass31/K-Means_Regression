"""
TP 2 - Regression (Master SETI 2026-2027)

Part 1: polynomial models in dimension 1 -> find the optimal degree (EQMA / EQMT)
Part 2: MLP neural network to model a 2D sinus cardinal surface
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.neural_network import MLPRegressor

np.random.seed(0)  # reproducible results


# ===========================================================================
# PART 1 - POLYNOMIAL MODELS
# ===========================================================================

# ---------------------------------------------------------------------------
# Functions given in the TP subject
# ---------------------------------------------------------------------------
def genere_exemple_dim1(xmin, xmax, NbEx, sigma):
    """Noisy samples of y = sin(-pi + 2*pi*x) on [xmin, xmax]."""
    x = np.arange(xmin, xmax, (xmax - xmin) / NbEx)
    y = np.sin(-np.pi + 2 * x * np.pi) + np.random.normal(loc=0, scale=sigma, size=x.size)
    return x.reshape(-1, 1), y


def getMSE(x, y, reg):
    """Mean squared error of model reg on (x, y)."""
    return sum(pow(reg.predict(x) - y, 2)) / x.shape[0]


def plot_model(Xa, Ya, Xt, Yt, reg, nameFig, ax=None):
    """Training points (red stars), true function (blue), model prediction (red line)."""
    if ax is None:
        ax = plt.gca()
    Ypred = reg.predict(Xt)
    ax.plot(Xa[:, 1], Ya, '*r', label="Training points")
    ax.plot(Xt[:, 1], Yt, '-b', label="True function")
    ax.plot(Xt[:, 1], Ypred, '-r', label="Model")
    ax.set_ylim(-1.6, 1.6)
    ax.set_title(nameFig)
    ax.grid()


def plot_error_profile(L_error_app, L_error_test, nameFig, ax=None):
    """EQMA (red) and EQMT (blue) versus the polynomial degree, log scale."""
    if ax is None:
        ax = plt.gca()
    degrees = range(1, len(L_error_app) + 1)
    ax.semilogy(degrees, L_error_app, '-or', label="EQMA (training)")
    ax.semilogy(degrees, L_error_test, '-ob', label="EQMT (test)")
    ax.set_xlabel("Polynomial degree")
    ax.set_ylabel("Mean squared error")
    ax.set_title(nameFig)
    ax.legend()
    ax.grid()


def plot_confusion(Xt, Yt, reg, nameFig, ax=None):
    """Predicted versus desired output: a perfect model lies on the first bisector."""
    if ax is None:
        ax = plt.gca()
    ax.plot(Yt, reg.predict(Xt), '.b', label="Model")
    ax.plot(Yt, Yt, '-r', label="Perfect model")
    ax.set_xlabel("Desired output")
    ax.set_ylabel("Predicted output")
    ax.set_title(nameFig)
    ax.legend()
    ax.grid()


# ---------------------------------------------------------------------------
# Polynomial model of a given degree
# ---------------------------------------------------------------------------
def fit_poly(xapp, yapp, degree):
    """Build the matrix H = [1, x, x^2, ..., x^degree] and fit beta by least squares."""
    poly = PolynomialFeatures(degree)
    Xa = poly.fit_transform(xapp)
    reg = LinearRegression().fit(Xa, yapp)
    return poly, reg


# ---------------------------------------------------------------------------
# Main script of part 1 (completed version of the script of the subject)
# ---------------------------------------------------------------------------
def main(degreMax=12, NbEx=20, sigma=0.2, xmin=0, xmax=1.2, show=True, verbose=True):
    xapp, yapp = genere_exemple_dim1(xmin, xmax, NbEx, sigma)   # training set (noisy)
    xtest, ytest = genere_exemple_dim1(xmin, xmax, 200, 0)      # test set (no noise)

    L_error_app = []
    L_error_test = []
    models = {}

    for i in range(1, degreMax + 1):
        # Transformation of the inputs of the training and test sets
        poly, reg = fit_poly(xapp, yapp, i)
        Xa = poly.transform(xapp)
        Xt = poly.transform(xtest)

        # Training and test errors
        L_error_app.append(getMSE(Xa, yapp, reg))
        L_error_test.append(getMSE(Xt, ytest, reg))
        models[i] = (Xa, Xt, reg)

    # Optimal degree = lowest test error
    best = int(np.argmin(L_error_test)) + 1
    if verbose:
        print(f"NbEx = {NbEx}, sigma = {sigma} -> best degree = {best}, "
              f"EQMT = {L_error_test[best - 1]:.2e}")

    if show:
        # Models for a few degrees: underfitting, optimal, overfitting
        fig, axes = plt.subplots(1, 4, figsize=(18, 4))
        for ax, d in zip(axes, [1, 3, best, degreMax]):
            Xa, Xt, reg = models[d]
            plot_model(Xa, yapp, Xt, ytest, reg, f"Degree {d}", ax)
        axes[0].legend(fontsize=8)
        plt.savefig("fig_poly_models.png", dpi=150, bbox_inches="tight")
        plt.show()

        # Error profile and confusion plot of the best model
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        plot_error_profile(L_error_app, L_error_test, "EQMA and EQMT vs degree", axes[0])
        Xa, Xt, reg = models[best]
        plot_confusion(Xt, ytest, reg, f"Confusion plot (degree {best})", axes[1])
        plt.savefig("fig_poly_profile.png", dpi=150, bbox_inches="tight")
        plt.show()

    return L_error_app, L_error_test, best


def mean_test_profile(NbEx, sigma, n_repeat=20, degreMax=12):
    """Mean EQMT for each degree over n_repeat random training sets."""
    all_test = []
    for _ in range(n_repeat):
        _, L_test, _ = main(degreMax=degreMax, NbEx=NbEx, sigma=sigma, show=False, verbose=False)
        all_test.append(L_test)
    mean_test = np.mean(all_test, axis=0)
    best = int(np.argmin(mean_test)) + 1
    print(f"NbEx = {NbEx}, sigma = {sigma} -> best degree (mean over {n_repeat} draws) = {best}, "
          f"mean EQMT = {mean_test[best - 1]:.2e}")
    return mean_test, best


# ===========================================================================
# PART 2 - MLP NEURAL NETWORK ON THE SINUS CARDINAL SURFACE
# ===========================================================================

def sinus_cardinal(x):
    """Sinus cardinal of the subject. x is a vector of 2 values in [0, 1]."""
    A = np.array([[1, 1], [-2, 1]])
    b = np.array([0.2, -0.3])

    x = -np.pi + 2 * x * np.pi
    z = A.dot(x + b)
    h = np.sqrt(np.transpose(z).dot(z))
    if np.abs(h) < 0.001:
        y = 1
    else:
        y = np.sin(h) / h
    return y


def load_inputs(fileData):
    """Read the 200 training inputs from the csv file."""
    with open(fileData, 'r') as f:
        f.readline()  # skip the header
        X = np.loadtxt(f, delimiter=';')
    return X


def make_grid(n=40):
    """Test inputs: regular n x n grid on [0, 1] x [0, 1]."""
    v = np.linspace(0, 1, n)
    X1, X2 = np.meshgrid(v, v)
    Xtest = np.column_stack([X1.ravel(), X2.ravel()])
    return Xtest, X1, X2


def compute_outputs(X):
    """Desired output y = sinus_cardinal(x) for every row of X."""
    return np.array([sinus_cardinal(x) for x in X])


def build_mlp(n_hidden, seed):
    """MLP with one hidden layer of n_hidden neurons (tanh)."""
    return MLPRegressor(hidden_layer_sizes=(n_hidden,), activation='tanh',
                        solver='lbfgs', max_iter=5000, random_state=seed)


def mse(y, ypred):
    return np.mean((y - ypred) ** 2)


def plot_surfaces(X1, X2, Ytest, Ypred, nameFig):
    """True surface and modelled surface side by side."""
    fig = plt.figure(figsize=(13, 5))
    for k, (Z, title) in enumerate([(Ytest, "True surface (sinus cardinal)"),
                                    (Ypred, "Surface modelled by the MLP")]):
        ax = fig.add_subplot(1, 2, k + 1, projection='3d')
        surf = ax.plot_surface(X1, X2, Z.reshape(X1.shape), cmap=cm.coolwarm,
                               linewidth=0, antialiased=False, vmin=-0.25, vmax=1)
        ax.set_zlim(-0.4, 1.01)
        ax.set_xlabel("x1")
        ax.set_ylabel("x2")
        ax.set_title(title)
    fig.colorbar(surf, ax=fig.axes, shrink=0.5, aspect=10)
    plt.savefig(nameFig, dpi=150, bbox_inches="tight")
    plt.show()


def main_mlp(fileData="sinc_dim2_input.csv", hidden_list=(1, 2, 3, 5, 8, 10, 15, 20, 30, 50, 80),
             n_init=5):
    # Training set: 200 given inputs + desired outputs
    Xapp = load_inputs(fileData)
    Yapp = compute_outputs(Xapp)

    # Test set: 40 x 40 grid = 1600 points
    Xtest, X1, X2 = make_grid(40)
    Ytest = compute_outputs(Xtest)

    # Training inputs
    plt.figure(figsize=(4.5, 4.5))
    plt.plot(Xapp[:, 0], Xapp[:, 1], '.')
    plt.xlabel("x1")
    plt.ylabel("x2")
    plt.title("200 training inputs")
    plt.savefig("fig_mlp_inputs.png", dpi=150, bbox_inches="tight")
    plt.show()

    # For each complexity (number of hidden neurons): several initialisations
    app_mean, test_mean, test_std = [], [], []
    for h in hidden_list:
        e_app, e_test = [], []
        for seed in range(n_init):
            mlp = build_mlp(h, seed).fit(Xapp, Yapp)
            e_app.append(mse(Yapp, mlp.predict(Xapp)))
            e_test.append(mse(Ytest, mlp.predict(Xtest)))
        app_mean.append(np.mean(e_app))
        test_mean.append(np.mean(e_test))
        test_std.append(np.std(e_test))
        print(f"{h:3d} hidden neurons: EQMA = {np.mean(e_app):.2e}, "
              f"EQMT = {np.mean(e_test):.2e} (+/- {np.std(e_test):.1e})")

    # Error profile: mean over the initialisations
    plt.figure(figsize=(6.5, 4.5))
    plt.semilogy(hidden_list, app_mean, '-or', label="EQMA (training), mean")
    plt.semilogy(hidden_list, test_mean, '-ob', label="EQMT (test), mean")
    plt.xlabel("Number of hidden neurons")
    plt.ylabel("Mean squared error")
    plt.title(f"MLP: errors vs complexity ({n_init} initialisations)")
    plt.legend()
    plt.grid()
    plt.savefig("fig_mlp_profile.png", dpi=150, bbox_inches="tight")
    plt.show()

    # Chosen complexity = lowest mean test error; keep the best initialisation
    best_h = hidden_list[int(np.argmin(test_mean))]
    models = [build_mlp(best_h, seed).fit(Xapp, Yapp) for seed in range(n_init)]
    best_model = min(models, key=lambda m: mse(Yapp, m.predict(Xapp)))
    Ypred = best_model.predict(Xtest)
    print(f"Chosen model: {best_h} hidden neurons, EQMA = {mse(Yapp, best_model.predict(Xapp)):.2e}, "
          f"EQMT = {mse(Ytest, Ypred):.2e}")

    # Surfaces and confusion plot
    plot_surfaces(X1, X2, Ytest, Ypred, "fig_mlp_surfaces.png")
    plt.figure(figsize=(5, 5))
    plot_confusion(Xtest, Ytest, best_model, f"Confusion plot (MLP, {best_h} neurons)")
    plt.savefig("fig_mlp_confusion.png", dpi=150, bbox_inches="tight")
    plt.show()

    return hidden_list, app_mean, test_mean, test_std, best_h


# ===========================================================================
# EXPERIMENTS
# ===========================================================================
if __name__ == "__main__":

    # ---------------- Part 1: reference case (subject parameters) ----------------
    main(degreMax=12, NbEx=20, sigma=0.2)

    # ---------------- Exploration 1: number of examples ----------------
    # (each curve = mean over 20 random training sets, to remove the effect of one draw)
    plt.figure(figsize=(6.5, 4.5))
    for NbEx in [10, 20, 50, 200]:
        L_test, best = mean_test_profile(NbEx=NbEx, sigma=0.2)
        plt.semilogy(range(1, 13), L_test, '-o', label=f"NbEx = {NbEx} (best degree {best})")
    plt.xlabel("Polynomial degree")
    plt.ylabel("Mean EQMT over 20 draws")
    plt.title("Effect of the number of examples (sigma = 0.2)")
    plt.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1, 1))
    plt.grid()
    plt.savefig("fig_poly_nbex.png", dpi=150, bbox_inches="tight")
    plt.show()

    # ---------------- Exploration 2: noise level ----------------
    plt.figure(figsize=(6.5, 4.5))
    for sigma in [0.01, 0.05, 0.2, 0.5]:
        L_test, best = mean_test_profile(NbEx=20, sigma=sigma)
        plt.semilogy(range(1, 13), L_test, '-o', label=f"sigma = {sigma} (best degree {best})")
    plt.xlabel("Polynomial degree")
    plt.ylabel("Mean EQMT over 20 draws")
    plt.title("Effect of the noise level (NbEx = 20)")
    plt.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1, 1))
    plt.grid()
    plt.savefig("fig_poly_sigma.png", dpi=150, bbox_inches="tight")
    plt.show()

    # ---------------- Exploration 3: test outside the training domain ----------------
    xapp, yapp = genere_exemple_dim1(0, 1.2, 20, 0.2)
    xwide, ywide = genere_exemple_dim1(-0.3, 1.5, 300, 0)    # wider domain, no noise
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for ax, d in zip(axes, [5, 9]):
        poly, reg = fit_poly(xapp, yapp, d)
        ax.plot(xapp, yapp, '*r', label="Training points")
        ax.plot(xwide, ywide, '-b', label="True function")
        ax.plot(xwide, reg.predict(poly.transform(xwide)), '-r', label="Model")
        ax.axvspan(0, 1.2, color="green", alpha=0.08, label="Training domain")
        ax.set_ylim(-3, 3)
        ax.set_title(f"Degree {d}: test on [-0.3, 1.5]")
        ax.legend(fontsize=8)
        ax.grid()
    plt.savefig("fig_poly_extrapolation.png", dpi=150, bbox_inches="tight")
    plt.show()

    # ---------------- Part 2: MLP ----------------
    main_mlp("sinc_dim2_input.csv")
