import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import multivariate_normal


# 1) Parameters
mu1 = np.array([-1, 3])
mu2 = np.array([0, 6])
mu3 = np.array([-2, 4])

S1 = np.array([[1, -0.5],
               [-0.5, 2]])

S2 = np.array([[2, -2],
               [-2, 7]])

S3 = np.array([[1, 1.5],
               [1.5, 3]])

P1, P2, P3 = 1/4, 1/4, 1/2

# Gaussian objects
rv1 = multivariate_normal(mean=mu1, cov=S1)
rv2 = multivariate_normal(mean=mu2, cov=S2)
rv3 = multivariate_normal(mean=mu3, cov=S3)


# 2) Grid over the region [-10,5] x [0,10]
x = np.linspace(-10, 5, 300)
y = np.linspace(0, 10, 300)
X, Y = np.meshgrid(x, y)

pos = np.dstack((X, Y))   # shape = (ny, nx, 2)

# Likelihoods
L1 = rv1.pdf(pos)
L2 = rv2.pdf(pos)
L3 = rv3.pdf(pos)

# 3) Part (a): Level contours of likelihoods
plt.figure(figsize=(8, 6))
c1 = plt.contour(X, Y, L1, levels=8, linewidths=1.5)
c2 = plt.contour(X, Y, L2, levels=8, linewidths=1.5)
c3 = plt.contour(X, Y, L3, levels=8, linewidths=1.5)

# Means
plt.plot(mu1[0], mu1[1], 'o', markersize=8, label='Mean of Class 1')
plt.plot(mu2[0], mu2[1], '+', markersize=10, label='Mean of Class 2')
plt.plot(mu3[0], mu3[1], '*', markersize=10, label='Mean of Class 3')

plt.title('Level Contours of the Likelihood Functions')
plt.xlabel('x1')
plt.ylabel('x2')
plt.xlim([-10, 5])
plt.ylim([0, 10])
plt.grid(True)
plt.legend()
plt.show()


# 4) Bayes decision function
def classify_with_priors(priors):
    p1, p2, p3 = priors

    # log posterior up to a constant
    g1 = np.log(rv1.pdf(pos)) + np.log(p1)
    g2 = np.log(rv2.pdf(pos)) + np.log(p2)
    g3 = np.log(rv3.pdf(pos)) + np.log(p3)

    G = np.stack([g1, g2, g3], axis=-1)
    decisions = np.argmax(G, axis=-1) + 1   # classes {1,2,3}
    return decisions


# 5) Part (b): Decision regions and boundaries
decisions = classify_with_priors((P1, P2, P3))

# Plot decision regions using the required markers/colors
plt.figure(figsize=(9, 6))

# Extract points for each class
idx1 = (decisions == 1)
idx2 = (decisions == 2)
idx3 = (decisions == 3)

plt.scatter(X[idx1], Y[idx1], s=8, c='red', marker='o', label='Class 1')
plt.scatter(X[idx2], Y[idx2], s=8, c='green', marker='+', label='Class 2')
plt.scatter(X[idx3], Y[idx3], s=8, c='blue', marker='*', label='Class 3')

# Decision boundaries
# Boundary lines occur where the class label changes
plt.contour(X, Y, decisions, levels=[1.5, 2.5], colors='black', linewidths=2)

# Plot class means
plt.plot(mu1[0], mu1[1], 'ko', markersize=8)
plt.plot(mu2[0], mu2[1], 'k+', markersize=10)
plt.plot(mu3[0], mu3[1], 'k*', markersize=10)

plt.title('Bayes Decision Regions and Decision Boundaries')
plt.xlabel('x1')
plt.ylabel('x2')
plt.xlim([-10, 5])
plt.ylim([0, 10])
plt.grid(True)
plt.legend()
plt.show()


# 6) Part (c): Effect of changing priors
prior_sets = [
    (1/4, 1/4, 1/2),     # original priors
    (1/3, 1/3, 1/3),     # equal priors
    (0.6, 0.2, 0.2),     # favor class 1
    (0.2, 0.6, 0.2)      # favor class 2
]

titles = [
    'Original Priors: P1=0.25, P2=0.25, P3=0.50',
    'Equal Priors: P1=P2=P3=1/3',
    'Changed Priors: P1=0.60, P2=0.20, P3=0.20',
    'Changed Priors: P1=0.20, P2=0.60, P3=0.20'
]

fig, axes = plt.subplots(2, 2, figsize=(12, 10))

for ax, priors, title in zip(axes.ravel(), prior_sets, titles):
    dec = classify_with_priors(priors)

    idx1 = (dec == 1)
    idx2 = (dec == 2)
    idx3 = (dec == 3)

    ax.scatter(X[idx1], Y[idx1], s=5, c='red', marker='o')
    ax.scatter(X[idx2], Y[idx2], s=5, c='green', marker='+')
    ax.scatter(X[idx3], Y[idx3], s=5, c='blue', marker='*')

    ax.contour(X, Y, dec, levels=[1.5, 2.5], colors='black', linewidths=1.5)

    ax.plot(mu1[0], mu1[1], 'ko', markersize=6)
    ax.plot(mu2[0], mu2[1], 'k+', markersize=8)
    ax.plot(mu3[0], mu3[1], 'k*', markersize=8)

    ax.set_title(title)
    ax.set_xlim([-10, 5])
    ax.set_ylim([0, 10])
    ax.set_xlabel('x1')
    ax.set_ylabel('x2')
    ax.grid(True)

plt.tight_layout()
plt.show()