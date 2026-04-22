import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score, accuracy_score

# ======================================================
# 1. REGRESSION: The Regularization Battle (Ridge vs Lasso)
# Lecture Context: Ridge uses L2 penalty, Lasso uses L1
# ======================================================
# Data from Dr. Paul's lecture
X_reg = np.array([800, 1000, 1200, 1500, 1800]).reshape(-1, 1)
y_reg = np.array([200, 250, 300, 350, 400])

# Introducing a high-degree polynomial to test overfitting
# Challenge: Change 'alpha' (lambda in lecture) to see how coefficients shrink
ridge = Ridge(alpha=50)
lasso = Lasso(alpha=10)

ridge.fit(X_reg, y_reg)
lasso.fit(X_reg, y_reg)

print(f"Ridge Coefficients: {ridge.coef_}")  # Result: Smaller slope than OLS
print(f"Lasso Coefficients: {lasso.coef_}")  # Result: May shrink some to zero

# ======================================================
# 2. SVM: Exploring the Kernel Trick
# Lecture Context: Mapping to higher dimensions
# ======================================================
# Using the 2D sample points from the lecture
X_svm = np.array([[1, 2], [2, 3], [3, 3], [4, 1]])
y_svm = np.array([1, 1, -1, -1])  # Labels: +1 and -1

# Challenge: Toggle between 'linear', 'poly', and 'rbf'
svm_linear = SVC(kernel='linear', C=1.0)
svm_rbf = SVC(kernel='rbf', gamma=0.7)

svm_linear.fit(X_svm, y_svm)
svm_rbf.fit(X_svm, y_svm)

# ======================================================
# 3. k-NN: The "Voting" Visualization
# Lecture Context: Majority vote based on k-nearest neighbors
# ======================================================
# New point P = (3, 2.5) from numerical example
P_new = np.array([[3, 2.5]])

knn = KNeighborsClassifier(n_neighbors=3)  # Based on k=3 example
knn.fit(X_svm, y_svm)
prediction = knn.predict(P_new)

print(f"k-NN Prediction for point (3, 2.5): {prediction}")  # Should yield '+'

# ======================================================
# 4. PLOTTING FUNCTION: Visualizing the Decision Boundaries
# ======================================================
def plot_decision_boundaries(X, y, model, title):
    h = .02  # step size in the mesh
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))
    
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    
    plt.contourf(xx, yy, Z, alpha=0.3, cmap='coolwarm')
    plt.scatter(X[:, 0], X[:, 1], c=y, edgecolors='k', cmap='coolwarm')
    plt.title(title)
    plt.show()

# Run visualization for SVM
plot_decision_boundaries(X_svm, y_svm, svm_linear, "SVM Linear Boundary")
