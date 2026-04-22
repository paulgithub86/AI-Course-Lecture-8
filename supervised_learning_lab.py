import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, accuracy_score
from sklearn.preprocessing import StandardScaler

# ==========================================
# SECTION 1: REGRESSION (House Price Prediction)
# Reference: [cite: 33, 40]
# ==========================================
print("--- Section 1: Regression ---")
# Data from [cite: 40, 201]
data_reg = {
    'Area': [800, 1000, 1200, 1500, 1800, 2500, 3200, 1500],
    'Price': [200, 250, 300, 350, 400, 365, 425, 235]
}
df_reg = pd.DataFrame(data_reg)

X_reg = df_reg[['Area']]
y_reg = df_reg['Price']

model_reg = LinearRegression()
model_reg.fit(X_reg, y_reg)
y_pred_reg = model_reg.predict(X_reg)

# Evaluation Metrics [cite: 127, 144, 163]
print(f"MSE: {mean_squared_error(y_reg, y_pred_reg):.2f}")
print(f"MAE: {mean_absolute_error(y_reg, y_pred_reg):.2f}")
print(f"R2 Score: {r2_score(y_reg, y_pred_reg):.4f}")

# ==========================================
# SECTION 2: SVM & k-NN (Classification)
# Reference: [cite: 313, 564]
# ==========================================
print("\n--- Section 2: Classification ---")
# Dummy data for 'Age' and 'Salary' classification [cite: 435, 437]
X_class = np.array([[20, 30000], [25, 45000], [40, 100000], [50, 120000], [35, 60000], [22, 25000]])
y_class = np.array([0, 0, 1, 1, 1, 0]) # 0: No Purchase, 1: Purchased

# Scaling is CRITICAL for SVM and k-NN [cite: 447, 629]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_class)

# SVM [cite: 318, 362]
svm_model = SVC(kernel='linear', C=1.0)
svm_model.fit(X_scaled, y_class)
print(f"SVM Accuracy: {accuracy_score(y_class, svm_model.predict(X_scaled))}")

# k-NN [cite: 569, 629]
knn_model = KNeighborsClassifier(n_neighbors=3)
knn_model.fit(X_scaled, y_class)
print(f"k-NN Accuracy: {accuracy_score(y_class, knn_model.predict(X_scaled))}")

# Visualization Template [cite: 481, 520]
def plot_boundary(model, X, y, title):
    plt.scatter(X[:, 0], X[:, 1], c=y, cmap='coolwarm', edgecolors='k')
    plt.title(title)
    plt.xlabel('Age (Scaled)')
    plt.ylabel('Salary (Scaled)')
    plt.show()

# plot_boundary(svm_model, X_scaled, y_class, "SVM Decision Boundary")
