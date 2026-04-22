# Supervised Learning Lab: Regression, SVM, and k-NN
Based on the lecture by Dr. A. Paul, Yuan Ze University.

## 🎯 Learning Objectives
1.  **Regression**: Predict continuous values and interpret $R^2$ and MSE.
2.  **SVM**: Understand hyperplanes, margins, and the kernel trick.
3.  **k-NN**: Observe how "k" and feature scaling affect classification.

## 🚀 The Challenges
### Challenge 1: The Outlier Impact
In the Regression section, you will add a "Luxury Shack" (Small Area, Massive Price). 
How does your **Mean Squared Error (MSE)** change compared to **Mean Absolute Error (MAE)**? 

### Challenge 2: Kernel Showdown
Switch the SVM kernel from `linear` to `rbf`. Observe how the decision boundary 
changes when the data is not linearly separable.

### Challenge 3: Finding 'k'
Test your k-NN model with `n_neighbors=1` and `n_neighbors=20`. 
Which one looks "smoother"?
