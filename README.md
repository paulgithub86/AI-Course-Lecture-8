# Supervised Learning Lab: Regression, SVM, and k-NN
[cite_start]Based on the lecture by Dr. A. Paul, Yuan Ze University[cite: 4, 5].

## 🎯 Learning Objectives
1.  [cite_start]**Regression**: Predict continuous values and interpret $R^2$ and MSE[cite: 21, 118].
2.  [cite_start]**SVM**: Understand hyperplanes, margins, and the kernel trick[cite: 313, 315, 360].
3.  [cite_start]**k-NN**: Observe how "k" and feature scaling affect classification[cite: 557, 564, 629].

## 🚀 The Challenges
### Challenge 1: The Outlier Impact
In the Regression section, you will add a "Luxury Shack" (Small Area, Massive Price). 
[cite_start]How does your **Mean Squared Error (MSE)** change compared to **Mean Absolute Error (MAE)**? [cite: 138, 155]

### Challenge 2: Kernel Showdown
Switch the SVM kernel from `linear` to `rbf`. Observe how the decision boundary 
[cite_start]changes when the data is not linearly separable[cite: 349, 367].

### Challenge 3: Finding 'k'
Test your k-NN model with `n_neighbors=1` and `n_neighbors=20`. 
Which one looks "smoother"?
