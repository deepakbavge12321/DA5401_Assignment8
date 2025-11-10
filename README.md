# DA5401 – Assignment 8: Ensemble Learning for Complex Regression Modeling on Bike Share Data  

**Name:** Bavge Deepak Rajkumar  
**Roll Number:** NA22B031  

---

## Overview  

This assignment explores **ensemble learning techniques** for a complex regression problem using the **Bike Sharing Demand Dataset**.  
The goal is to predict the total hourly bike rentals (`cnt`) by modeling nonlinear relationships between environmental and temporal variables.  
Three ensemble paradigms — **Bagging**, **Boosting**, and **Stacking** — are compared to a single-model baseline to study how they address the **bias–variance trade-off**.  

The exercise highlights how **ensemble diversity and meta-learning** can yield stronger generalization than any individual model.

---

## Dataset Used  

- **Source:** [UCI Bike Sharing Dataset](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset)  
- **File Used:** `hour.csv` (17,379 hourly samples)  
- **Target Variable:** `cnt` – total number of rented bikes per hour  
- **Features:** Temporal (hour, month, weekday), weather (temperature, humidity, windspeed), and seasonal indicators  
- **Nature:** Continuous regression task with nonlinear dependencies  

Each observation represents an hour of a particular day in 2011–2012, along with contextual weather and calendar variables influencing the total rentals.

---

## Assignment Breakdown  

### **Part A – Data Preprocessing and Baseline Evaluation**

#### Q1. Data Loading and Feature Engineering  
- Loaded `hour.csv` and removed irrelevant columns (`instant`, `dteday`, `casual`, `registered`).  
- Encoded categorical variables (`season`, `mnth`, `hr`, `weekday`, `weathersit`) using one-hot encoding.  
- Defined feature matrix **X** and target vector **y** (`cnt`).  

#### Q2. Train–Test Split  
- Split dataset into **80% training** and **20% testing** subsets with `random_state=42`.  

#### Q3. Baseline Models  
- Trained two simple regressors:
  - **Decision Tree Regressor** (`max_depth=6`)
  - **Linear Regression**  
- **Linear Regression** achieved the lowest RMSE (**100.47**) and was used as the baseline reference.  

---

### **Part B – Ensemble Techniques for Bias and Variance Reduction**

#### Q1. Bagging (Variance Reduction)  
- Implemented **Bagging Regressor** with a **Decision Tree (max_depth=6)** as base estimator and **50 estimators**.  
- **RMSE:** 112.34  
- Bagging reduced variance compared to a single Decision Tree (118.46 → 112.34) but failed to outperform the linear baseline,  
  suggesting that variance was not the primary source of error in this data.

#### Q2. Boosting (Bias Reduction)  
- Implemented **Gradient Boosting Regressor** with 200 estimators and learning rate = 0.05.  
- **RMSE:** 79.33  
- Outperformed all previous models, confirming Boosting’s bias-reduction capability by iteratively correcting residuals.

---

### **Part C – Stacking for Optimal Performance**

#### Q1. Stacking Implementation  
- **Base Learners (Level-0):**
  1. K-Nearest Neighbors Regressor  
  2. Bagging Regressor  
  3. Gradient Boosting Regressor  
- **Meta-Learner (Level-1):** Ridge Regression  

The meta-model learned how to combine predictions from diverse base learners to minimize residual bias and variance jointly.

#### Q2. Evaluation  
- **Stacking Regressor RMSE:** **62.997**  
- This ensemble achieved the lowest RMSE overall, demonstrating the power of meta-learning to integrate different inductive biases.

---

### **Part D – Final Analysis**

| Model                         | RMSE     |
|-------------------------------|----------:|
| **Stacking Regressor**        | **62.997** |
| Gradient Boosting Regressor   | 79.333 |
| Linear Regression (Baseline)  | 100.473 |
| Bagging Regressor             | 112.343 |
| Decision Tree                 | 118.456 |

#### **Interpretation**
- **Bagging** reduced variance over a single Decision Tree but offered limited overall improvement.  
- **Boosting** significantly reduced bias, capturing nonlinear relationships overlooked by linear models.  
- **Stacking** combined both strengths — bias correction and variance smoothing — leading to the most accurate and stable predictions.  

The results illustrate the **bias–variance decomposition** clearly:
- Bagging controls variance.
- Boosting corrects bias.
- Stacking synthesizes model diversity for optimal generalization.

---

## How to Run  

1. Place `hour.csv` in the same directory as the notebook.  
2. Open the `Ensemble.ipynb` notebook and execute all cells sequentially.  
3. Outputs generated:
   - Data preprocessing summary  
   - Baseline and ensemble model training  
   - RMSE comparison table  
   - Final conclusion section  

**Dependencies:**  
`pandas`, `numpy`, `matplotlib`, `scikit-learn`

---

## Key Learnings  

- Ensemble methods consistently outperform individual learners by aggregating complementary patterns.  
- **Bagging** stabilizes high-variance estimators but cannot handle strong bias.  
- **Boosting** incrementally improves model accuracy by learning from residuals.  
- **Stacking** achieves the best of both worlds through learned combination.  
- The **bias–variance trade-off** is best resolved through model diversity rather than parameter tuning alone.  

---

## Final Recommendation  

**Best Model:** 🏆 **Stacking Regressor**  
- Achieved the lowest RMSE (**62.997**)  
- Effectively balanced bias and variance through meta-learning  
- Demonstrated consistent and robust predictive performance  

**Secondary Choice:** **Gradient Boosting Regressor** – strong, interpretable, and easier to tune for real-world applications.  
