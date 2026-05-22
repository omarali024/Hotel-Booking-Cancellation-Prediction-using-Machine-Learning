# Hotel Booking Cancellation Classification Project

## 📌 Project Overview
This project builds an end-to-end machine learning pipeline to accurately predict whether a hotel booking will be canceled (`is_canceled`). By identifying high-risk reservations ahead of time, hotel management can proactively manage revenue, minimize losses from no-shows, optimize overbooking strategies, and fine-tune staffing and inventory allocations.

---

## 🛠️ Technologies & Libraries Used
The pipeline is implemented entirely in **Python** using the following core machine learning and data science ecosystem libraries:

* **Data Manipulation:** `pandas`, `numpy`
* **Data Visualization:** `matplotlib`, `seaborn`
* **Machine Learning Frameowrk:** `scikit-learn`
* **Imbalanced Data Handling:** `imblearn` (SMOTE)
* **Advanced Feature Selection:** Genetic Algorithm-based subset selection

---

## 📊 Dataset & Architecture Pipeline

The raw dataset contains 119,390 rows and 33 columns detailing booking characteristics, stay patterns, customer demographics, and pricing variables. 

### 1. Data Preprocessing & Cleaning
* **Missing Value Imputation:** * `children` missing entries were filled with `0` (assuming no children).
    * `country` missing entries were categorized as `"Unknown"` to retain the rows while noting missing data.
    * `agent` and `company` numerical identifiers were converted to strings and missing entries were imputed with `"Unknown"`.
* **Invalid Row Filtering:** Removed implausible rows where the total guest count (`adults + children + babies`) was equal to `0`.
* **Outlier Handling:** Capped severe skewness and outliers in continuous variables like `lead_time` and `adr` (Average Daily Rate) using the Interquartile Range (IQR) method with a 1.5 factor.

### 2. Feature Engineering & Class Imbalance
* **Categorical Encoding:** Applied string transformations and feature encoding (such as `LabelEncoder`) to convert textual customer segments, market segment types, and deposit configurations into machine-readable formats.
* **Class Balancing (SMOTE):** Addressed the target class imbalance between canceled and non-canceled bookings using **SMOTE (Synthetic Minority Over-sampling Technique)** to avoid model bias.
* **Genetic Algorithm (GA) Feature Selection:** Implemented a customized Genetic Algorithm optimization step to search for the most predictive, compact set of features, streamlining training efficiency and reducing overfitting.

---

## 🤖 Models Evaluated & Performance Results

Three distinct machine learning algorithms were trained on the features selected by the Genetic Algorithm, using an identical test split for a head-to-head comparison:

1.  **K-Nearest Neighbors (KNN)**
2.  **Multi-Layer Perceptron (MLP)** (Sigmoid-activated Neural Network)
3.  **Decision Tree Classifier**

### Model Comparison Summary

| Model | Accuracy | F1-Score | Precision | Recall |
| :--- | :---: | :---: | :---: | :---: |
| **KNN** | ~0.76 | ~0.70 | ~0.65 | ~0.75 |
| **MLP (Neural Network)** | ~0.80 | ~0.75 | High Interaction | Competitive |
| **Decision Tree (Final)** | **~0.84** | **~0.79** | **~0.76** | **~0.82** |

*Note: Exact variations depend on specific SMOTE random states, but the benchmarking consistently ranks the Decision Tree as the premier model for this operational dataset.*

### 🏆 Final Model Choice
The **Decision Tree Classifier** was chosen as the deployment model due to its superior balance of accuracy (~84%), robust F1-score (~0.79), and excellent human interpretability. Its clear, rule-based splits empower hotel managers to understand exactly *why* a booking is flagged as a cancellation risk.

---

## 🚀 How to Run

### 1. Clone the repository
```bash
git clone [https://github.com/YOUR_USERNAME/hotel-booking-cancellation-prediction.git](https://github.com/YOUR_USERNAME/hotel-booking-cancellation-prediction.git)
cd hotel-booking-cancellation-prediction
