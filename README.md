
# Iris Flower Classification Using KNN

## Project Overview

This project focuses on classifying Iris flowers into different species based on their sepal and petal measurements.

A **K-Nearest Neighbors (KNN)** machine learning algorithm is used to perform classification and predict the species of an Iris flower based on its input features.

## Dataset

**Dataset:** Iris Dataset

- **Source:** Scikit-learn Built-in Dataset
- **Total Records:** 150
- **Input Features:** 4
- **Target Classes:** 3

### Features

- Sepal Length
- Sepal Width
- Petal Length
- Petal Width

### Target Classes

- Iris Setosa
- Iris Versicolor
- Iris Virginica

## Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook

## Machine Learning Algorithm

**K-Nearest Neighbors (KNN)**

KNN is a supervised machine learning algorithm used for classification and regression tasks.

In this project, KNN classifies flowers by finding the K nearest data points and predicting the majority class among those neighbors.

## Project Workflow

1. Import Required Libraries
2. Load the Iris Dataset
3. Data Exploration and Understanding
4. Separate Features and Target
5. Split Dataset into Training and Testing Sets
6. Feature Scaling Using StandardScaler
7. Train the KNN Classification Model
8. Make Predictions
9. Evaluate Model Performance
10. Visualize the Confusion Matrix
11. Find the Best K Value
12. Predict a New Flower Species

## Model Configuration

- **Algorithm:** K-Nearest Neighbors
- **Number of Neighbors (K):** 5
- **Distance Metric:** Euclidean Distance
- **Train-Test Split:** 80:20
- **Feature Scaling:** StandardScaler

## Evaluation Metrics

The model performance is evaluated using:

- Accuracy Score
- Confusion Matrix
- Precision
- Recall
- F1-Score

## Visualizations

The project includes:

- Confusion Matrix Heatmap
- K Value vs Accuracy Graph

## Project Structure

```text
knn-iris-flower-classification/
│
├── knn_iris.ipynb
│
├── README.md
│
└── requirements.txt
```

## Installation

Install the required Python libraries using:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn jupyter
```

## How to Run

1. Clone this repository:

```bash
git clone https://github.com/your-username/knn-iris-flower-classification.git
```

2. Navigate to the project directory:

```bash
cd knn-iris-flower-classification
```

3. Open Jupyter Notebook:

```bash
jupyter notebook
```

4. Open `knn_iris.ipynb` and run all the cells.

## Conclusion

This project demonstrates the implementation of the K-Nearest Neighbors algorithm for Iris flower classification.

It provides an understanding of supervised machine learning, distance-based classification, feature scaling, model training, and performance evaluation using Scikit-learn.

## Author

Tanvi
