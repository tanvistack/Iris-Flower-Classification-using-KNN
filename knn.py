import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import(
accuracy_score,
confusion_matrix,
classification_report
)

iris=load_iris()
X=iris.data
y=iris.target
df=pd.DataFrame(
    X,
    columns=iris.feature_names
)
df['Species']=y
print(df.head())

print("Dataset Shape:", df.shape)
print("\nDataset Information:")
print(df.info())
print("\nStatistical Summary:")
print(df.describe())
print("\nMissing Values:")
print(df.isnull().sum())

X=df.drop("Species",axis=1)
y=df["Species"]
X_train,X_test,y_train,y_test=train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
scaler=StandardScaler()
X_train=scaler.fit_transform(X_train)
X_test=scaler.transform(X_test)
knn=KNeighborsClassifier(
    n_neighbors=5,
    metric='euclidean')
knn.fit(X_train,y_train)
y_pred=knn.predict(X_test)
print("Actual Values:")
print(y_test.values)
print("\nPredicted Values:")
print(y_pred)
accuracy = accuracy_score(y_test, y_pred)
print("Model Accuracy:", accuracy * 100, "%")
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=iris.target_names
))

cm=confusion_matrix(y_test,y_pred)
plt.figure(figsize=(7,5))
sns.heatmap(
    cm,
    cmap="rainbow",
    annot=True,
    fmt="d",
    xticklabels=iris.target_names,
    yticklabels=iris.target_names,
)
plt.xlabel("Predicted Species")
plt.ylabel("Actual Species")
plt.title("KNN Confusion Matrix")
plt.show()

k_values=range(1,21)
accuracies=[]
for k in k_values:
    model=KNeighborsClassifier(n_neighbors=k)
    model.fit(X_train,y_train)
    predictions=model.predict(X_test)
    accuracy=accuracy_score(y_test,predictions)
    accuracies.append(accuracy)
plt.figure(figsize=(8,5))
plt.plot(k_values,accuracies,marker='o')
plt.xlabel("Number of Neighbors (k)")
plt.ylabel("Accuracy")
plt.title("K value vs Accuracy")
plt.xticks(k_values)
plt.grid()
plt.show()

new_flower=pd.DataFrame({
    'sepal length (cm)':[5.1],
    'sepal width (cm)':[3.5],
    'petal length (cm)' :[1.4],
    'petal width (cm)':[0.2]
})
new_flower_scaled=scaler.transform(new_flower)
prediction=knn.predict(new_flower_scaled)
predicted_species=iris.target_names[prediction[0]]
print("Predicted Flower Species:",predicted_species)
