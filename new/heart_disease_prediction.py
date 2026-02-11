# importing required libraries
import numpy as np
import pandas as pd
import pickle
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# loading and reading the dataset
heart = pd.read_csv("heart_cleveland_upload.csv")

# creating a copy of dataset
heart_df = heart.copy()

# renaming column
heart_df = heart_df.rename(columns={'condition':'target'})
print(heart_df.head())

# features and target
x = heart_df.drop(columns='target')
y = heart_df['target']

# splitting dataset into training and testing sets
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.25, random_state=42)

# feature scaling
scaler = StandardScaler()
x_train_scaled = scaler.fit_transform(x_train)
x_test_scaled = scaler.transform(x_test)

# initialize and train logistic regression model
model = LogisticRegression(max_iter=1000, random_state=42)
model.fit(x_train_scaled, y_train)

# prediction on test data
y_pred = model.predict(x_test_scaled)

# evaluation
accuracy = accuracy_score(y_test, y_pred)
print(f'Accuracy: {accuracy * 100:.2f}%')
print('Classification Report:\n', classification_report(y_test, y_pred))
print('Confusion Matrix:\n', confusion_matrix(y_test, y_pred))

# saving the trained model
filename = 'heart-disease-prediction-logreg-model.pkl'
pickle.dump(model, open(filename, 'wb'))