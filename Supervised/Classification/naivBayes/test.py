import numpy as np
import pandas as pd 
from sklearn.model_selection import train_test_split

from nvb import NaiveBayes


df = pd.read_csv('Data.csv')
X = df.drop(columns = ['id', 'diagnosis', 'Unnamed: 32'])
y = df['diagnosis']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state = 42)

model = NaiveBayes()

model.fit(
    X_train,
    y_train
)

pred = model.predict(X_test)

acc = np.mean(pred == y_test) * 100

print(f"Accuracy: {acc:.2f}%")
