
from sklearn.datasets import fetch_california_housing
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
import seaborn as sns
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

data = fetch_california_housing(as_frame=True)
X = data.data
y = data.target

X.to_csv('california_housing.csv')


# print(X.info())
# print(X.describe())
# print(X.shape)
#
# print(X.isna().sum())

# fig , axes = plt.subplots(nrows=1, ncols=3, figsize=(15,8))
# sns.scatterplot(x=X['MedInc'], y=y, ax=axes[0])
# sns.scatterplot(x=X['Latitude'], y=y, ax=axes[1])
# sns.scatterplot(x=X['Longitude'], y=y, ax=axes[2])
# plt.show()

X_train , X_test , y_train ,y_test = train_test_split(X , y , test_size = 0.2 , random_state = 42)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

lR = LinearRegression()

lR.fit(X_train, y_train)

y_predict = lR.predict(X_test)

r2 = r2_score(y_test, y_predict)
mae = mean_absolute_error(y_test, y_predict)
rmse = np.sqrt(mean_squared_error(y_test, y_predict))

print(r2)
print(mae)
print(rmse)