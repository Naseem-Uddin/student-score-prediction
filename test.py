import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

import joblib
import json

data = pd.read_csv('StudentPerformanceFactors.csv')

# print(data.head())
# print(data.info())
# print(data.isna().sum()) 78 family income, 90 parent education level, and 67 distance from home is null and will be dropped

data = data.dropna(axis=0)

#print(data.columns)
#print(data.isna().sum())

'''     ALL FEATURES LIST ->
        ['Hours_Studied', 'Attendance', 'Parental_Involvement',
        'Access_to_Resources', 'Extracurricular_Activities', 'Sleep_Hours',
        'Previous_Scores', 'Motivation_Level', 'Internet_Access',
        'Tutoring_Sessions', 'Family_Income', 'Teacher_Quality', 'School_Type',
        'Peer_Influence', 'Physical_Activity', 'Learning_Disabilities',
        'Parental_Education_Level', 'Distance_from_Home', 'Gender',
        'Exam_Score']
'''

personal_features = ['Hours_Studied', 'Attendance','Access_to_Resources', 
                    'Extracurricular_Activities', 'Sleep_Hours', 'Motivation_Level',
                    'Tutoring_Sessions', 'Teacher_Quality', 'School_Type', 'Learning_Disabilities']

X = data[personal_features]
X = pd.get_dummies(X, drop_first=True) #one hot encoding

y = data['Exam_Score']

linear_regression = LinearRegression()

#plt.scatter(X['Hours_Studied'], y)
#plt.xlabel("Studied Hours (X)")
#plt.ylabel("Score (y)")
#plt.title("Hours studied to Exam Score")
#plt.show()

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

linear_regression.fit(X_train, y_train)
#print("training is over")

y_pred = linear_regression.predict(X_test)

intercept = linear_regression.intercept_
coef = linear_regression.coef_
print(f"Intercept: {intercept}")
print(f"Coefficients: {coef}")

# Calculate evaluation metrics
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"\nMean Squared Error (MSE): {mse:.4f}")
print(f"R-squared (R²) Score: {r2:.4f}")

# Plot the actual values (y_test) vs. the predicted values (y_pred)
#plt.scatter(y_test, y_pred, alpha=0.7)
#plt.xlabel("Actual Scores (y_test)")
#plt.ylabel("Predicted Scores (y_pred)")
#plt.title("Actual vs. Predicted Scores")

# Add a line for perfect predictions
#plt.plot([min(y_test), max(y_test)], [min(y_test), max(y_test)], color='red', linestyle='--', lw=2)

#plt.show()

joblib.dump(linear_regression, 'my_model.pkl')

all_features = ['Hours_Studied', 'Attendance', 'Parental_Involvement',
        'Access_to_Resources', 'Extracurricular_Activities', 'Sleep_Hours',
        'Previous_Scores', 'Motivation_Level', 'Internet_Access',
        'Tutoring_Sessions', 'Family_Income', 'Teacher_Quality', 'School_Type',
        'Peer_Influence', 'Physical_Activity', 'Learning_Disabilities',
        'Parental_Education_Level', 'Distance_from_Home', 'Gender']

X = data[all_features]
X = pd.get_dummies(X, drop_first=True)

standard_model = LinearRegression()

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

standard_model.fit(X_train, y_train)

y_pred = standard_model.predict(X_test)

standard_intercept = standard_model.intercept_
standard_coefficient = standard_model.coef_

print(f"Standard Intercept: {standard_intercept}")
print(f"Standard Coefficients: {standard_coefficient}")

standard_mse = mean_squared_error(y_test, y_pred)
standard_r2 = r2_score(y_test, y_pred)

print(f"\nMean Squared Error (MSE): {standard_mse:.4f}")
print(f"R-squared (R²) Score: {standard_r2:.4f}")

#plt.scatter(y_test, y_pred, alpha=0.7)
#plt.xlabel("Actual Scores (y_test)")
#plt.ylabel("Predicted Scores (y_pred)")
#splt.title("Actual vs. Predicted Scores")

# Add a line for perfect predictions
#plt.plot([min(y_test), max(y_test)], [min(y_test), max(y_test)], color='red', linestyle='--', lw=2)

#plt.show()

#joblib.dump(standard_model, 'standard_model.pkl')

feature_names = X_train.columns.tolist() 
feature_importance = pd.Series(standard_coefficient, index=feature_names)
sorted_features = feature_importance.sort_values()

plt.figure(figsize=(12, 8))
colors = ['red' if c < 0 else 'green' for c in sorted_features] # Red for negative, green for positive

plt.barh(sorted_features.index, sorted_features.values, color=colors)

start = round(min(sorted_features.values), 1) - 0.2
stop = round(max(sorted_features.values), 1) + 0.2
detailed_ticks = np.arange(start, stop, 0.1)

plt.xticks(ticks=detailed_ticks, rotation=45)

plt.title('Impact of Each Feature on Exam Score')
plt.xlabel('Coefficient Value (Impact)')
plt.ylabel('Feature')
plt.tight_layout()

plt.show()