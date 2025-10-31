# Employee Promotion Prediction using Decision Tree

# Step 1: Import necessary libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
from sklearn import tree

# Step 2: Load dataset
data = pd.read_csv("employee_data.csv")

# Step 3: Convert text data into numeric form (for ML)
data = pd.get_dummies(data, drop_first=True)

# Step 4: Split data into features (X) and target (y)
X = data.drop("is_promoted", axis=1)
y = data["is_promoted"]

# Step 5: Divide data into training and testing parts
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Step 6: Create Decision Tree model
model = DecisionTreeClassifier(criterion="entropy", random_state=42)
model.fit(X_train, y_train)

# Step 7: Make predictions
y_pred = model.predict(X_test)

# Step 8: Check accuracy
print("✅ Accuracy:", accuracy_score(y_test, y_pred))
print("\n🔍 Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

# Step 9: Visualize the decision tree
plt.figure(figsize=(12,8))
tree.plot_tree(model, feature_names=X.columns, class_names=["Not Promoted", "Promoted"], filled=True)
plt.show()
