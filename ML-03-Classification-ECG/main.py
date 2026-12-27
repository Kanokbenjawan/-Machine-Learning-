
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# ==========================================
# 1. Load Dataset
# ==========================================

train_path = "dataset/mitbih_train.csv"
test_path = "dataset/mitbih_test.csv"

train_data = pd.read_csv(train_path, header=None)
test_data = pd.read_csv(test_path, header=None)

print("===== DATASET SIZE =====")
print("Training:", train_data.shape)
print("Testing:", test_data.shape)


# ==========================================
# 2. Data Inspection
# ==========================================

print("\n===== MISSING VALUES =====")
print("Training:", train_data.isnull().sum().sum())
print("Testing:", test_data.isnull().sum().sum())

print("\n===== DUPLICATE ROWS =====")
print("Training:", train_data.duplicated().sum())
print("Testing:", test_data.duplicated().sum())

print("\n===== LABEL DISTRIBUTION =====")
print(train_data.iloc[:, -1].value_counts().sort_index())


# ==========================================
# 3. Data Preparation
# ==========================================

X_train = train_data.iloc[:, :-1]
y_train = train_data.iloc[:, -1]

X_test = test_data.iloc[:, :-1]
y_test = test_data.iloc[:, -1]

print("\n===== DATA PREPARATION =====")
print("X_train:", X_train.shape)
print("y_train:", y_train.shape)
print("X_test:", X_test.shape)
print("y_test:", y_test.shape)


# ==========================================
# 4. Model Training
# ==========================================

# Model A: Decision Tree ปกติ
model_normal = DecisionTreeClassifier(random_state=42)

# Model B: Decision Tree แบบ Balanced
model_balanced = DecisionTreeClassifier(
    random_state=42,
    class_weight="balanced"
)

print("\n===== MODEL TRAINING =====")

model_normal.fit(X_train, y_train)
print("Normal Decision Tree: Completed")

model_balanced.fit(X_train, y_train)
print("Balanced Decision Tree: Completed")


# ==========================================
# 5. Model Evaluation
# ==========================================

models = {
    "Normal Decision Tree": model_normal,
    "Balanced Decision Tree": model_balanced
}

results = []

for model_name, model in models.items():

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    print("\n================================")
    print(model_name)
    print("================================")

    print("Accuracy:", round(accuracy * 100, 2), "%")

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            y_pred,
            zero_division=0
        )
    )

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    report = classification_report(
        y_test,
        y_pred,
        output_dict=True,
        zero_division=0
    )

    results.append({
        "Model": model_name,
        "Accuracy": accuracy,
        "Macro Precision": report["macro avg"]["precision"],
        "Macro Recall": report["macro avg"]["recall"],
        "Macro F1-score": report["macro avg"]["f1-score"]
    })


# ==========================================
# 6. Model Comparison
# ==========================================

comparison = pd.DataFrame(results)

print("\n===== MODEL COMPARISON =====")
print(comparison.to_string(index=False))

print("\n===== PROGRAM COMPLETED =====")
