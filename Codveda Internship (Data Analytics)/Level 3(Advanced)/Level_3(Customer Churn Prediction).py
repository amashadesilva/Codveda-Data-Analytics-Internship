
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report
)

from pathlib import Path


output_dir = Path("Level3_Classification_Output")
output_dir.mkdir(exist_ok=True)


df = pd.read_csv('churn-bigml-20.csv')

print("Original Dataset:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nDataset Information:")
df.info()

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Rows:")
print(df.duplicated().sum())


df = df.dropna(subset=['Churn']).copy()

y = (
    df['Churn']
    .astype(str)
    .str.strip()
    .str.lower()
    .map({'true': 1, 'false': 0})
)

valid_rows = y.notna()

df = df.loc[valid_rows].copy()
y = y.loc[valid_rows].astype(int)

X = df.drop(columns=['Churn'])


print("\nFeatures Shape:")
print(X.shape)

print("\nTarget Shape:")
print(y.shape)

print("\nTarget Distribution:")
print(y.value_counts())


categorical_cols = [
    'State',
    'Area code',
    'International plan',
    'Voice mail plan'
]

numerical_cols = [
    col for col in X.columns
    if col not in categorical_cols
]


print("\nCategorical Columns:")
print(categorical_cols)

print("\nNumerical Columns:")
print(numerical_cols)


numeric_pipeline = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

categorical_pipeline = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(handle_unknown='ignore'))
])


preprocessor = ColumnTransformer(transformers=[
    ('num', numeric_pipeline, numerical_cols),
    ('cat', categorical_pipeline, categorical_cols)
])


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


print("\nTraining Features Shape:")
print(X_train.shape)

print("\nTesting Features Shape:")
print(X_test.shape)


def create_model_pipeline(classifier):
    return Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', classifier)
    ])


models = {
    'Logistic Regression': create_model_pipeline(
        LogisticRegression(max_iter=2000)
    ),

    'Decision Tree': create_model_pipeline(
        DecisionTreeClassifier(random_state=42)
    ),

    'Random Forest': create_model_pipeline(
        RandomForestClassifier(
            n_estimators=100,
            random_state=42
        )
    )
}


results = []
fitted_models = {}
predictions = {}


for model_name, model in models.items():

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    fitted_models[model_name] = model
    predictions[model_name] = y_pred

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    results.append({
        'Model': model_name,
        'Accuracy': accuracy,
        'Precision': precision,
        'Recall': recall,
        'F1 Score': f1
    })

    print(f"\n{model_name} Results")
    print("------------------------------")
    print("Accuracy:", accuracy)
    print("Precision:", precision)
    print("Recall:", recall)
    print("F1 Score:", f1)

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        y_pred,
        target_names=['Stayed', 'Churned'],
        zero_division=0
    ))


results_df = pd.DataFrame(results)

print("\nModel Performance Comparison:")
print(results_df)

results_df.to_csv(
    output_dir / 'Model_Performance_Comparison.csv',
    index=False
)


plt.figure(figsize=(10, 6))

results_df.set_index('Model').plot(
    kind='bar',
    figsize=(10, 6)
)

plt.title('Classification Model Performance Comparison')
plt.ylabel('Score')
plt.ylim(0, 1)
plt.xticks(rotation=0)
plt.legend(loc='lower right')
plt.tight_layout()

plt.savefig(
    output_dir / 'Model_Performance_Comparison.png',
    dpi=300
)

plt.show()


param_grid = {
    'classifier__n_estimators': [100, 200],
    'classifier__max_depth': [5, 10, None],
    'classifier__min_samples_split': [2, 5]
}


rf_pipeline = create_model_pipeline(
    RandomForestClassifier(random_state=42)
)


grid_search = GridSearchCV(
    estimator=rf_pipeline,
    param_grid=param_grid,
    cv=5,
    scoring='f1',
    n_jobs=-1,
    verbose=1
)


grid_search.fit(X_train, y_train)


print("\nBest Parameters:")
print(grid_search.best_params_)

print("\nBest Cross-validation F1 Score:")
print(grid_search.best_score_)


best_rf_model = grid_search.best_estimator_

y_pred_best_rf = best_rf_model.predict(X_test)


accuracy_best = accuracy_score(y_test, y_pred_best_rf)
precision_best = precision_score(y_test, y_pred_best_rf, zero_division=0)
recall_best = recall_score(y_test, y_pred_best_rf, zero_division=0)
f1_best = f1_score(y_test, y_pred_best_rf, zero_division=0)


print("\nTuned Random Forest Results")
print("------------------------------")
print("Accuracy:", accuracy_best)
print("Precision:", precision_best)
print("Recall:", recall_best)
print("F1 Score:", f1_best)

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred_best_rf,
    target_names=['Stayed', 'Churned'],
    zero_division=0
))


tuned_result = pd.DataFrame([{
    'Model': 'Tuned Random Forest',
    'Accuracy': accuracy_best,
    'Precision': precision_best,
    'Recall': recall_best,
    'F1 Score': f1_best
}])


comparison = pd.concat(
    [results_df, tuned_result],
    ignore_index=True
)

print("\nFinal Model Comparison:")
print(comparison)

comparison.to_csv(
    output_dir / 'Final_Model_Comparison.csv',
    index=False
)


plt.figure(figsize=(10, 6))

comparison.set_index('Model').plot(
    kind='bar',
    figsize=(10, 6)
)

plt.title('Final Classification Model Comparison')
plt.ylabel('Score')
plt.ylim(0, 1)
plt.xticks(rotation=0)
plt.legend(loc='lower right')
plt.tight_layout()

plt.savefig(
    output_dir / 'Final_Model_Comparison.png',
    dpi=300
)

plt.show()


cm = confusion_matrix(y_test, y_pred_best_rf)

ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=['Stayed', 'Churned']
).plot(cmap='Blues')

plt.title('Tuned Random Forest - Confusion Matrix')
plt.tight_layout()

plt.savefig(
    output_dir / 'Tuned_Random_Forest_Confusion_Matrix.png',
    dpi=300
)

plt.show()


feature_names = (
    best_rf_model
    .named_steps['preprocessor']
    .get_feature_names_out()
)

feature_importance = pd.DataFrame({
    'Feature': feature_names,
    'Importance': best_rf_model
    .named_steps['classifier']
    .feature_importances_
})


feature_importance = feature_importance.sort_values(
    by='Importance',
    ascending=False
)


print("\nTop 10 Important Features:")
print(feature_importance.head(10))


feature_importance.to_csv(
    output_dir / 'Feature_Importance.csv',
    index=False
)


plt.figure(figsize=(10, 6))

sns.barplot(
    data=feature_importance.head(10),
    x='Importance',
    y='Feature'
)

plt.title('Top 10 Important Features')
plt.xlabel('Importance')
plt.ylabel('Feature')
plt.tight_layout()

plt.savefig(
    output_dir / 'Top_10_Feature_Importance.png',
    dpi=300
)

plt.show()


prediction_results = pd.DataFrame({
    'Actual_Churn': y_test,
    'Predicted_Churn': y_pred_best_rf
})

prediction_results.to_csv(
    output_dir / 'Churn_Predictions.csv',
    index=False
)


print("\nAll Classification Results Saved Successfully!")
print("\nLevel 3 - Classification Task Completed!")
