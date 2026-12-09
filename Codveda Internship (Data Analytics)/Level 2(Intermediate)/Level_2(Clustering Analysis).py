import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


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


features = [
    'Account length',
    'Total day minutes',
    'Total eve minutes',
    'Total night minutes',
    'Total intl minutes',
    'Customer service calls'
]

X = df[features].copy()

print("\nSelected Features:")
print(X.head())

print("\nFeature Shape:")
print(X.shape)


imputer = SimpleImputer(strategy='median')

X_imputed = imputer.fit_transform(X)


scaler = StandardScaler()

X_scaled = scaler.fit_transform(X_imputed)

print("\nStandardized Data:")
print(X_scaled[:5])


wcss = []
silhouette_scores = []

k_values = range(2, 11)

for k in k_values:

    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    cluster_labels = kmeans.fit_predict(X_scaled)

    wcss.append(kmeans.inertia_)

    silhouette_scores.append(
        silhouette_score(X_scaled, cluster_labels)
    )


plt.figure(figsize=(8, 5))

plt.plot(
    range(2, 11),
    wcss,
    marker='o'
)

plt.xlabel('Number of Clusters (K)')
plt.ylabel('WCSS')
plt.title('Elbow Method')

plt.grid(True)
plt.tight_layout()

plt.savefig('KMeans_Elbow_Method.png', dpi=300)

plt.show()


plt.figure(figsize=(8, 5))

plt.plot(
    list(k_values),
    silhouette_scores,
    marker='o'
)

plt.xlabel('Number of Clusters (K)')
plt.ylabel('Silhouette Score')
plt.title('Silhouette Score for Different K Values')

plt.grid(True)
plt.tight_layout()

plt.savefig('KMeans_Silhouette_Score.png', dpi=300)

plt.show()

print("\nSilhouette Scores:")

for k, score in zip(k_values, silhouette_scores):
    print(f"K = {k}: {score:.4f}")


chosen_k = 3

print("\nSelected Number of Clusters:", chosen_k)


kmeans = KMeans(
    n_clusters=chosen_k,
    random_state=42,
    n_init=10
)

clusters = kmeans.fit_predict(X_scaled)

df['Cluster'] = clusters

print("\nCluster Distribution:")
print(df['Cluster'].value_counts().sort_index())


plt.figure(figsize=(9, 6))

sns.scatterplot(
    data=df,
    x='Total day minutes',
    y='Total eve minutes',
    hue='Cluster',
    palette='viridis',
    s=70
)

plt.title('Customer Segmentation Using K-Means')

plt.xlabel('Total Day Minutes')
plt.ylabel('Total Evening Minutes')

plt.legend(title='Cluster')
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig('KMeans_Customer_Clusters.png', dpi=300)

plt.show()


cluster_analysis = df.groupby('Cluster')[features].mean()

print("\nAverage Feature Values by Cluster:")
print(cluster_analysis)


churn_numeric = (
    df['Churn']
    .astype(str)
    .str.strip()
    .str.lower()
    .map({'true': 1, 'false': 0})
)

if churn_numeric.notna().all():

    df['Churn_Numeric'] = churn_numeric

    churn_analysis = (
        df.groupby('Cluster')['Churn_Numeric'].mean() * 100
    )

    print("\nChurn Rate by Cluster (%):")
    print(churn_analysis)

    churn_analysis.plot(
        kind='bar',
        figsize=(8, 5)
    )

    plt.title('Churn Rate by Customer Cluster')
    plt.xlabel('Cluster')
    plt.ylabel('Churn Rate (%)')
    plt.xticks(rotation=0)
    plt.tight_layout()

    plt.savefig('KMeans_Churn_Rate.png', dpi=300)

    plt.show()

else:

    print("\nCould not convert all Churn values to True/False.")


df.to_csv(
    'KMeans_Customer_Clusters.csv',
    index=False
)

print("\nClustered dataset saved successfully!")

print("\nK-Means Clustering Completed!")