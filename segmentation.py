import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans

# Load data
df = pd.read_csv("C:/Users/KOTHA LIKITHA/OneDrive/Desktop/Customer_Segmentation_Project/customers.csv")
X = df[["AnnualIncome", "SpendingScore"]]

# Apply KMeans
kmeans = KMeans(n_clusters=3, random_state=42)
df["Cluster"] = kmeans.fit_predict(X)

# Plot clusters
plt.figure(figsize=(8,6))
sns.scatterplot(
    x=df["AnnualIncome"],
    y=df["SpendingScore"],
    hue=df["Cluster"],
    palette="viridis"
)

plt.title("Customer Segmentation")
plt.show()

# Cluster summary
print(df.groupby("Cluster").mean())