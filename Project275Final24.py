
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error

sns.set_theme(style="whitegrid", palette="Set2")


df = pd.read_csv("D:/Downloads/3b01bcb8-0b14-4abf-b6f2-c1bfd384ba69.csv")


# 3. DATA CLEANING

df.drop_duplicates(inplace=True)

df['last_update'] = pd.to_datetime(df['last_update'], errors='coerce')

num_cols = df.select_dtypes(include=np.number).columns
cat_cols = df.select_dtypes(include='object').columns

for col in num_cols:
    df[col].fillna(df[col].mean(), inplace=True)

for col in cat_cols:
    df[col].fillna(df[col].mode()[0], inplace=True)
    df[col] = df[col].str.lower().str.strip()


#  4. FEATURE ENGINEERING


df['pollution_range'] = df['pollutant_max'] - df['pollutant_min']

def pollution_level(x):
    if x < 50:
        return "Low"
    elif x < 100:
        return "Moderate"
    elif x < 200:
        return "High"
    else:
        return "Severe"

df['pollution_level'] = df['pollutant_avg'].apply(pollution_level)

#  5. DASHBOARD 1: To analyze the distribution of air pollution levels


plt.figure(figsize=(12,8))

cols = ['pollutant_min','pollutant_max','pollutant_avg','pollution_range']

for i, col in enumerate(cols, 1):
    plt.subplot(2,2,i)
    
    sns.histplot(df[col], kde=True, bins=30, color='skyblue')
    
    plt.axvline(df[col].mean(), color='red', linestyle='--', label='Mean')
    plt.axvline(df[col].median(), color='blue', linestyle='--', label='Median')
    
    plt.title(col)
    plt.legend()

plt.suptitle(" Distribution Dashboard", fontsize=16)
plt.tight_layout()
plt.show()


# 📊 6. DASHBOARD 2: To identify highly polluted states and regions

plt.figure(figsize=(12,5))

# Top States
plt.subplot(1,2,1)
df.groupby('state')['pollutant_avg'].mean().sort_values(ascending=False).head(5) \
.plot(kind='bar', color='teal')

plt.title("Top Polluted States")
plt.xticks(rotation=45)

# Pollution Levels
plt.subplot(1,2,2)
sns.countplot(x='pollution_level', data=df, palette='coolwarm')

plt.title("Pollution Levels")

plt.tight_layout()
plt.show()


#  7. DASHBOARD 3: To examine relationships between pollution indicators


plt.figure(figsize=(12,6))

# Range vs Avg
plt.subplot(1,2,1)
sns.regplot(
    x='pollution_range',
    y='pollutant_avg',
    data=df,
    scatter_kws={'alpha':0.3},
    line_kws={'color':'red'}
)
plt.title("Range vs Avg")

# Min vs Avg
plt.subplot(1,2,2)
sns.regplot(
    x='pollutant_min',
    y='pollutant_avg',
    data=df,
    scatter_kws={'alpha':0.3},
    line_kws={'color':'green'}
)
plt.title("Min vs Avg")

plt.tight_layout()
plt.show()


#  8. DASHBOARD 4: To detect extreme pollution events (outliers)


plt.figure(figsize=(12,6))

# Heatmap
plt.subplot(1,2,1)
sns.heatmap(
    df.select_dtypes(include=np.number).corr(),
    cmap='coolwarm',
    annot=True
)
plt.title("Correlation Heatmap")

# Boxplot
plt.subplot(1,2,2)
sns.boxplot(x=df['pollutant_avg'], color='orange')
plt.title("Pollution Outliers")

plt.tight_layout()
plt.show()


#  9. MACHINE LEARNING
# To build a predictive model for air pollution

X = df[['pollutant_min','pollutant_max','pollution_range']]
y = df['pollutant_avg']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("\n MODEL PERFORMANCE")
print("R2 Score:", r2_score(y_test, y_pred))
print("MSE:", mean_squared_error(y_test, y_pred))


#  10. MODEL VISUAL


plt.figure(figsize=(6,5))

plt.scatter(y_test, y_pred, alpha=0.6)

plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    color='red'
)

plt.xlabel("Actual")
plt.ylabel("Predicted")
plt.title("Actual vs Predicted")

plt.show()


#  11. FEATURE IMPORTANCE


importance = pd.DataFrame({
    'Feature': X.columns,
    'Coefficient': model.coef_
}).sort_values(by='Coefficient', ascending=False)

print("\n Feature Importance:\n", importance)




