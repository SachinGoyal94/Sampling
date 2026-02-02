import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import RandomOverSampler
from sklearn.cluster import KMeans
import math

df = pd.read_csv('Creditcard_data.csv')

X = df.drop('Class', axis=1)
y = df['Class']

ros = RandomOverSampler(random_state=42)
X_resampled, y_resampled = ros.fit_resample(X, y)

balanced_df = pd.concat([X_resampled, y_resampled], axis=1)

train_df, test_df = train_test_split(balanced_df, test_size=0.2, random_state=42)

X_test = test_df.drop('Class', axis=1)
y_test = test_df['Class']

scaler = StandardScaler()
X_train_full = train_df.drop('Class', axis=1)
scaler.fit(X_train_full)
X_test_scaled = scaler.transform(X_test)


Z = 1.96
p = 0.5
E = 0.05
sample_size = int(math.ceil((Z**2 * p * (1-p)) / E**2))

if sample_size > len(train_df):
    sample_size = int(len(train_df) * 0.8)


def simple_random_sampling(df, n):
    return df.sample(n=n, random_state=42)

def systematic_sampling(df, n):
    k = len(df) // n
    indices = np.arange(0, len(df), step=k)
    return df.iloc[indices[:n]]

def stratified_sampling(df, n):
    return df.groupby('Class', group_keys=False).apply(lambda x: x.sample(int(np.rint(n*len(x)/len(df))), random_state=42))

def cluster_sampling(df, n_clusters=20, sample_cluster_num=5):
    km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    df_new = df.copy()
    feature_cols = df_new.columns.drop('Class')
    df_new['cluster'] = km.fit_predict(df_new[feature_cols])

    selected_clusters = np.random.choice(range(n_clusters), sample_cluster_num, replace=False)
    sample = df_new[df_new['cluster'].isin(selected_clusters)]
    return sample.drop('cluster', axis=1)

def bootstrap_sampling(df, n):
    return df.sample(n=n, replace=True, random_state=42)

samples = {}

samples['Simple Random'] = simple_random_sampling(train_df, sample_size)
samples['Systematic'] = systematic_sampling(train_df, sample_size)
samples['Stratified'] = stratified_sampling(train_df, sample_size)
samples['Cluster'] = cluster_sampling(train_df, n_clusters=20, sample_cluster_num=5)
samples['Bootstrap'] = bootstrap_sampling(train_df, sample_size)


models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'Decision Tree': DecisionTreeClassifier(random_state=42),
    'Random Forest': RandomForestClassifier(random_state=42),
    'SVM': SVC(random_state=42),
    'Gradient Boosting': GradientBoostingClassifier(random_state=42)
}

results = {}

print("Model Training and Evaluation")

for sample_name, sample_data in samples.items():
    if sample_data.empty:
        continue

    X_sample = sample_data.drop('Class', axis=1)
    y_sample = sample_data['Class']

    X_sample_scaled = scaler.transform(X_sample)

    results[sample_name] = {}

    for model_name, model in models.items():
        try:
            model.fit(X_sample_scaled, y_sample)
            y_pred = model.predict(X_test_scaled)
            acc = accuracy_score(y_test, y_pred)
            results[sample_name][model_name] = acc
        except Exception as e:
            results[sample_name][model_name] = "Error"

results_df = pd.DataFrame(results)
print("Model Training and Evaluation Complete!")
print("\n" + "="*80)
print("RESULTS SUMMARY")
print("="*80)
print(results_df)


for model_name in models.keys():
    best_technique = results_df.loc[model_name].idxmax()
    best_acc = results_df.loc[model_name].max()
    print(f"  {model_name}: {best_technique} ({best_acc:.4f})")

print("\nBest Model per Sampling Technique:")
for technique in results_df.columns:
    best_model = results_df[technique].idxmax()
    best_acc = results_df[technique].max()
    print(f"  {technique}: {best_model} ({best_acc:.4f})")

print("\n" + "="*80)
print("GENERATING VISUALIZATIONS")
print("="*80)

sns.set_style("whitegrid")

fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# Heatmap
ax1 = axes[0, 0]
sns.heatmap(results_df, annot=True, fmt='.4f', cmap='RdYlGn', cbar_kws={'label': 'Accuracy'}, ax=ax1, vmin=0.5, vmax=1.0)
ax1.set_title('Accuracy Matrix: Sampling Technique vs ML Model', fontsize=14, fontweight='bold')
ax1.set_ylabel('ML Model', fontsize=12)
ax1.set_xlabel('Sampling Technique', fontsize=12)

ax2 = axes[0, 1]
results_df.mean(axis=0).sort_values(ascending=False).plot(kind='bar', ax=ax2, color='steelblue', edgecolor='black')
ax2.set_title('Average Accuracy by Sampling Technique', fontsize=14, fontweight='bold')
ax2.set_ylabel('Average Accuracy', fontsize=12)
ax2.set_xlabel('Sampling Technique', fontsize=12)
ax2.set_ylim([0, 1])
ax2.axhline(y=0.8, color='r', linestyle='--', alpha=0.5, label='80% Threshold')
for i, v in enumerate(results_df.mean(axis=0).sort_values(ascending=False)):
    ax2.text(i, v + 0.02, f'{v:.4f}', ha='center', fontweight='bold')
ax2.legend()
plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45, ha='right')

ax3 = axes[1, 0]
results_df.mean(axis=1).sort_values(ascending=False).plot(kind='bar', ax=ax3, color='coral', edgecolor='black')
ax3.set_title('Average Accuracy by ML Model', fontsize=14, fontweight='bold')
ax3.set_ylabel('Average Accuracy', fontsize=12)
ax3.set_xlabel('ML Model', fontsize=12)
ax3.set_ylim([0, 1])
ax3.axhline(y=0.8, color='r', linestyle='--', alpha=0.5, label='80% Threshold')
for i, v in enumerate(results_df.mean(axis=1).sort_values(ascending=False)):
    ax3.text(i, v + 0.02, f'{v:.4f}', ha='center', fontweight='bold')
ax3.legend()
plt.setp(ax3.xaxis.get_majorticklabels(), rotation=45, ha='right')

ax4 = axes[1, 1]
results_df.T.plot(kind='line', ax=ax4, marker='o', linewidth=2, markersize=8)
ax4.set_title('Model Performance Across Sampling Techniques', fontsize=14, fontweight='bold')
ax4.set_ylabel('Accuracy', fontsize=12)
ax4.set_xlabel('Sampling Technique', fontsize=12)
ax4.set_ylim([0.45, 1.05])
ax4.grid(True, alpha=0.3)
ax4.legend(loc='lower left', fontsize=10)
plt.setp(ax4.xaxis.get_majorticklabels(), rotation=45, ha='right')

plt.tight_layout()
plt.savefig('sampling_vs_models_analysis.png', dpi=300, bbox_inches='tight')
print("✓ Saved: sampling_vs_models_analysis.png")
plt.close()

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

best_per_model = results_df.idxmax(axis=0)
best_acc_per_model = results_df.max(axis=0)

ax1 = axes[0]
colors = plt.cm.Set3(np.linspace(0, 1, len(best_per_model)))
ax1.barh(range(len(best_per_model)), best_acc_per_model.values, color=colors, edgecolor='black', linewidth=1.5)
ax1.set_yticks(range(len(best_per_model)))
ax1.set_yticklabels(best_per_model.index)
ax1.set_xlabel('Best Accuracy', fontsize=12)
ax1.set_title('Best Sampling Technique per Model', fontsize=14, fontweight='bold')
ax1.set_xlim([0, 1.05])
for i, (model, acc) in enumerate(zip(best_per_model.index, best_acc_per_model.values)):
    ax1.text(acc + 0.02, i, f'{acc:.4f}\n({best_per_model[model]})', va='center', fontweight='bold', fontsize=10)

best_per_technique = results_df.max(axis=1)
best_model_per_technique = results_df.idxmax(axis=1)

ax2 = axes[1]
colors = plt.cm.Pastel1(np.linspace(0, 1, len(best_per_technique)))
ax2.barh(range(len(best_per_technique)), best_per_technique.values, color=colors, edgecolor='black', linewidth=1.5)
ax2.set_yticks(range(len(best_per_technique)))
ax2.set_yticklabels(best_per_technique.index)
ax2.set_xlabel('Best Accuracy', fontsize=12)
ax2.set_title('Best Model per Sampling Technique', fontsize=14, fontweight='bold')
ax2.set_xlim([0, 1.05])
for i, (technique, acc) in enumerate(zip(best_per_technique.index, best_per_technique.values)):
    ax2.text(acc + 0.02, i, f'{acc:.4f}\n({best_model_per_technique[technique]})', va='center', fontweight='bold', fontsize=10)

plt.tight_layout()
plt.savefig('best_combinations.png', dpi=300, bbox_inches='tight')
print("✓ Saved: best_combinations.png")
plt.close()

fig, ax = plt.subplots(figsize=(14, 8))
techniques = results_df.columns
models_list = results_df.index
x = np.arange(len(techniques))
width = 0.15

for i, model in enumerate(models_list):
    offset = (i - 2) * width
    ax.bar(x + offset, results_df.loc[model], width, label=model, edgecolor='black', linewidth=0.5)

ax.set_xlabel('Sampling Technique', fontsize=12, fontweight='bold')
ax.set_ylabel('Accuracy', fontsize=12, fontweight='bold')
ax.set_title('Model Performance Comparison Across All Sampling Techniques', fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(techniques)
ax.set_ylim([0.45, 1.05])
ax.axhline(y=0.95, color='green', linestyle='--', alpha=0.5, label='95% Accuracy')
ax.legend(loc='lower left', fontsize=11, ncol=2)
ax.grid(True, axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('grouped_comparison.png', dpi=300, bbox_inches='tight')
print("✓ Saved: grouped_comparison.png")
plt.close()


