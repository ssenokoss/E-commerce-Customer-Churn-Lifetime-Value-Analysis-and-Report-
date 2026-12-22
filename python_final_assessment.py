import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import roc_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)

#4.1
df = pd.read_csv('/content/ecommerce_customers.csv')

print('shape', df.shape)
print('head', df.head())
print('tail', df.tail())
print('column names',df.columns.tolist())
print('data types', df.dtypes)
print('missing-value counts' , df.isna().sum())
print('number of duplicates',df.duplicated().sum())
print('descriptive statistics', df.describe().round())
print(df.info())

#4.2 Data Cleaning

#keep the original dataset
df_original = df.copy()

num_cols = ['age', 'tenure_months', 'total_orders', 'avg_order_value', 'total_spent',
            'num_returns', 'discount_used_pct', 'days_since_last_purchase',
            'num_support_tickets', 'avg_session_minutes', 'pages_per_session',
            'email_open_rate', 'num_late_payments', 'lifetime_value']
int_cols = ['age', 'tenure_months', 'total_orders', 'num_returns',
            'days_since_last_purchase', 'num_support_tickets', 'num_late_payments']
neg_cols = [c for c in num_cols if c != 'age']      #these can never be negative
categ_cols = ['gender', 'region', 'membership_type', 'device_type',
              'preferred_category', 'payment_method']

#1. Flag exact duplicates (keep every row, do not delete)
df['is_duplicate'] = df.duplicated(keep='first')

#2. Text inside numeric columns -> numbers / NaN
is_text = pd.to_numeric(df['avg_order_value'], errors='coerce').isna() & df['avg_order_value'].notna()
df['avg_order_value'] = df['avg_order_value'].astype(str).str.replace(r'[^\d.\-]', '', regex=True)
for c in num_cols:
    df[c] = pd.to_numeric(df[c], errors='coerce')     #anything left that is not a number -> NaN

#3. Impossible values changed to NaN
bad_age = (df['age'] < 18) | (df['age'] > 100)
df.loc[bad_age, 'age'] = np.nan

for c in neg_cols:
    n_neg = (df[c] < 0).sum()
    if n_neg > 0:
        print(f'   Negative values in {c}: {n_neg}')
    df.loc[df[c] < 0, c] = np.nan

df.loc[df['discount_used_pct'] > 100, 'discount_used_pct'] = np.nan
df.loc[df['email_open_rate'] > 1, 'email_open_rate'] = np.nan

#4. Standardise category labels
for c in categ_cols:
    n_before = df[c].nunique()
    s = df[c].astype('string').str.strip()
    s = s.mask(s.str.lower().isin(['unknown', '', 'nan', 'none', 'n/a']))   #placeholders -> missing
    key = s.str.lower()
    canon = s.groupby(key).agg(lambda x: x.value_counts().index[0])        #most common spelling wins
    df[c] = key.map(canon).fillna('Unknown')

#5. Impute remaining missing numeric values with the median
for c in num_cols:
    df[c] = df[c].fillna(df[c].median())
df[int_cols] = df[int_cols].round().astype(int)     #whole-number columns

#6. Validate cleaning
print('\n6. Validation')
print('Rows kept (same as original):', len(df) == len(df_original), '|', df.shape)
print('Total missing values:', df.isna().sum().sum())
print('Missing values in key columns:', df[num_cols + categ_cols + ['lifetime_value', 'is_churned']].isna().sum().sum())
print('Duplicate rows flagged (kept):', df['is_duplicate'].sum())
print('age outside 18-100:', (~df['age'].between(18, 100)).sum())
print('discount_used_pct outside 0-100:', (~df['discount_used_pct'].between(0, 100)).sum())
print('email_open_rate outside 0-1:', (~df['email_open_rate'].between(0, 1)).sum())
print('has_app not 0/1:', (~df['has_app'].isin([0, 1])).sum())
print('is_churned not 0/1:', (~df['is_churned'].isin([0, 1])).sum())
print('Negative values in numeric columns:', (df[neg_cols] < 0).sum().sum())
print('Non-numeric columns among num_cols:', [c for c in num_cols if not pd.api.types.is_numeric_dtype(df[c])])
for c in categ_cols:
    print(f'{c}: {sorted(df[c].unique())}')
print(df[num_cols].agg(['min', 'median', 'max']).T)

df.to_csv('ecommerce_customers_clean.csv', index=False)
print('\nSaved: ecommerce_customers_clean.csv')

#4.3 Exploratory Data Analysis

# Q1 What is the overall churn rate (%)?
churn_rate = df['is_churned'].mean() * 100
print(f'\nQ1. Overall churn rate: {churn_rate}%')

# Q2 What is the mean and median Customer Lifetime Value?
mean_ltv = df['lifetime_value'].mean()
median_ltv = df['lifetime_value'].median()
print(f'\nQ2. Mean lifetime value: €{mean_ltv:,}')
print(f'    Median lifetime value: €{median_ltv:,}')

# Q3 How does average Lifetime Value differ between churned and non-churned customers?
print('\nQ3. Lifetime value by churn status (0 = active, 1 = churned):')
print(df.groupby('is_churned')['lifetime_value'].agg(['mean', 'median', 'count']))

# Q4 What is the average age of customers? How many customers have missing or impossible ages before cleaning?
orig_age = pd.to_numeric(df_original['age'], errors='coerce')
n_missing_age = orig_age.isna().sum()
n_impossible_age = ((orig_age < 18) | (orig_age > 100)).sum()
print(f'\nQ4. Average age (after cleaning): {df['age'].mean()}')
print(f'    Missing ages before cleaning: {n_missing_age:,}')
print(f'    Impossible ages (<18 or >100) before cleaning: {n_impossible_age:,}')
print(f'    Total missing or impossible: {n_missing_age + n_impossible_age:,}')

# Q5 What is the gender distribution after cleaning?
print('\nQ5. Gender distribution after cleaning:')
print(df['gender'].value_counts())
print(df['gender'].value_counts(normalize=True) * 100)

# Q6 Which region has the highest number of customers?
print('\nQ6. Customers per region (highest first):')
print(df['region'].value_counts())

# Q7 Which region has the highest churn rate?
print('\nQ7. Churn rate by region (highest first):')
print(df.groupby('region')['is_churned'].mean().sort_values(ascending=False))

# Q8 Which region has the highest average Lifetime Value?
print('\nQ8. Mean lifetime value by region (highest first):')
print(df.groupby('region')['lifetime_value'].mean().sort_values(ascending=False))

# Q9 What is the most common membership type?
print('\nQ9. Membership type counts (most common first):')
print(df['membership_type'].value_counts())

# Q10 How does churn rate differ across membership types (Free / Silver / Gold / Platinum)?
print('\nQ10. Churn rate by membership type:')
print(df.groupby('membership_type')['is_churned'].mean().sort_values(ascending=False))

# Q11 How does average Lifetime Value differ across membership types?
print('\nQ11. Mean lifetime value by membership type:')
print(df.groupby('membership_type')['lifetime_value'].mean().sort_values(ascending=False))

# Q12 What is the average number of orders per customer?
print(f'\nQ12. Average number of orders per customer: {df['total_orders'].mean()}')

# Q13 What is the average order value after cleaning?
print(f'\nQ13. Average order value after cleaning: €{df['avg_order_value'].mean()}')

# Q14 How does average total spent differ between customers who have the app and those who do not?
print('\nQ14. Mean total spent by app usage (0 = no app, 1 = has app):')
print(df.groupby('has_app')['total_spent'].agg(['mean', 'median', 'count']))

# Q15 What is the relationship between tenure_months and Lifetime Value (correlation)?
corr_tenure_ltv = df['tenure_months'].corr(df['lifetime_value'])
print(f'\nQ15. Correlation tenure_months vs lifetime_value: {corr_tenure_ltv}')

# Q16 What is the relationship between days_since_last_purchase and churn rate?
print('\nQ16. Churn rate by days since last purchase (bins of 50 days):')
bins = pd.cut(df['days_since_last_purchase'], bins=range(0, 450, 50))
print(df.groupby(bins)['is_churned'].mean())
print(f'    Correlation with churn: {df['days_since_last_purchase'].corr(df['is_churned'])}')

# Q17 Do customers with more returns have a higher churn rate?
print('\nQ17. Churn rate by number of returns:')
print(df.groupby('num_returns')['is_churned'].agg(['mean', 'count']))
print(f'    Correlation with churn: {df['num_returns'].corr(df['is_churned'])}')

# Q18 Do customers with more late payments have a higher churn rate?
print('\nQ18. Churn rate by number of late payments:')
print(df.groupby('num_late_payments')['is_churned'].agg(['mean', 'count']))
print(f'    Correlation with churn: {df['num_late_payments'].corr(df['is_churned'])}')

# Q19 Which preferred category has the highest average Lifetime Value?
print('\nQ19. Mean lifetime value by preferred category (highest first):')
print(df.groupby('preferred_category')['lifetime_value'].mean().sort_values(ascending=False))

# Q20 Which preferred category has the highest churn rate?
print('\nQ20. Churn rate by preferred category (highest first):')
print(df.groupby('preferred_category')['is_churned'].mean().sort_values(ascending=False))

# Q21 What is the average email open rate for churned vs non-churned customers?
print('\nQ21. Mean email open rate by churn status (0 = active, 1 = churned):')
print(df.groupby('is_churned')['email_open_rate'].mean())

# Q22 Which payment method is most common among high-LTV customers (top 25% LTV)?
ltv_75 = df['lifetime_value'].quantile(0.75)
high_ltv = df[df['lifetime_value'] >= ltv_75]
print(f'\nQ22. Payment methods among high-LTV customers (LTV >= €{ltv_75:,}):')
print(high_ltv['payment_method'].value_counts())
print(high_ltv['payment_method'].value_counts(normalize=True) * 100)

# Q23 What is the correlation between total_orders and Lifetime Value?
print(f'\nQ23. Correlation total_orders vs lifetime_value: {df['total_orders'].corr(df['lifetime_value'])}')

# Q24 How does average session duration differ by device type?
print('\nQ24. Average session minutes by device type:')
print(df.groupby('device_type')['avg_session_minutes'].agg(['mean', 'median', 'count']))

# Q25 Which numeric features are most strongly correlated with Lifetime Value and with churn?
corr_cols = ['age', 'tenure_months', 'total_orders', 'avg_order_value', 'total_spent',
             'num_returns', 'discount_used_pct', 'days_since_last_purchase',
             'num_support_tickets', 'avg_session_minutes', 'pages_per_session',
             'email_open_rate', 'num_late_payments', 'has_app', 'lifetime_value', 'is_churned']
corr = df[corr_cols].corr()
print('\nQ25. Correlation with lifetime_value (strongest first):')
print(corr['lifetime_value'].drop(['lifetime_value', 'is_churned']).sort_values(key=abs, ascending=False))
print('\n     Correlation with is_churned (strongest first):')
print(corr['is_churned'].drop(['is_churned', 'lifetime_value']).sort_values(key=abs, ascending=False))

#4.4 Mandatory EDA Plots

sns.set_theme(style='darkgrid', rc={'grid.alpha': 0.3, 'axes.spines.top': False, 'axes.spines.right': False})
GREEN = '#52A736'
YELLOW = '#EDD455'

# 1. Histogram (+ KDE) of Customer Lifetime Value
plt.figure(figsize=(10, 7))
sns.histplot(df['lifetime_value'], bins=50, kde=True, color=GREEN)
plt.title('Distribution of Customer Lifetime Value')
plt.xlabel('Lifetime Value (€)')
plt.ylabel('Number of Customers')
plt.tight_layout()
plt.savefig('histogram.png', dpi=120)
plt.show()
plt.close()
print('Saved: histogram.png')

# 2. Boxplot of Lifetime Value by Churn status
plt.figure(figsize=(9, 7))
sns.boxplot(data=df, x='is_churned', y='lifetime_value', hue='is_churned', palette=[GREEN, YELLOW], width=0.8,  showfliers=False, legend=False)
plt.xticks([0, 1], ['Active (0)', 'Churned (1)'])
plt.title('Lifetime Value by Churn Status')
plt.xlabel('Churn Status')
plt.ylabel('Lifetime Value (€)')
plt.tight_layout()
plt.savefig('boxplot.png', dpi=120)
plt.show()
plt.close()
print('Saved: boxplot.png')


# 3. Horizontal bar chart of Churn Rate by Region
region_churn = df.groupby('region')['is_churned'].mean().sort_values() * 100
plt.figure(figsize=(10, 6))
ax = plt.gca()
ax.barh(region_churn.index, region_churn.values, color=GREEN, height=0.6)
for i, v in enumerate(region_churn.values):
    ax.text(v + 0.3, i, f'{v:.1f}%', va='center')
ax.set_xlim(0, region_churn.max() * 1.2)
plt.title('Churn Rate by Region')
plt.xlabel('Churn Rate (%)')
plt.ylabel('Region')
plt.tight_layout()
plt.savefig('bar_chart.png', dpi=120)
plt.show()
plt.close()
print('Saved: bar_chart.png')

# 4. Scatter plot of Total Orders vs Lifetime Value (random sample to avoid overplotting)
sample = df.sample(5000, random_state=33)
plt.figure(figsize=(10, 6))
plt.scatter(sample['total_orders'], sample['lifetime_value'], s=12, alpha=0.3, color=GREEN, edgecolor='none')
from matplotlib.ticker import MaxNLocator
plt.gca().xaxis.set_major_locator(MaxNLocator(integer=True))
plt.title('Total Orders vs Lifetime Value (random sample of 5,000 customers)')
plt.xlabel('Total Orders')
plt.ylabel('Lifetime Value (€)')
plt.tight_layout()
plt.savefig('scatter_plot.png', dpi=120)
plt.show()
plt.close()
print('Saved: scatter_plot.png')

# 5. Correlation heatmap of the main numeric features
heat_map_cns = ['age', 'tenure_months', 'total_orders', 'avg_order_value', 'total_spent',
             'num_returns', 'discount_used_pct', 'days_since_last_purchase',
             'num_support_tickets', 'avg_session_minutes', 'pages_per_session',
             'email_open_rate', 'num_late_payments', 'lifetime_value', 'is_churned']
plt.figure(figsize=(10, 8))
sns.heatmap(df[heat_map_cns].corr(), annot=True, fmt='.2f', cmap='Greens', vmin=-1, vmax=1,
            center=0, linewidths=0.5, cbar_kws={'label': 'Pearson correlation'})
plt.title('Heatmap of Correlation of Main Numeric Values')
plt.xlabel('Feature')
plt.ylabel('Feature')
plt.tight_layout()
plt.savefig('heat_map.png', dpi=120)
plt.show()
plt.close()
print('Saved: heat_map.png')

#4.5 Feature Preparation and Scaling
feature_cols = [
    'age',
    'tenure_months',
    'total_orders',
    'avg_order_value',
    'total_spent',
    'num_returns',
    'discount_used_pct',
    'days_since_last_purchase',
    'num_support_tickets',
    'avg_session_minutes',
    'pages_per_session',
    'email_open_rate',
    'num_late_payments',
    'has_app'
]

cat_cols = ['gender', 'region', 'membership_type',
            'device_type', 'preferred_category', 'payment_method']

# One-hot encoding
dummies = pd.get_dummies(df[cat_cols], prefix=cat_cols, drop_first=True, dtype=int)
df = pd.concat([df, dummies], axis=1)

feature_cols = feature_cols + list(dummies.columns)
print('Number of features after one-hot:', len(feature_cols))

# X and two targets
X = df[feature_cols]
y_reg = df['lifetime_value']   # continuous target for regression
y_clf = df['is_churned']       # binary target for classification

# Train/test split 80/20
X_train, X_test, y_reg_train, y_reg_test, y_clf_train, y_clf_test = train_test_split(
    X, y_reg, y_clf, test_size=0.2, random_state=33, stratify=y_clf
)

print('\nTrain shape:', X_train.shape)
print('Test shape:', X_test.shape)
print('Churn rate in train:', y_clf_train.mean())
print('Churn rate in test:', y_clf_test.mean())

# StandardScaler
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print('\nScaled train mean (should be ~0):', X_train_scaled.mean())
print('Scaled train std (should be ~1):', X_train_scaled.std())

#4.6 Four Predictive Models

#Linear Regression
lin_reg = LinearRegression()
lin_reg.fit(X_train_scaled, y_reg_train)
y_pred_lin = lin_reg.predict(X_test_scaled)

mae_lin  = mean_absolute_error(y_reg_test, y_pred_lin)
rmse_lin = np.sqrt(mean_squared_error(y_reg_test, y_pred_lin))
r2_lin   = r2_score(y_reg_test, y_pred_lin)

print(f'MAE  : €{mae_lin:,.0f}')
print(f'RMSE : €{rmse_lin:,.0f}')
print(f'R²   : {r2_lin:.3f}')

print('\nIntercept:', round(lin_reg.intercept_, 2))
print('Coefficients:')
for name, coef in zip(feature_cols, lin_reg.coef_):
    print(f'  {name:22s} {coef:8.2f}')

# Plot - Actual vs Predicted
plt.figure(figsize=(8, 5))
plt.scatter(y_reg_test, y_pred_lin, alpha=0.3, color=GREEN, s=15)
plt.plot([y_reg_test.min(), y_reg_test.max()],
         [y_reg_test.min(), y_reg_test.max()],
         'r--', lw=2)
plt.title('Linear Regression - Actual vs Predicted Lifetime Value')
plt.xlabel('Actual Lifetime Value (€)')
plt.ylabel('Predicted Lifetime Value (€)')
plt.tight_layout()
plt.savefig('model_linreg_actual_vs_pred.png', dpi=120)
plt.close()
print('Saved: model_linreg_actual_vs_pred.png')

#Logic regression model
log_reg = LogisticRegression(max_iter=1000, random_state=33)
log_reg.fit(X_train_scaled, y_clf_train)

y_pred_log  = log_reg.predict(X_test_scaled)
y_proba_log = log_reg.predict_proba(X_test_scaled)[:, 1]

acc_log = accuracy_score(y_clf_test, y_pred_log)
auc_log = roc_auc_score(y_clf_test, y_proba_log)

print(f'Accuracy : {acc_log:.3f}')
print(f'ROC-AUC  : {auc_log:.3f}')
print('\nClassification Report:')
print(classification_report(y_clf_test, y_pred_log,
                            target_names=['Active', 'Churned']))

#Decision tree model
dtree = DecisionTreeClassifier(
    max_depth=8,
    min_samples_leaf=300,
    random_state=33
)

dtree.fit(X_train, y_clf_train)

y_pred_dt = dtree.predict(X_test)
acc_dt = accuracy_score(y_clf_test, y_pred_dt)

print(f'Accuracy : {acc_dt:.3f}')

imp_dt = pd.Series(dtree.feature_importances_, index=feature_cols)
imp_dt = imp_dt.sort_values(ascending=False)
print('\nFeature Importances:')
print(imp_dt.round(3))

#Random forest model
rf = RandomForestClassifier(
    n_estimators=100,
    max_depth=15,
    min_samples_leaf=25,
    random_state=33,
    n_jobs=-1
)
rf.fit(X_train, y_clf_train)

y_pred_rf  = rf.predict(X_test)
y_proba_rf = rf.predict_proba(X_test)[:, 1]

acc_rf = accuracy_score(y_clf_test, y_pred_rf)
auc_rf = roc_auc_score(y_clf_test, y_proba_rf)

print(f'Accuracy : {acc_rf:.3f}')
print(f'ROC-AUC  : {auc_rf:.3f}')

imp_rf = pd.Series(rf.feature_importances_, index=feature_cols)
imp_rf = imp_rf.sort_values(ascending=False)

#Four Mandatory Model Plots

#Linear Regression – Actual vs Predicted Lifetime Value scatter plot
plt.figure(figsize=(10, 7))
plt.scatter(y_reg_test, y_pred_lin, alpha=0.3, color=GREEN, s=15)
plt.plot([y_reg_test.min(), y_reg_test.max()],
         [y_reg_test.min(), y_reg_test.max()],
         'r--', lw=2)
plt.title('Linear Regression - Actual vs Predicted Lifetime Value')
plt.xlabel('Actual Lifetime Value (€)')
plt.ylabel('Predicted Lifetime Value (€)')
plt.tight_layout()
plt.savefig('model_linreg_actual_vs_pred.png', dpi=120)
plt.close()
print('Saved: model_linreg_actual_vs_pred.png')

#Logistic Regression – ROC curve

fpr, tpr, _ = roc_curve(y_clf_test, y_proba_log)
plt.figure(figsize=(9, 7))
plt.plot(fpr, tpr, color=GREEN, lw=2, label=f'Logistic Regression (AUC = {auc_log:.3f})')
plt.plot([0, 1], [0, 1], 'r--', lw=2, label='Random guess')
plt.title('Logistic Regression - ROC Curve')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.legend(loc='lower right')
plt.tight_layout()
plt.savefig('model_logreg_roc.png', dpi=120)
plt.close()
print('Saved: model_logreg_roc.png')

#Decision Tree – Feature Importance horizontal bar chart

plt.figure(figsize=(10, 6))
imp_dt.head(10).sort_values().plot(kind='barh', color=GREEN)
plt.title('Decision Tree - Top Feature Importances')
plt.xlabel('Importance')
plt.ylabel('Feature')
plt.tight_layout()
plt.savefig('model_dtree_importance.png', dpi=120)
plt.close()
print('Saved: model_dtree_importance.png')

# Random Forest - Confusion matrix
plt.figure(figsize=(8, 7))
cm = confusion_matrix(y_clf_test, y_pred_rf)
sns.heatmap(cm, annot=True, fmt='d', cmap='Greens',
            xticklabels=['Active', 'Churned'],
            yticklabels=['Active', 'Churned'])
plt.title('Random Forest - Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.tight_layout()
plt.savefig('model_rf_confusion.png', dpi=120)
plt.close()
print('Saved: model_rf_confusion.png')

#pre_dashboard fixing area
#remove '#' below when first running the code
#!pip install -q streamlit pyngrok

GREEN = '#52A736'
sns.set_style('darkgrid')
plt.rcParams['figure.figsize'] = (9, 5)

#4.8 Streamlit Dashboard
try:
    import streamlit as st

    st.set_page_config(
        page_title='E-commerce Churn and Lifetime Dashboard',
        layout='wide',
        page_icon='ಠ_ಠ'
    )

    # Header
    st.markdown(
        f'<h1 style=\'color:{GREEN};\'>E-commerce Customer Churn & Lifetime Value Dashboard</h1>',
        unsafe_allow_html=True
    )
    st.caption('Programming for Analytics · Final Assessment · Filters update the KPIs, answers and EDA plots')

    # A. Filters
    st.sidebar.header('Filters')
    selected_regions = st.sidebar.multiselect(
        'Region',
        options=sorted(df['region'].unique()),
        default=list(df['region'].unique())
    )
    selected_members = st.sidebar.multiselect(
        'Membership Type',
        options=sorted(df['membership_type'].unique()),
        default=list(df['membership_type'].unique())
    )
    selected_devices = st.sidebar.multiselect(
        'Device Type',
        options=sorted(df['device_type'].unique()),
        default=list(df['device_type'].unique())
    )
    selected_categories = st.sidebar.multiselect(
        'Preferred Category',
        options=sorted(df['preferred_category'].unique()),
        default=list(df['preferred_category'].unique())
    )

    filtered = df[
        df['region'].isin(selected_regions) &
        df['membership_type'].isin(selected_members) &
        df['device_type'].isin(selected_devices) &
        df['preferred_category'].isin(selected_categories)
    ]

    if len(filtered) < 50:
        st.warning('Fewer than 50 customers match the current filters. Please widen them.')
        st.stop()

    # B. KPI cards
    churn_pct = filtered['is_churned'].mean() * 100
    avg_ltv = filtered['lifetime_value'].mean()
    med_ltv = filtered['lifetime_value'].median()

    k1, k2, k3, k4 = st.columns(4)
    k1.metric('Total Customers', f'{len(filtered):,}')
    k2.metric('Churn Rate (Q1)', f'{churn_pct:.1f}%')
    k3.metric('Average LTV (Q2)', f'€{avg_ltv:,.0f}')
    k4.metric('Median LTV (Q2)', f'€{med_ltv:,.0f}')

    st.divider()

    # C. EDA answers
    ltv_by_churn = filtered.groupby('is_churned')['lifetime_value'].mean()
    region_n = filtered['region'].value_counts()
    region_churn_f = filtered.groupby('region')['is_churned'].mean()
    region_ltv = filtered.groupby('region')['lifetime_value'].mean()
    member_churn = filtered.groupby('membership_type')['is_churned'].mean()
    member_ltv = filtered.groupby('membership_type')['lifetime_value'].mean()
    cat_ltv = filtered.groupby('preferred_category')['lifetime_value'].mean()
    cat_churn = filtered.groupby('preferred_category')['is_churned'].mean()
    spent_app = filtered.groupby('has_app')['total_spent'].mean()
    top_ltv = filtered[filtered['lifetime_value'] >= filtered['lifetime_value'].quantile(0.75)]
    corr_f = filtered[corr_cols].corr()
    corr_ltv = corr_f['lifetime_value'].drop(['lifetime_value', 'is_churned'])
    corr_chn = corr_f['is_churned'].drop(['is_churned', 'lifetime_value'])

    st.subheader('Answers to the Key EDA Questions')
    with st.expander('Click to see the full answers table', expanded=True):
        st.markdown(f'''
| # | Question | Answer |
|---|----------|--------|
| 1 | Overall churn rate | **{filtered['is_churned'].mean()*100:.1f}%** |
| 2 | Mean / Median lifetime value | **€{filtered['lifetime_value'].mean():,.0f}** / **€{filtered['lifetime_value'].median():,.0f}** |
| 3 | Mean LTV – Active vs Churned | **€{ltv_by_churn.get(0, float('nan')):,.0f}** vs **€{ltv_by_churn.get(1, float('nan')):,.0f}** |
| 4 | Average age (after cleaning) / Missing + impossible ages before cleaning | **{filtered['age'].mean():.1f}** / **{n_missing_age:,}** missing + **{n_impossible_age:,}** impossible = **{n_missing_age + n_impossible_age:,}** |
| 5 | Most common gender | **{filtered['gender'].value_counts().idxmax()}** ({filtered['gender'].value_counts(normalize=True).max()*100:.1f}%) |
| 6 | Region with most customers | **{region_n.idxmax()}** ({region_n.max():,}) |
| 7 | Region with highest churn rate | **{region_churn_f.idxmax()}** ({region_churn_f.max()*100:.1f}%) |
| 8 | Region with highest average LTV | **{region_ltv.idxmax()}** (€{region_ltv.max():,.0f}) |
| 9 | Most common membership type | **{filtered['membership_type'].value_counts().idxmax()}** |
| 10 | Churn rate – highest vs lowest membership | **{member_churn.idxmax()}** ({member_churn.max()*100:.1f}%) vs **{member_churn.idxmin()}** ({member_churn.min()*100:.1f}%) |
| 11 | Membership with highest average LTV | **{member_ltv.idxmax()}** (€{member_ltv.max():,.0f}) |
| 12 | Average orders per customer | **{filtered['total_orders'].mean():.2f}** |
| 13 | Average order value | **€{filtered['avg_order_value'].mean():,.2f}** |
| 14 | Mean total spent – No app vs App | **€{spent_app.get(0, float('nan')):,.0f}** vs **€{spent_app.get(1, float('nan')):,.0f}** |
| 15 | Correlation tenure vs LTV | **{filtered['tenure_months'].corr(filtered['lifetime_value']):.2f}** |
| 16 | Correlation days since last purchase vs churn | **{filtered['days_since_last_purchase'].corr(filtered['is_churned']):.2f}** |
| 17 | Correlation returns vs churn | **{filtered['num_returns'].corr(filtered['is_churned']):.2f}** |
| 18 | Correlation late payments vs churn | **{filtered['num_late_payments'].corr(filtered['is_churned']):.2f}** |
| 19 | Category with highest average LTV | **{cat_ltv.idxmax()}** (€{cat_ltv.max():,.0f}) |
| 20 | Category with highest churn rate | **{cat_churn.idxmax()}** ({cat_churn.max()*100:.1f}%) |
| 21 | Mean email open rate – Active vs Churned | **{filtered.loc[filtered.is_churned==0,'email_open_rate'].mean():.3f}** vs **{filtered.loc[filtered.is_churned==1,'email_open_rate'].mean():.3f}** |
| 22 | Most common payment method (top 25% LTV) | **{top_ltv['payment_method'].value_counts().idxmax()}** |
| 23 | Correlation total orders vs LTV | **{filtered['total_orders'].corr(filtered['lifetime_value']):.2f}** |
| 24 | Avg session minutes by device | **{', '.join(f'{k} {v:.1f}' for k, v in filtered.groupby('device_type')['avg_session_minutes'].mean().items())}** |
| 25 | Strongest correlate of LTV / of churn | **{corr_ltv.abs().idxmax()}** ({corr_ltv[corr_ltv.abs().idxmax()]:+.2f}) / **{corr_chn.abs().idxmax()}** ({corr_chn[corr_chn.abs().idxmax()]:+.2f}) |
''')

    with st.expander('Supporting tables (Q10, Q16, Q17, Q18, Q25)'):
        st.write('**Q10 – Churn rate and mean LTV by membership type**')
        st.dataframe(filtered.groupby('membership_type').agg(
            customers=('is_churned', 'size'),
            churn_rate=('is_churned', 'mean'),
            mean_ltv=('lifetime_value', 'mean')))
        st.write('**Q16 – Churn rate by days since last purchase (50-day bins)**')
        st.dataframe(filtered.groupby(pd.cut(filtered['days_since_last_purchase'],
                                             bins=range(0, 450, 50)))['is_churned'].mean().rename('churn_rate'))
        st.write('**Q17 – Churn rate by number of returns**')
        st.dataframe(filtered.groupby('num_returns')['is_churned'].agg(['mean', 'count']))
        st.write('**Q18 – Churn rate by number of late payments**')
        st.dataframe(filtered.groupby('num_late_payments')['is_churned'].agg(['mean', 'count']))
        st.write('**Q25 – Correlation with lifetime value and churn**')
        st.dataframe(pd.DataFrame({'with_ltv': corr_ltv, 'with_churn': corr_chn})
                     .sort_values('with_ltv', key=abs, ascending=False))

    st.divider()

    # D. EDA charts
    st.subheader('EDA Visualisations')
    col1, col2 = st.columns(2)

    with col1:
        # 1. Histogram
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.histplot(filtered['lifetime_value'], bins=50, kde=True, color=GREEN, ax=ax)
        ax.set_title('Distribution of Customer Lifetime Value')
        ax.set_xlabel('Lifetime Value (€)')
        ax.set_ylabel('Number of Customers')
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        # 3. Horizontal bar chart
        fig, ax = plt.subplots(figsize=(8, 5))
        rc = (region_churn_f * 100).sort_values()
        ax.barh(rc.index, rc.values, color=GREEN, height=0.6)
        for i, v in enumerate(rc.values):
            ax.text(v + 0.3, i, f'{v:.1f}%', va='center')
        ax.set_xlim(0, max(rc.max() * 1.2, 1))
        ax.set_title('Churn Rate by Region')
        ax.set_xlabel('Churn Rate (%)')
        ax.set_ylabel('Region')
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with col2:
        # 2. Boxplot
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.boxplot(data=filtered, x='is_churned', y='lifetime_value', order=[0, 1],
                    hue='is_churned', palette={0: GREEN, 1: YELLOW}, width=0.5,
                    legend=False, fliersize=2, ax=ax)
        ax.set_ylim(0, filtered['lifetime_value'].quantile(0.99))
        ax.set_xticks([0, 1])
        ax.set_xticklabels(['Active (0)', 'Churned (1)'])
        ax.set_title('Lifetime Value by Churn Status (y-axis capped at 99th percentile)')
        ax.set_xlabel('Churn Status')
        ax.set_ylabel('Lifetime Value (€)')
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

   # 4. Scatter plot
        fig, ax = plt.subplots(figsize=(8, 5))
        sample_f = filtered.sample(min(5000, len(filtered)), random_state=33)
        ax.scatter(sample_f['total_orders'], sample_f['lifetime_value'],
                   s=12, alpha=0.3, color=GREEN, edgecolor='none')
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_title('Total Orders vs Lifetime Value (random sample of up to 5,000 customers)')
        ax.set_xlabel('Total Orders')
        ax.set_ylabel('Lifetime Value (€)')
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    # 5. Correlation heatmap
    fig, ax = plt.subplots(figsize=(12, 7))
    sns.heatmap(filtered[heat_map_cns].corr(), annot=True, fmt='.2f', cmap='Greens',
                vmin=-1, vmax=1, center=0, linewidths=0.5, annot_kws={'size': 8},
                cbar_kws={'label': 'Pearson correlation'}, ax=ax)
    ax.set_title('Correlation Heatmap of Main Numeric Features')
    ax.set_xlabel('Feature')
    ax.set_ylabel('Feature')
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.divider()

    # E. Model performance
    st.subheader('Model Performance Summary')
    st.caption('Metrics on the 20% hold-out test set. Models are trained on the full cleaned data, so the sidebar filters do not change them.')
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.markdown('**Linear Regression** (LTV)')
        st.metric('R²', f'{r2_lin:.3f}')
        st.metric('MAE', f'€{mae_lin:,.0f}')
        st.metric('RMSE', f'€{rmse_lin:,.0f}')
    with m2:
        st.markdown('**Logistic Regression** (churn)')
        st.metric('Accuracy', f'{acc_log:.3f}')
        st.metric('ROC-AUC', f'{auc_log:.3f}')
    with m3:
        st.markdown('**Decision Tree** (churn)')
        st.metric('Accuracy', f'{acc_dt:.3f}')
    with m4:
        st.markdown('**Random Forest** (churn)')
        st.metric('Accuracy', f'{acc_rf:.3f}')
        st.metric('ROC-AUC', f'{auc_rf:.3f}')

    summary = pd.DataFrame([
        ('Linear Regression', 'lifetime_value', r2_lin, mae_lin, rmse_lin, np.nan, np.nan),
        ('Logistic Regression', 'is_churned', np.nan, np.nan, np.nan, acc_log, auc_log),
        ('Decision Tree', 'is_churned', np.nan, np.nan, np.nan, acc_dt, np.nan),
        ('Random Forest', 'is_churned', np.nan, np.nan, np.nan, acc_rf, auc_rf),
    ], columns=['Model', 'Target', 'R²', 'MAE (€)', 'RMSE (€)', 'Accuracy', 'ROC-AUC'])
    with st.expander('Side-by-side metrics table', expanded=True):
        st.dataframe(summary.style.format({'R²': '{:.3f}', 'MAE (€)': '{:,.0f}', 'RMSE (€)': '{:,.0f}',
                                           'Accuracy': '{:.3f}', 'ROC-AUC': '{:.3f}'}, na_rep='–'),
                     hide_index=True)

    st.divider()

    # F. Model plots
    st.subheader('Model Plots')
    p1, p2 = st.columns(2)

    with p1:
        # Linear Regression
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.scatter(y_reg_test, y_pred_lin, alpha=0.3, color=GREEN, s=15)
        ax.plot([y_reg_test.min(), y_reg_test.max()],
                [y_reg_test.min(), y_reg_test.max()], 'r--', lw=2)
        ax.set_title('Linear Regression - Actual vs Predicted Lifetime Value')
        ax.set_xlabel('Actual Lifetime Value (€)')
        ax.set_ylabel('Predicted Lifetime Value (€)')
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        # Decision Tree
        fig, ax = plt.subplots(figsize=(8, 5))
        imp_dt.head(10).sort_values().plot(kind='barh', color=GREEN, ax=ax)
        ax.set_title('Decision Tree - Top Feature Importances')
        ax.set_xlabel('Importance')
        ax.set_ylabel('Feature')
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with p2:
        # Logistic Regression
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(fpr, tpr, color=GREEN, lw=2, label=f'Logistic Regression (AUC = {auc_log:.3f})')
        ax.plot([0, 1], [0, 1], 'r--', lw=2, label='Random guess')
        ax.set_title('Logistic Regression - ROC Curve')
        ax.set_xlabel('False Positive Rate')
        ax.set_ylabel('True Positive Rate')
        ax.legend(loc='lower right')
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        # Random Forest
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Greens',
                    xticklabels=['Active', 'Churned'],
                    yticklabels=['Active', 'Churned'], ax=ax)
        ax.set_title('Random Forest - Confusion Matrix')
        ax.set_xlabel('Predicted')
        ax.set_ylabel('Actual')
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    st.success('All filters update the KPIs, answers table and EDA plots in real time.')

except ImportError:
    print('Streamlit is not installed.')
    print('Install it with:  pip install streamlit')

from pyngrok import ngrok
import subprocess, time

#(remove # when first running the code)
#ngrok.set_auth_token("...")
ngrok.kill()  # close any old tunnels

time.sleep(15)
print(ngrok.connect(8501).public_url)
