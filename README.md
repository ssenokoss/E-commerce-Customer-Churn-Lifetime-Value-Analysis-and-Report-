# E-commerce-Customer-Churn-Lifetime-Value-Analysis-and-Report-
Python course final project SBS Barcelona


This project answers two business questions: how much is each customer worth in the long run, and which customers are likely to stop buying? It was completed for the MSc Programming for Analytics course at SBS Business School.

## Project overview

- **Data:** 201,500 rows and 23 columns covering customer profile, purchases and engagement.
- **Cleaning:** standardised labels and number formats, replaced impossible values, and filled missing numeric values with medians. The 1,500 duplicate rows were flagged and kept, as the brief required.
- **Analysis:** 25 exploratory questions, with supporting plots.
- **Modelling:** one regression model and three classification models, using one-hot encoding and an 80/20 train/test split.
- **Dashboard:** Streamlit app with filters, KPI cards, exploratory plots and model results.

## Key findings

- The overall churn rate is **34.0%**, and the mean lifetime value is **€1,580**.
- Churn rises with time since the last purchase, from **6.5%** within 50 days to **70%** beyond 350 days.
- Gold and Platinum customers churn less than Free customers (about **27.5%** vs **36.2%**) and are worth more (about **€2,175** vs **€1,381**).
- Total spent has the strongest correlation with lifetime value (**0.71**).
- Region, device, category, payment method and email open rate showed little relationship with churn or value.

## Model results

| Model | Target | Main results |
|---|---|---|
| Linear regression | Lifetime value | R² 0.734, MAE €376, RMSE €478 |
| **Logistic regression** | Churn | Accuracy 0.766, ROC-AUC 0.824 |
| Decision tree | Churn | Accuracy 0.760 |
| Random forest | Churn | Accuracy 0.765, ROC-AUC 0.821 |

Logistic regression was the best churn model: it scored highest and is simpler than the random forest. Always predicting "active" would be about 66% accurate.

## Recommendations

- Contact customers before they have been inactive for long.
- Test easier entry to higher membership tiers.
- Raise order value with bundles and free-delivery thresholds.

## Limitations

- The findings are correlations and do not prove cause.
- Logistic regression finds 58% of churners at the default threshold.
- Duplicates can appear in both training and test sets, though the measured effect on scores was at most 0.003.

## Run the dashboard

pip install -r requirements.txt
streamlit run [your_dashboard_file].py
