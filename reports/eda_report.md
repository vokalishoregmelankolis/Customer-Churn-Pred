# Telco Customer Churn - EDA

Rows: 7043, Columns: 22

## Visualizations

### target_distribution.png
![target_distribution.png](plots/target_distribution.png)

### numeric_distributions.png
![numeric_distributions.png](plots/numeric_distributions.png)

### correlation_heatmap.png
![correlation_heatmap.png](plots/correlation_heatmap.png)

### categorical_churn.png
![categorical_churn.png](plots/categorical_churn.png)

## Dtypes
|                  | dtype   |
|:-----------------|:--------|
| customerID       | object  |
| gender           | object  |
| SeniorCitizen    | int64   |
| Partner          | object  |
| Dependents       | object  |
| tenure           | int64   |
| PhoneService     | object  |
| MultipleLines    | object  |
| InternetService  | object  |
| OnlineSecurity   | object  |
| OnlineBackup     | object  |
| DeviceProtection | object  |
| TechSupport      | object  |
| StreamingTV      | object  |
| StreamingMovies  | object  |
| Contract         | object  |
| PaperlessBilling | object  |
| PaymentMethod    | object  |
| MonthlyCharges   | float64 |
| TotalCharges     | float64 |
| Churn            | object  |
| churn_label      | int64   |

## Missing Values
|                  |   missing_count |
|:-----------------|----------------:|
| customerID       |               0 |
| gender           |               0 |
| SeniorCitizen    |               0 |
| Partner          |               0 |
| Dependents       |               0 |
| tenure           |               0 |
| PhoneService     |               0 |
| MultipleLines    |               0 |
| InternetService  |               0 |
| OnlineSecurity   |               0 |
| OnlineBackup     |               0 |
| DeviceProtection |               0 |
| TechSupport      |               0 |
| StreamingTV      |               0 |
| StreamingMovies  |               0 |
| Contract         |               0 |
| PaperlessBilling |               0 |
| PaymentMethod    |               0 |
| MonthlyCharges   |               0 |
| TotalCharges     |               0 |
| Churn            |               0 |
| churn_label      |               0 |

## Target Distribution
|   Churn |   count |
|--------:|--------:|
|       0 |    5174 |
|       1 |    1869 |

Proportion:
|   Churn |   share |
|--------:|--------:|
|       0 | 0.73463 |
|       1 | 0.26537 |

## Numeric Summary
|                |   count |        mean |         std |   min |     25% |     50% |     75% |     max |
|:---------------|--------:|------------:|------------:|------:|--------:|--------:|--------:|--------:|
| SeniorCitizen  |    7043 |    0.162147 |    0.368612 |  0    |   0     |    0    |    0    |    1    |
| tenure         |    7043 |   32.3711   |   24.5595   |  0    |   9     |   29    |   55    |   72    |
| MonthlyCharges |    7043 |   64.7617   |   30.09     | 18.25 |  35.5   |   70.35 |   89.85 |  118.75 |
| TotalCharges   |    7043 | 2281.92     | 2265.27     | 18.8  | 402.225 | 1397.47 | 3786.6  | 8684.8  |
| churn_label    |    7043 |    0.26537  |    0.441561 |  0    |   0     |    0    |    1    |    1    |

## Categorical Top Categories (up to 5)

### customerID
| customerID   |   count |
|:-------------|--------:|
| 7590-VHVEG   |       1 |
| 5575-GNVDE   |       1 |
| 3668-QPYBK   |       1 |
| 7795-CFOCW   |       1 |
| 9237-HQITU   |       1 |

### gender
| gender   |   count |
|:---------|--------:|
| Male     |    3555 |
| Female   |    3488 |

### Partner
| Partner   |   count |
|:----------|--------:|
| No        |    3641 |
| Yes       |    3402 |

### Dependents
| Dependents   |   count |
|:-------------|--------:|
| No           |    4933 |
| Yes          |    2110 |

### PhoneService
| PhoneService   |   count |
|:---------------|--------:|
| Yes            |    6361 |
| No             |     682 |

### MultipleLines
| MultipleLines    |   count |
|:-----------------|--------:|
| No               |    3390 |
| Yes              |    2971 |
| No phone service |     682 |

### InternetService
| InternetService   |   count |
|:------------------|--------:|
| Fiber optic       |    3096 |
| DSL               |    2421 |
| No                |    1526 |

### OnlineSecurity
| OnlineSecurity      |   count |
|:--------------------|--------:|
| No                  |    3498 |
| Yes                 |    2019 |
| No internet service |    1526 |

### OnlineBackup
| OnlineBackup        |   count |
|:--------------------|--------:|
| No                  |    3088 |
| Yes                 |    2429 |
| No internet service |    1526 |

### DeviceProtection
| DeviceProtection    |   count |
|:--------------------|--------:|
| No                  |    3095 |
| Yes                 |    2422 |
| No internet service |    1526 |

### TechSupport
| TechSupport         |   count |
|:--------------------|--------:|
| No                  |    3473 |
| Yes                 |    2044 |
| No internet service |    1526 |

### StreamingTV
| StreamingTV         |   count |
|:--------------------|--------:|
| No                  |    2810 |
| Yes                 |    2707 |
| No internet service |    1526 |

### StreamingMovies
| StreamingMovies     |   count |
|:--------------------|--------:|
| No                  |    2785 |
| Yes                 |    2732 |
| No internet service |    1526 |

### Contract
| Contract       |   count |
|:---------------|--------:|
| Month-to-month |    3875 |
| Two year       |    1695 |
| One year       |    1473 |

### PaperlessBilling
| PaperlessBilling   |   count |
|:-------------------|--------:|
| Yes                |    4171 |
| No                 |    2872 |

### PaymentMethod
| PaymentMethod             |   count |
|:--------------------------|--------:|
| Electronic check          |    2365 |
| Mailed check              |    1612 |
| Bank transfer (automatic) |    1544 |
| Credit card (automatic)   |    1522 |

### Churn
| Churn   |   count |
|:--------|--------:|
| No      |    5174 |
| Yes     |    1869 |

## Correlation with Churn (numeric features)
| feature        |   pearson_corr_with_churn |
|:---------------|--------------------------:|
| tenure         |                 -0.352229 |
| TotalCharges   |                 -0.199037 |
| MonthlyCharges |                  0.193356 |
| SeniorCitizen  |                  0.150889 |