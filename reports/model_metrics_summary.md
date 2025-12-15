# Ringkasan Metrik Model Churn

Sumber label: `csv/churn_cleaned.csv` kolom `churn_label` (1 = churn, 0 = tidak).

Sumber prediksi: file `csv/churn_predictions*.csv` (kolom `churn_probability`, `churn_prediction`).

## Terbaik (berdasarkan ROC-AUC)

- Model: **churn_predictions_hgb.csv** | ROC-AUC: **0.9399** | PR-AUC: 0.8408 | F1(churn): 0.7281

## Terbaik (berdasarkan F1 kelas churn)

- Model: **churn_predictions_hgb.csv** | F1(churn): **0.7281** | Precision: 0.7975 | Recall: 0.6699

## Tabel Metrik (semua model)

| model_file                         |    n |   positive_rate |   accuracy |   balanced_accuracy |   precision_pos |   recall_pos |   f1_pos |   roc_auc |   pr_auc |   logloss |   brier |   tn |   fp |   fn |   tp |
|:-----------------------------------|-----:|----------------:|-----------:|--------------------:|----------------:|-------------:|---------:|----------:|---------:|----------:|--------:|-----:|-----:|-----:|-----:|
| churn_predictions.csv              | 7043 |          0.2654 |     0.7501 |              0.7684 |          0.5187 |       0.8074 |   0.6316 |    0.8481 |   0.6591 |    0.4882 |  0.1646 | 3774 | 1400 |  360 | 1509 |
| churn_predictions_cat.csv          | 7043 |          0.2654 |     0.8204 |              0.8395 |          0.6124 |       0.8801 |   0.7223 |    0.9203 |   0.8068 |    0.3191 |  0.101  | 4133 | 1041 |  224 | 1645 |
| churn_predictions_cat_tuned.csv    | 7043 |          0.2654 |     0.8134 |              0.7295 |          0.6846 |       0.5506 |   0.6103 |    0.8588 |   0.6908 |    0.4002 |  0.1294 | 4700 |  474 |  840 | 1029 |
| churn_predictions_et_tuned.csv     | 7043 |          0.2654 |     0.8032 |              0.7982 |          0.5981 |       0.7876 |   0.6799 |    0.8904 |   0.7355 |    0.4353 |  0.1435 | 4185 |  989 |  397 | 1472 |
| churn_predictions_hgb.csv          | 7043 |          0.2654 |     0.8672 |              0.8042 |          0.7975 |       0.6699 |   0.7281 |    0.9399 |   0.8408 |    0.2957 |  0.0926 | 4856 |  318 |  617 | 1252 |
| churn_predictions_hgb_tuned.csv    | 7043 |          0.2654 |     0.7894 |              0.7767 |          0.5799 |       0.7496 |   0.6539 |    0.8612 |   0.6917 |    0.4005 |  0.1293 | 4159 | 1015 |  468 | 1401 |
| churn_predictions_logreg_tuned.csv | 7043 |          0.2654 |     0.7727 |              0.766  |          0.5527 |       0.7517 |   0.637  |    0.8483 |   0.6581 |    0.488  |  0.1647 | 4037 | 1137 |  464 | 1405 |
| churn_predictions_rf_tuned.csv     | 7043 |          0.2654 |     0.8087 |              0.801  |          0.6083 |       0.7844 |   0.6852 |    0.8899 |   0.7369 |    0.4254 |  0.1393 | 4230 |  944 |  403 | 1466 |
| churn_predictions_xgb_tuned.csv    | 7043 |          0.2654 |     0.8073 |              0.7711 |          0.623  |       0.694  |   0.6565 |    0.8635 |   0.6973 |    0.3943 |  0.1274 | 4389 |  785 |  572 | 1297 |

