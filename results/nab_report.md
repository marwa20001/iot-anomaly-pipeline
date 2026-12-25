# NAB evaluation

Alerts in the first 15% of each series (probationary period) are ignored. Precision = share of alerts inside a labelled window; recall = share of windows with at least one alert.

## machine_temperature

Industrial machine temperature sensor; known failures. 22683 readings every 5 min; 4 labelled windows. Ingest: 22683 accepted of 22695 (0 bad values, 12 duplicate or out-of-order).

| Detector | Alerts | False positives | Windows found | Precision | Recall | F1 | Mean hours into window |
|---|---|---|---|---|---|---|---|
| rolling_zscore | 21 | 19 | 2/4 | 0.10 | 0.50 | 0.16 | 23.3 |
| ewma | 7 | 5 | 2/4 | 0.29 | 0.50 | 0.36 | 24.0 |
| isolation_forest | 13 | 11 | 2/4 | 0.15 | 0.50 | 0.24 | 33.7 |

![machine_temperature](machine_temperature.png)

## ambient_temperature

Office ambient temperature; known system failures. 7267 readings every 60 min; 2 labelled windows. Ingest: 7267 accepted of 7267 (0 bad values, 0 duplicate or out-of-order).

| Detector | Alerts | False positives | Windows found | Precision | Recall | F1 | Mean hours into window |
|---|---|---|---|---|---|---|---|
| rolling_zscore | 14 | 12 | 2/2 | 0.14 | 1.00 | 0.25 | 268.0 |
| ewma | 2 | 2 | 0/2 | 0.00 | 0.00 | 0.00 | - |
| isolation_forest | 26 | 19 | 1/2 | 0.27 | 0.50 | 0.35 | 50.0 |

![ambient_temperature](ambient_temperature.png)

## cpu_utilization

Cloud CPU utilisation; auto-scaling misconfiguration. 18050 readings every 5 min; 1 labelled windows. Ingest: 18050 accepted of 18050 (0 bad values, 0 duplicate or out-of-order).

| Detector | Alerts | False positives | Windows found | Precision | Recall | F1 | Mean hours into window |
|---|---|---|---|---|---|---|---|
| rolling_zscore | 16 | 16 | 0/1 | 0.00 | 0.00 | 0.00 | - |
| ewma | 15 | 15 | 0/1 | 0.00 | 0.00 | 0.00 | - |
| isolation_forest | 53 | 46 | 1/1 | 0.13 | 1.00 | 0.23 | 2.8 |

![cpu_utilization](cpu_utilization.png)

## nyc_taxi

NYC taxi passengers per 30 min; holidays and a blizzard. 10320 readings every 30 min; 5 labelled windows. Ingest: 10320 accepted of 10320 (0 bad values, 0 duplicate or out-of-order).

| Detector | Alerts | False positives | Windows found | Precision | Recall | F1 | Mean hours into window |
|---|---|---|---|---|---|---|---|
| rolling_zscore | 0 | 0 | 0/5 | 0.00 | 0.00 | 0.00 | - |
| ewma | 0 | 0 | 0/5 | 0.00 | 0.00 | 0.00 | - |
| isolation_forest | 80 | 75 | 3/5 | 0.06 | 0.60 | 0.11 | 34.7 |

![nyc_taxi](nyc_taxi.png)

## Averages over the four series

| Detector | Precision | Recall | F1 |
|---|---|---|---|
| rolling_zscore | 0.06 | 0.38 | 0.10 |
| ewma | 0.07 | 0.12 | 0.09 |
| isolation_forest | 0.15 | 0.65 | 0.23 |
