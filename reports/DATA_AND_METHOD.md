# Data and evaluation

## Source

Aditya Desai's [100,000 UK Used Car Data Set](https://www.kaggle.com/datasets/adityadesai13/used-car-dataset-ford-and-mercedes) is a snapshot of scraped used-car listings. Kaggle identifies version 3 as CC0. The archive's CSV files are dated July 2020. Individual posting dates, vehicle condition, location within the UK, and transaction prices are unavailable.

The pipeline reads the nine standard cleaned brand files. The separate Focus and C-Class files, including their unclean versions, are omitted to avoid overlapping the standard Ford and Mercedes-Benz files. The [source download](https://www.kaggle.com/api/v1/datasets/download/adityadesai13/used-car-dataset-ford-and-mercedes) is pinned by SHA-256 in the training script. The raw archive stays out of Git.

## Cleaning and inputs

| Stage | Rows |
| --- | ---: |
| Nine cleaned source CSVs | 99,187 |
| Outside the supported domain or invalid | −554 |
| Repeated feature-and-price rows removed | −1,670 |
| Retained | 96,963 |

Supported rows have a model year from 2000 to 2020, a positive asking price, mileage from 0 to 250,000 miles, a positive 0.6–8.0 litre engine size, and a recognised gearbox and fuel. The engine-size filter limits the model's coverage of electric vehicles. Only make, model, year, gearbox, fuel, engine size and mileage enter the model. Tax, fuel economy and price-derived attributes do not enter the features. The source lacks stable listing or vehicle IDs, so identical observed fields are the available de-duplication key.

| Split | Listings | Configurations |
| --- | ---: | ---: |
| Training | 58,252 | 3,652 |
| Validation | 13,094 | 913 |
| Calibration | 8,777 | 609 |
| Final holdout | 16,840 | 914 |

A configuration is a combination of make, model, year, gearbox, fuel and engine size. All odometer readings and price records for a given configuration stay together. A grouped split prevents close variants of the same configuration from appearing in both training and evaluation. It is not a forward-in-time test.

## Comparison and browser export

The baseline predicts the training median for the same model, then uses the make or global median when the model is unavailable. Linear regression, Ridge, and Lasso use one-hot encoded categories and scaled numeric inputs. The gradient-boosted model uses native categorical splits, mileage, engine size and year. The validation MAE selected the boosted model before final holdout scoring.

The 80% target interval uses the absolute errors on the separate calibration split. The half width is the finite-sample 80% residual quantile, about £2,380. Coverage on the final holdout was 84.8% overall, 97.8% below £10,000, 89.4% from £10,000 through £20,000, and 60.7% above £20,000. The range is marginal and varies across segments. These figures describe this dataset and evaluation. The interval was not calibrated against today's market.

The browser offers configurations with at least five training listings. The odometer runs between the 5th and 95th percentiles for that configuration to limit extrapolation. Benchmark metrics cover the full held-out set. The linked comparison median uses the actual training prices for the selected configuration. The chart varies mileage while holding the remaining inputs fixed.

The export uses the pinned scikit-learn version's tree layout to build a browser-readable model. Tests compare JavaScript predictions with 324 Python-generated reference predictions sampled across all nine makes and all four splits. No vehicle details are sent to an inference server.
