# Used Car Price Lab

[![Dark green hatchback in a studio](docs/assets/car.jpg)](https://hazimali07.github.io/used-car-price-prediction/)

**[Open the live estimator](https://hazimali07.github.io/used-car-price-prediction/)** · [Evaluation metrics](reports/metrics.json) · [Dataset and methodology](reports/DATA_AND_METHOD.md)

What did a used car with a given specification and mileage typically list for in the UK? Choose a car, adjust its odometer, and compare the estimated asking price with the median for that exact configuration in the training data. The estimator runs in the browser.

The model uses **96,963 real historical listings from nine makes** in Aditya Desai's 2020 UK dataset. Prices are in GBP. The dataset records asking prices and lacks vehicle condition, sale outcomes, and current market conditions.

## Held-out results

| Measure | Result |
| --- | ---: |
| Listings held out | 16,840 |
| Gradient boosting mean absolute error | £1,414 |
| Model-specific median baseline mean absolute error | £4,250 |
| Reduction in mean absolute error | 66.7% |
| Holdout coverage of the range with an 80% target | 84.8% |

The headline error masks a substantial difference across price bands. For listings above £20,000, mean absolute error was **£2,745** and the range covered **60.7%** of observed prices. Open **Model evidence** in the demo to compare all price bands.

The model was selected on the validation split from linear regression, Ridge, Lasso, and gradient boosting. An independent calibration split set the width of the prediction range. All rows sharing a make, model, year, gearbox, fuel and engine size stayed in the same split. The final metrics describe generalisation across configurations in the historical dataset.

## Run and reproduce

Serve the demo locally from the repository folder.

```bash
python3 -m http.server 8000 --directory docs
```

Open [localhost](http://localhost:8000/). The site reads the committed model and runs inference locally. To rebuild the model and run the checks, use Python 3.12 or 3.13 and Node.js 22.

```bash
python3 -m pip install -r requirements.txt
python3 src/train.py --download
python3 -m pytest -q
node --test tests/browser-predict.test.mjs
```

The training script verifies the archive SHA-256, applies the documented filters, and exports the model, metrics and parity fixtures. The Node test checks 324 Python predictions against the browser implementation.

## Credits

Data by Aditya Desai, [100,000 UK Used Car Data Set](https://www.kaggle.com/datasets/adityadesai13/used-car-dataset-ford-and-mercedes), listed under CC0. The cover is an illustrative vehicle generated for this project with the built-in image generator. It does not depict an individual listing.

<details>
<summary>Cover generation prompt</summary>

Generate a polished high-end automotive editorial photograph in a wide 16:9 landscape crop, for the right pane of an interactive used-car price estimator. One photoreal dark British racing green modern compact five-door hatchback, recognizable generic European proportions with an anonymous badge-free grille, photographed in a low front three-quarter view pointing left, stopped on slightly reflective graphite concrete. A sculptural deep charcoal photography studio with one large smooth softbox reflection along the bonnet and flanks. Restrained soft mint highlights, warm off-white from the front, deep petrol darks, black tyres. Frame the entire vehicle visibly within the center 80%, leave 15% breathing room at both sides, slightly lower than center. Crisp intentional concrete horizon, elegantly restrained photographic treatment, dramatic car profile and realistic reflections. No text, no manufacturer badges, no licence plate lettering, no illustrations, no graphs, no people, no signs, no production marks.

</details>
