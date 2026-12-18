# House Price Prediction — Project Explanation

**Author:** Purnank Gupta  
**Dataset:** Ames Housing Dataset  
**Project type:** Kaggle machine-learning competition  
**Model:** Random Forest Regressor  
**Evaluation metric:** RMSLE (Root Mean Squared Logarithmic Error)

---

## 1. Project overview

I built this project around the **Ames Housing Kaggle competition**. The objective is to predict the sale price of residential properties using the features supplied in the competition dataset.

This is important context: the project began as a **competition-based machine-learning problem**, not as a complete real-estate valuation product. The dataset provides a fixed collection of historical property records and a defined prediction target, `SalePrice`. My model learns patterns from those records and is evaluated using RMSLE.

The project has two connected parts:

1. **Competition model:** uses the prepared feature set to learn from the Ames Housing training data and generate predictions.
2. **Streamlit application:** provides a simpler interface where a user can enter a small number of property details and receive a predicted price.

The model and the application are working, but the application’s input pipeline still needs improvement. This distinction is one of the most important findings from the project.

## 2. Understanding the competition data

The report records the following dataset structure:

| Item | Details |
|---|---:|
| Training records | 1,460 |
| Kaggle test records | 1,459 |
| Prediction target | `SalePrice` |
| Model input features | 310 |
| Algorithm | Random Forest Regressor |
| Evaluation metric | RMSLE |

The 310 model features are not simply 310 original columns. They include:

- Numerical variables from the dataset.
- Categorical variables transformed through one-hot encoding.
- Additional engineered features created during preparation.

### Feature engineering

I created additional variables to represent property characteristics more usefully:

- `TotalSF`
- `HouseAge`
- `TotalBathrooms`
- `TotalPorchSF`
- `TotalBsmtBaths`
- `RemodAge`

Two feature calculations were checked against all 1,460 training records:

```text
TotalSF = TotalBsmtSF + 1stFlrSF + 2ndFlrSF
HouseAge = YrSold - YearBuilt
```

Both calculations matched all training records in the project report.

### What does the competition-based nature mean?

The model is trained around the columns and preprocessing structure of the Ames Housing competition. It expects a complete, consistently prepared feature row in the same format used during training.

A real user, however, does not normally know or enter every one of those 310 values. This creates a gap between a competition-ready dataset and a simple public-facing application.

## 3. The 310-feature model versus the 6-input application

This is the central technical issue I identified.

The Random Forest model was built with **310 input features**, while the Streamlit application currently asks the user for only these six:

1. `OverallQual`
2. `GrLivArea`
3. `BedroomAbvGr`
4. `FullBath`
5. `GarageCars`
6. `YearBuilt`

The application therefore does not receive all the information used by the competition model. The remaining **304 features are filled using median defaults**.

| Area | Competition model | Streamlit application |
|---|---|---|
| Inputs | 310 prepared features | 6 user-entered values |
| Source of values | Prepared competition dataset | User input plus default values |
| Purpose | Competition prediction | Simple user-facing prediction |
| Main concern | Requires a consistent full feature row | Defaults may not describe the same house as the six entered values |

### Why is this a problem?

A house is described by related characteristics. These values should make sense together.

For example, a user may enter a particular living area, but the application may fill `TotalSF`, basement area, or floor-area fields using independent median defaults. Those defaults may not agree with the living area the user entered.

This can produce an internally inconsistent property profile. The model still receives 310 columns, but the row may not represent a realistic house.

**My interpretation:** the competition model is not automatically wrong because the app asks for only six values. The issue is that the application must construct the other 304 features in a consistent way before sending the row to the model.

## 4. Model performance

The project report records these RMSLE results:

| Evaluation | RMSLE | What it represents |
|---|---:|---|
| Kaggle competition score | **0.14398** | Previously recorded competition result |
| 80/20 holdout evaluation | **0.15213** | Fresh Random Forest evaluation with 300 estimators and `random_state=42` |
| Earlier validation | 0.15386 | Previously reported validation result |
| 50 training-row sample | 0.05323 | In-sample training evaluation |
| 10 training-row sample | 0.05352 | In-sample training evaluation |

The Kaggle score and holdout score should not be treated as identical measurements. The holdout result is a more useful estimate of performance on a random unseen split. The two small training-row scores are in-sample checks and are optimistic; they are not evidence of unseen-data performance.

The report also notes that the 0.15213 holdout score came from a newly trained evaluation model, not necessarily the exact model saved for the application.

## 5. Feature importance: what the model learned to rely on

The Random Forest feature-importance results show that two features dominate the model's reported importance:

| Feature | Reported importance |
|---|---:|
| `TotalSF` | 42.8318% |
| `OverallQual` | 34.0998% |
| `2ndFlrSF` | 2.5851% |
| `YearBuilt` | 1.5339% |
| `BsmtFinSF1` | 1.2324% |
| `LotArea` | 1.1290% |
| `GrLivArea` | 1.1111% |
| `HouseAge` | 1.0367% |
| `GarageArea` | 0.8200% |
| `BsmtQual_Ex` | 0.7231% |

`TotalSF` and `OverallQual` together account for approximately **76.93%** of the reported feature importance.

This tells me which variables the trained Random Forest relies on most within this model. It does **not** prove that these variables independently cause a house's price to increase. Feature importance is a model-based measure, not a causal explanation.

## 6. Problems identified

| Problem | Why it matters | Priority in the report |
|---|---|---|
| The app collects only 6 of the model's 310 inputs | The model needs a complete feature row | High |
| The other 304 values use medians | Independent defaults can create unrealistic house profiles | High |
| Related features can become inconsistent | Changing one area value may leave related area fields unchanged | High |
| Preprocessing must match | Training and prediction need the same transformations and column order | High |
| Validation methodology needs auditing | Preprocessing before the train/validation split can introduce data leakage | High |
| Random Forest may not capture every complex relationship as effectively as boosting models | Other algorithms should be evaluated | Medium |
| A single prediction does not communicate uncertainty | Users may interpret an estimate as an exact value | Medium |

The report identifies possible leakage as something to audit; it does not establish that leakage definitely occurred.

## 7. Proposed solutions and next steps

I do not recommend discarding the existing competition model and rebuilding everything immediately. The project already has a working baseline. The next phase should improve the reliability of the full pipeline.

### 7.1 Preserve the 310-feature competition model

Keep the competition model intact initially. The 310 features contain information used during training, and removing them only to make the application form shorter could weaken the model.

### 7.2 Build one consistent preprocessing pipeline

Use the same steps during training and prediction:

- Missing-value handling.
- Categorical encoding.
- Feature engineering.
- Feature-column alignment and ordering.

The application should use the same transformations as the training pipeline rather than independently constructing a loosely matched row.

### 7.3 Improve the Streamlit form

Instead of asking for only six details, the proposed direction is to collect approximately **15–25 meaningful property details**. These could cover:

- Overall quality and condition.
- Living area and other relevant area details.
- Neighborhood.
- Basement.
- Garage.
- Construction year.

The remaining model features should then be generated or defaulted through a consistent, documented process. The exact input design still needs to be implemented and tested.

### 7.4 Compare models fairly

The report proposes comparing the current Random Forest with:

- XGBoost.
- HistGradientBoosting.
- CatBoost (optional).

All models should use the same validation split and RMSLE calculation so the comparison is meaningful. No claim is made that these alternatives will definitely perform better; their performance must be measured.

### 7.5 Strengthen validation

Establish a reproducible **5-fold cross-validation** baseline. Preprocessing should be fitted inside each training fold to avoid information from the validation fold influencing the training transformations.

### 7.6 Communicate prediction uncertainty

The application currently presents a single estimated price. A reasonable uncertainty range could be added only after it has been properly calibrated and evaluated.

## 8. Current limitations

The current project is a useful baseline, but it has limitations that should be clear to anyone reviewing it.

1. **Competition dataset scope:** the model is based on the Ames Housing competition data. Its results should not automatically be generalized to every city, country, housing market, or time period.
2. **Small dataset:** the report contains 1,460 training records. This is a limited dataset for representing the full variety of real-world properties.
3. **Application input mismatch:** the model expects 310 features, while the app directly collects only six and fills the other 304 with medians.
4. **Potentially inconsistent defaults:** median-filled values can conflict with the property details entered by the user.
5. **Validation is not complete:** the report records an 80/20 holdout result, but 5-fold cross-validation has not yet been completed.
6. **No completed model comparison:** Random Forest has been built, but the proposed comparison with boosting algorithms has not yet been completed.
7. **Preprocessing audit remains:** the original preprocessing flow needs to be checked for leakage and for consistency between training and deployment.
8. **No calibrated uncertainty range:** the displayed price is an estimate, not a guaranteed sale price.
9. **Feature importance has limits:** importance scores describe model reliance and should not be interpreted as causal effects.
10. **Metrics are not interchangeable:** the Kaggle score, holdout score, earlier validation result, and in-sample training checks measure different things.

## 9. Current project status

| Project area | Status |
|---|---|
| Dataset preparation | Completed |
| Feature engineering | Completed |
| 310-feature Random Forest model | Built |
| Feature-importance analysis | Evaluated |
| Training-sample checks | Completed |
| 80/20 holdout evaluation | Completed |
| Kaggle submission | Score recorded: 0.14398 |
| Streamlit deployment | Working |
| Application input pipeline | Needs improvement |
| 5-fold cross-validation | Not yet completed |
| Model comparison | Not yet completed |

## 10. Project architecture

The intended flow is:

```text
Ames Housing competition dataset
        |
        v
Preprocessing and feature engineering
(missing values, encoding, engineered features, column alignment)
        |
        v
Model training and evaluation
(Random Forest, RMSLE, cross-validation, model comparison)
        |
        +------------------------------+
        |                              |
        v                              v
Kaggle prediction workflow       Streamlit application
Full competition feature set     User-friendly property inputs
                                       |
                                       v
                              Consistent feature construction
                                       |
                                       v
                                Predicted sale price
```

The Kaggle workflow and Streamlit workflow serve different purposes, but they should share a reliable preprocessing and feature-construction approach.

## 11. Final perspective

This project helped me understand that building a machine-learning model is only one part of delivering a useful application. A model can be trained successfully on a competition dataset and still face practical problems when a real user provides only a few inputs.

The most important lesson from this project is the difference between **the features a model was trained to use** and **the information an application asks a person to provide**. In my case, that difference is 310 model features versus six direct user inputs.

I have established a working competition baseline, recorded a Kaggle score of **0.14398**, evaluated a holdout RMSLE of **0.15213**, and deployed a working Streamlit application. The next priority is not to claim that the project is finished or that the predictions are exact. It is to make preprocessing, feature construction, and validation consistent so that the application can use the model more reliably.

**Project status:** Baseline established. The next phase is focused on pipeline reliability, stronger validation, fair model comparison, and improved application inputs.

---

*Prepared from the project's final report. Proposed improvements are identified as future work and are not presented as completed implementations.*
