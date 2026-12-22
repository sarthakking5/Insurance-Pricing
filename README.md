# Insurance Pricing with Machine Learning

An end-to-end machine learning solution that estimates the expected claims cost of a leased vehicle over its contract, as the basis for its monthly own-damage (casco) insurance premium.

I worked on this over six months in industry, covering data ingestion, feature engineering, modeling and reporting.

> This is a write-up only. The code and data are confidential, and identifying details have been left out.

## The problem

Casco insurance covers damage to the insured vehicle itself, for example from accidents, theft or fire. It is optional for the customer, so the price has to be competitive while still covering future claims.

The existing pricing relied on approximations. It did not account for vehicle specifications or for historical claims by manufacturer, and premiums were not competitive enough. The goal was to replace this with a cost estimate per contract, learned from historical claims and adjusted for inflation.

## Approach

I split the expected cost into two parts and modeled each separately:

**Contract cost price = average cost per incident (severity) × number of incidents (frequency)**

The two parts behave differently: severity is a continuous amount, while frequency is a count. Separate models allow a suitable objective and constraints for each, and show whether a contract is expensive because of costly incidents or frequent ones. Markups and margin are then added to the cost price to get the premium.

```mermaid
flowchart LR
    A[Claims, contract and<br/>vehicle data] --> B[ETL and<br/>pseudonymization]
    B --> C[Cleaning and<br/>feature engineering]
    C --> D[Severity model]
    C --> E[Frequency model]
    D --> F[Severity × frequency<br/>= cost price]
    E --> F
    F --> G[Markups and margin<br/>= premium]
```

## Data preparation

**Ingestion and privacy.** I built Azure Data Factory pipelines to move data from Snowflake into Azure Data Lake. Personal and contract identifiers were removed or encrypted before analysis, and a daily deletion pipeline enforced the data retention period.

**Cleaning.** The raw data had one row per incident, describing the vehicle, the contract and the costs. I standardized names, categories and data types, merged duplicate incidents and removed vehicles with unrealistic mileage.

**Business validation.** I built a Power BI dashboard of the main KPIs and reviewed it with business stakeholders before modeling. Their feedback changed the training data in ways the raw tables could not have suggested:

- End-of-contract damages are only partly paid by insurance, so their cost was reduced accordingly.
- Some charges contradicted the exemptions in the contract. These were data errors and were corrected.

**Aggregation and missing values.** Incidents were aggregated to one row per contract, giving the two targets: average net damage and number of incidents. Missing vehicle weights and prices were filled with the average of vehicles with similar specifications.

**Outliers.** Contracts with extreme claims were excluded from training so they would not distort the models. Their cost is still real, so it was spread across the remaining portfolio as a markup.

## Feature engineering

| Feature | Why it matters |
|---|---|
| Customer risk profile | Groups customers as low, medium, high or new, based on claims in their previous contracts |
| Historical severity | Captures how costly a customer's earlier claims were |
| Model lifecycle | Identifies the version of the vehicle model; repair costs depend on whether it is still in production |
| Inflation | Averages consumer price inflation over the contract term, so that costs from different years are comparable |
| Safety features | Records equipment such as parking sensors and 360° cameras |
| Mileage × weight | Reflects that high mileage wears heavy and light vehicles differently |

## Modeling

### Severity model

- **Model:** XGBoost regressor
- **Target:** average net damage per incident in a contract
- **Important features:** fuel type, gearbox type, contract duration, model lifecycle, safety features, customer risk profile and inflation
- **Constraint:** predicted severity cannot fall as inflation rises, which makes predictions for future contracts more robust

### Frequency model

- **Model:** XGBoost regressor with a Poisson objective, which suits count data
- **Target:** number of incidents in a contract
- **Important features:** customer risk profile, vehicle characteristics, safety features and contract duration
- **Constraint:** predicted frequency cannot fall as the customer's risk level rises

I also tried zero-inflated and negative binomial models. They were less effective here because few of the available features were statistically significant.

### Tuning and training

1. **Search:** Bayesian optimization with Hyperopt's Tree-structured Parzen Estimator, for up to 1,000 evaluations, minimizing mean absolute error (MAE). Monotonic and interaction constraints could be applied during the search.
2. **Evaluation:** the best configuration was trained on 70% of the data and tested on the remaining 30%. Negative predictions were set to zero.
3. **Final fit:** the same configuration was retrained on all the data.
4. **Tracking:** parameters, metrics, input and output schemas and the full preprocessing and model pipelines were logged in MLflow, so that runs could be reproduced.

## Results

| Prediction | MAE |
|---|---|
| Severity | €312.67 per incident |
| Frequency | 0.972 incidents per contract |
| Combined cost price | about €25 per month, averaged across more than 40 manufacturers |

Predictions for historical and new contracts were published in the Power BI dashboard. Stakeholders agreed to move to the next phase: connecting the models to API endpoints to price new contracts.

## Limitations

- **No driver-level or telematics data.** Driving behavior strongly affects accident frequency, but it could only be approximated through customer history.
- **Few high-frequency contracts.** Contracts with more than five incidents were rare, so that range is hard to predict.
- **Portfolio mix.** Many vehicles were company cars used for business travel, which limits what the data says about heavier commercial use.
- **Source data quality.** Some source records were inaccurate and needed extra validation.

## What I learned

- Talking to the business early paid off. The rule about shared end-of-contract costs directly changed the severity target.
- Monotonic constraints are a simple way to build domain knowledge into a model and make its predictions easier to defend.
- Outliers can be removed from training, but their cost still has to appear in the price.

## Tools

Python, XGBoost, Hyperopt, MLflow, Azure Data Factory, Azure Data Lake, Azure Databricks, Snowflake, Power BI
