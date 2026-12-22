<div align="center">

# 🚗 Insurance Pricing with Machine Learning

**Estimating the expected claims cost of a leased vehicle over its contract,<br>as the basis for its monthly own-damage (casco) insurance premium.**

<p>
  <img alt="Python" src="https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white">
  <img alt="XGBoost" src="https://img.shields.io/badge/XGBoost-EC6B23?style=flat-square">
  <img alt="Hyperopt" src="https://img.shields.io/badge/Hyperopt-4B8BBE?style=flat-square">
  <img alt="MLflow" src="https://img.shields.io/badge/MLflow-0194E2?style=flat-square&logo=mlflow&logoColor=white">
  <img alt="Databricks" src="https://img.shields.io/badge/Databricks-FF3621?style=flat-square&logo=databricks&logoColor=white">
  <img alt="Azure Data Factory" src="https://img.shields.io/badge/Azure%20Data%20Factory-0078D4?style=flat-square">
  <img alt="Snowflake" src="https://img.shields.io/badge/Snowflake-29B5E8?style=flat-square&logo=snowflake&logoColor=white">
  <img alt="Power BI" src="https://img.shields.io/badge/Power%20BI-B8860B?style=flat-square">
</p>

[Problem](#the-problem) · [Approach](#approach) · [Data](#data-preparation) · [Features](#feature-engineering) · [Modeling](#modeling) · [Results](#results) · [Limitations](#limitations) · [Next time](#what-id-do-differently) · [Learnings](#what-i-learned)

</div>

---

I worked on this end-to-end solution over six months in industry, covering data ingestion, feature engineering, modeling and reporting.

| 💶 Severity MAE | 🔢 Frequency MAE | 📅 Combined cost price MAE |
|:---:|:---:|:---:|
| **€312.67** per incident | **0.972** incidents per contract | **about €25** per month |

> [!NOTE]
> This is a write-up only. The code and data are confidential, and identifying details have been left out.

## The problem

Casco insurance covers damage to the insured vehicle itself, for example from accidents, theft or fire. It is optional for the customer, so the price has to be competitive while still covering future claims.

The existing pricing relied on approximations. It did not account for vehicle specifications or for historical claims by manufacturer, and premiums were not competitive enough. The goal was to replace this with a cost estimate per contract, learned from historical claims and adjusted for inflation.

## Approach

I split the expected cost into two parts and modeled each separately:

<div align="center">

**Contract cost price = average cost per incident (severity) × number of incidents (frequency)**

</div>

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

    classDef data fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
    classDef model fill:#ffedd5,stroke:#ea580c,color:#7c2d12
    classDef price fill:#dcfce7,stroke:#16a34a,color:#14532d
    class A,B,C data
    class D,E model
    class F,G price
```

## Data preparation

### Ingestion and privacy

I built Azure Data Factory pipelines to move data from Snowflake into Azure Data Lake. Personal and contract identifiers were removed or encrypted before analysis, and a daily deletion pipeline enforced the data retention period.

### Cleaning

The raw data had one row per incident, describing the vehicle, the contract and the costs. I standardized names, categories and data types, merged duplicate incidents and removed vehicles with unrealistic mileage.

### Business validation

I built a Power BI dashboard of the main KPIs and reviewed it with business stakeholders before modeling. Their feedback changed the training data in ways the raw tables could not have suggested:

- End-of-contract damages are only partly paid by insurance, so their cost was reduced accordingly.
- Some charges contradicted the exemptions in the contract. These were data errors and were corrected.

### Aggregation and missing values

Incidents were aggregated to one row per contract, giving the two targets: average net damage and number of incidents. Missing vehicle weights and prices were filled with the average of vehicles with similar specifications.

### Outliers

Contracts with extreme claims were excluded from training so they would not distort the models. Their cost is still real, so it was spread across the remaining portfolio as a markup.

## Feature engineering

| Feature | Why it matters |
|---|---|
| **Customer risk profile** | Groups customers as low, medium, high or new, based on claims in their previous contracts |
| **Historical severity** | Captures how costly a customer's earlier claims were |
| **Model lifecycle** | Identifies the version of the vehicle model; repair costs depend on whether it is still in production |
| **Inflation** | Averages consumer price inflation over the contract term, so that costs from different years are comparable |
| **Safety features** | Records equipment such as parking sensors and 360° cameras |
| **Mileage × weight** | Reflects that high mileage wears heavy and light vehicles differently |

## Modeling

| | Severity model | Frequency model |
|---|---|---|
| **Predicts** | Average net damage per incident in a contract | Number of incidents in a contract |
| **Model** | XGBoost regressor | XGBoost regressor with a Poisson objective, which suits count data |
| **Important features** | Fuel type, gearbox type, contract duration, model lifecycle, safety features, customer risk profile, inflation | Customer risk profile, vehicle characteristics, safety features, contract duration |
| **Constraint** | Cannot fall as inflation rises, intended to make predictions for future contracts more robust | Cannot fall as the customer's risk level rises |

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

## What I'd do differently

- **Judge the models on total cost as well as MAE.** Claim costs are skewed, and MAE rewards predicting the typical claim rather than the average one, which can lead to underpricing. I would also compare total predicted cost with total actual cost, overall and by customer and vehicle segment.
- **Report results against a baseline.** An MAE is hard to interpret on its own. Comparing it with the previous pricing and a simple portfolio average would show how much the models add.
- **Try a Gamma objective for severity.** It suits positive, skewed amounts and cannot produce negative predictions, so there would be no need to set them to zero.
- **Adjust claims for inflation before training.** Tree-based models cannot extrapolate beyond the inflation levels they have seen, even with a monotonic constraint. Converting past claims to current prices first would handle this more directly.
- **Treat contract duration as exposure.** Modeling incidents per month on the road, rather than using duration as an ordinary feature, would make short and long contracts directly comparable.

## What I learned

> [!TIP]
> **Talk to the business early.** The rule about shared end-of-contract costs directly changed the severity target.

- **Monotonic constraints** are a simple way to build domain knowledge into a model and make its predictions easier to defend.
- **Outliers** can be removed from training, but their cost still has to appear in the price.
