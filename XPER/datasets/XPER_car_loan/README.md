# XPER Car Loan Dataset

## Overview

The XPER car loan dataset contains information on 7,440 car loans granted by an international bank. It is designed for credit scoring applications, where the objective is to predict the likelihood of borrower default based on individual characteristics and loan attributes.

## Dataset Characteristics

- **Dataset characteristics:** Tabular
- **Subject area:** Business
- **Associated task:** Classification
- **Feature types:** Real, Categorical, Integer
- **Number of instances:** 7,440
- **Number of features:** 10
- **Missing values:** No

## Variables

| Variable Name | Role | Type | Description |
|---|---|---|---|
| Job tenure | Feature | Integer | Years in the current position |
| Age | Feature | Integer | Age of the borrower |
| Car price | Feature | Integer | Price of the car purchased by the borrower |
| Funding amount | Feature | Integer | Amount of the loan |
| Loan duration | Feature | Integer | Expected loan duration in months |
| Monthly payment | Feature | Continuous | Monthly payment scaled by monthly income |
| Down payment | Feature | Binary | Variable indicating whether the down payment exceeds 50% of the car value. The down payment includes the initial payment made by the client, any discount obtained, and any trade-in allowance for an existing vehicle, and is reduced by the cost of additional accessories or options. The car value may differ from the car price variable. |
| Credit event | Feature | Binary | Variable indicating whether the borrower experienced a credit event over the past six months |
| Married | Feature | Binary | Variable indicating whether the borrower is married |
| Homeowner | Feature | Binary | Variable indicating whether the borrower is a homeowner |
| Default | Target | Binary | Default within the first 12 months of the loan contract |

## Introductory Paper

**Measuring the Driving Forces of Predictive Performance: Application to Credit Scoring**

By Sullivan Hué, Christophe Hurlin, Christophe Pérignon, Sébastien Saurin. 2026.

Published in *Management Science*. <https://doi.org/10.1287/mnsc.2023.02025>

## Creators

- Sullivan Hué — Aix-Marseille University
- Christophe Hurlin — University of Orléans
- Christophe Pérignon — HEC Paris
- Sébastien Saurin — HEC Paris

## License

Creative Commons Attribution 4.0 International (CC BY 4.0).
