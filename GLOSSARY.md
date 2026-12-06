# Queens project glossary

These terms follow the [Assignment 3 supported track](https://github.com/bipin-a/aidi-1100-2026/blob/main/Assignments/Assignment3.md).

| Term | Meaning |
| --- | --- |
| BBL | Borough, block, and lot. Together they identify a NYC tax lot and link sales to PLUTO. |
| PLUTO 24v2 | The NYC tax-lot data release used for property details and ZIP codes. |
| Eligible sale | A Queens sale in building class category 01–03, priced at $10,000 or more, with a matched PLUTO lot and valid ZIP. |
| Comparison window | The preceding 12 months ending the day before the sale. Use eligible sales in the same PLUTO ZIP. The 2024 sales provide earlier history. |
| Above-median label | For a 2025 sale with at least 20 comparison sales, use 1 when the price is above their median and 0 when it is equal or below. Skip sales with fewer than 20 comparisons. |
| Prediction-time feature | A model input built from the address, proposed sale date, and data available by that date. |
| Development period | January–June 2025. Use it for time-ordered model development. |
| Holdout | July–December 2025. Score it once after model and evaluation choices are fixed. |
| Feature parity | The serving pipeline produces the same feature values in the same order as training for the same input. |
| Data leakage | Information gets into training, model selection, or evaluation that would be unavailable at that point in real use. Examples include using the actual sale price as an input or using holdout results to tune the model. |
