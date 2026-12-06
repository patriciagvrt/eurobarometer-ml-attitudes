# Predicting Attitudes towards AI from Socio-Demographics (Eurobarometer 554)

Classical machine learning on Special Eurobarometer 554 ("Artificial Intelligence and the Future of Work", 2024, 27 EU countries). The project asks how well age, gender, education, occupation, urban/rural residence, financial situation, social class and country predict a binary attitude towards AI, and which of these variables matter most.

## Approach

- Outcome: a binary version of one AI attitude item (agree vs disagree; "don't know" answers are excluded). The exact item is set in the `CONFIG` block of `ml_pipeline.py`.
- Models: majority-class baseline, logistic regression, random forest, gradient boosting.
- Survey design weight (`w1`) is used in training and in every metric.
- Evaluation: stratified 5-fold cross-validation on a training set, then a final score on a held-out 20% test set (accuracy, F1, ROC AUC).
- Interpretation: permutation importance on the test set, computed per original variable.

## Data

The data is public but requires a free GESIS account. Download study ZA8844 (Eurobarometer 101.4), DOI 10.4232/1.14471, in SPSS format and place it in a `data/` folder. The data file is not included in this repository.

## How to run

```
python -m venv venv
venv\Scripts\Activate.ps1
pip install -r requirements.txt

python inspect_data.py data/ZA8844.sav --search AI
python inspect_data.py data/ZA8844.sav --var <variable name>
python ml_pipeline.py data/ZA8844.sav
```

Outputs are written to `results/`: `model_comparison.csv`, `feature_importance.csv`, `feature_importance.png` and `config_used.json`.

## Results

Work in progress: the pipeline is built and tested; results on the real data will be added here.

## Limitations

- Eurobarometer 554 has no direct trust-in-AI item, so the outcome measures acceptance or perception, not trust.
- Cross-sectional survey data: the models show association and predictive power, not causal effects.
- Permutation importance can understate the role of strongly correlated variables.
