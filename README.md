# League of Legends Match Outcome Prediction

Predicts the outcome of League of Legends ranked matches using data from the first 10 minutes of gameplay. Achieves **72.2% accuracy** using a LinearSVC model.

## Requirements

Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Train and evaluate the model
```bash
python analyze_model.py
```

### Run hyperparameter grid search
```bash
python grid_search.py
```

### Analyze gold/experience correlations
```bash
python gold_exp_corr.py
```
