# Web Recommender Systems - Final Project

Course project for Web Recommender Systems (2026). The notebook builds and evaluates recommender systems on the Amazon Video Games dataset, covering collaborative filtering, content-based filtering, and hybrid approaches.


## What the notebook does

The notebook is structured in four main parts that follow the weekly project deliverables:

1. **Data loading and preprocessing**: loads the pre-split parquet files, cleans missing values and duplicate interactions, checks that all test users appear in training, and computes dataset statistics (sparsity, rating distribution, ratings per user/item).

2. **Collaborative filtering and evaluation**: implements a TopPop baseline, item-based KNNBasic, and SVD. Both CF models are tuned with 5-fold cross-validation grid search optimising MAE. All three models are evaluated on HR, Precision, MAP, MRR, and Coverage at k=10, plus RMSE/MAE on held-out test ratings. Includes long-tail analysis and neighbourhood error analysis for KNN.

3. **Text representation and content-based recommender**: loads item metadata, preprocesses text (lowercasing, tokenisation, stopword removal, Porter stemming), builds TF-IDF and GloVe representations, compares their cosine similarity behaviour, then constructs a content-based model using a combined TF-IDF feature matrix (description + title + category one-hot) with rating-weighted user profiles.

4. **Hybrid recommender systems**: combines SVD and the content-based model using three strategies: parallel weighted sum (alpha=beta=0.5), switching by user activity threshold (warm vs. cold users), and a pipeline where SVD generates candidates that CB re-ranks. All models are compared in a final table.


## Requirements

Python 3.8 or higher. Install dependencies with:

```
pip install pandas numpy matplotlib scikit-learn scikit-surprise nltk gensim scipy
```

NLTK data is downloaded automatically inside the notebook (`punkt_tab` and `stopwords`). The GloVe vectors (`glove-wiki-gigaword-100`) are downloaded via gensim on first run, which requires an internet connection and about 130 MB of disk space. They are cached locally after the first download.


## Data files

The following files need to be in the same directory as the notebook before running:

- `train_video_games.parquet`: training split (80%)
- `test_video_games.parquet`: test split (20%)
- `meta_video_games.parquet`: item metadata (titles, descriptions, features, categories)



## How to run

Open the notebook in Jupyter and run all cells in order from top to bottom. The notebook is designed to be run sequentially.

A few cells are slow:

- The KNN grid search takes a few minutes.
- The SVD grid search takes longer, roughly 10–20 minutes depending on hardware. Both use `n_jobs=-1` to parallelise across available CPU cores.
- The GloVe download only runs once; subsequent runs use the cached model.

---

## Notes

SVD uses stochastic gradient descent and will produce slightly different results on each run. The reported numbers in the notebook and report correspond to one specific run. Small differences between runs are expected and do not affect the conclusions.

The notebook was written and run on a standard laptop. No GPU is required.