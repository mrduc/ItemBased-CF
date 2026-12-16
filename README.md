# ItemBased-CF

An Item-Based Collaborative Filtering recommender system using the MovieLens 1M dataset.

## Setup

Install the required dependencies:

```bash
python -m pip install -r requirements.txt
```

## Data Pipeline

The data pipeline must be executed in the following order:

### 1. Download the dataset

Download and extract the MovieLens 1M dataset into `data/raw/`:

```bash
python src/data/download.py
```

### 2. Load the dataset

Load the raw MovieLens files (`ratings.dat`, `movies.dat`, and `users.dat`) into Pandas DataFrames:

```bash
python -m src.data.loader
```

### 3. Preprocess the dataset

Validate and preprocess the loaded data, then split the ratings into training and testing sets using per user temporal split.

The resulting datasets are saved in `data/processed/`:

- `train.csv`
- `test.csv`
- `movie_mapping.csv`
- `user_mapping.csv`

Run preprocessing after downloading and loading the dataset:

```bash
python -m src.data.preprocess
```

**Important:** Follow the steps in order: download → load → preprocess.
