# Hadith Clustering

This CSC 4850 project explores whether unsupervised learning can group similar Arabic hadith narrations across collections. It compares TF-IDF features and AraBERT embeddings on the original and cleaned Arabic *matn* (the narration text). K-Means provides a baseline in the model notebook. The Optuna study tunes DBSCAN and HDBSCAN.

The [LK-Hadith-Corpus](https://github.com/ShathaTm/LK-Hadith-Corpus) contains 34,088 records from six collections. The EDA notebook examines missing text, prepares a stripped version of the matn, uses collection-specific rules to move compiler commentary out of that field, and filters records whose stripped text is empty after removing short reference phrases.

## Results

The best saved trial used stripped matn, AraBERT preprocessing, character n-gram TF-IDF, and HDBSCAN. It found 8,145 clusters with 76.1% coverage and a silhouette score of 0.2579 on clustered records. The study multiplies silhouette by coverage (the fraction of records assigned to clusters), giving this trial a score of **0.1962**, compared with **0.1309** for the reported TF-IDF and K-Means baseline. These internal metrics measure cluster structure in the feature space. Establishing whether narrations are meaningfully related requires reviewing the texts.

## Setup

Run these commands from the repository root. The notebooks were developed with Python 3.12.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

These packages cover the notebook imports, including PyTorch, Transformers, and AraBERT, which are missing from the original `requirements.txt`. The vectorizer downloads the `aubmindlab/bert-large-arabertv02` tokenizer on first use and downloads the model weights when it first needs to generate embeddings. Allow internet access for those downloads. Embedding generation uses Apple Metal (MPS) when available and otherwise uses the CPU.

The raw and processed data are ignored by Git. If you already have the corpus under `data/raw/LK-Hadith-Corpus/`, keep it there and skip the clone. Keep the collection subdirectories intact, since the notebook uses their names to identify collections.

```bash
mkdir -p data/raw data/processed
git clone https://github.com/ShathaTm/LK-Hadith-Corpus.git data/raw/LK-Hadith-Corpus
git -C data/raw/LK-Hadith-Corpus checkout c45fa64aa40bf1d4a34b9b35359640a583b02881
python -m jupyterlab
```

Open the notebooks from the repository root and select the Python kernel from `.venv`. In VS Code, you can open the same notebooks and select that environment as the kernel.

## Run the notebooks

1. **Prepare the data in [EDA.ipynb](EDA.ipynb).** Run the notebook in order. Just before the **Remove Noise** section, run the following in a notebook cell if you need the full export for the baseline or saved-study analysis. This captures all 34,088 rows in the original order. Then run the remaining cells to write `data/processed/hadith_eda_exportNoNoise.csv` (33,971 rows).

   ```python
   df.to_csv("data/processed/hadith_eda_export.csv", index=False, encoding="utf-8-sig")
   ```

2. **Inspect the saved results in [optuna_study_analysis.ipynb](optuna_study_analysis.ipynb).** Run the notebook with the full export from step 1 and the supplied `hadith_optuna_DBSCAN.db`. It reads the study named `Master_Study_FinalInShaAllah`, plots trial scores, and shows examples from a selected cluster and from the noise rows (label `-1`). The saved labels are positional, so keep the export in its original row order.

3. **Run a fresh search in [optuna_master_study.ipynb](optuna_master_study.ipynb).** This notebook uses the filtered export. In the study setup cell, change the storage URL to a new file such as `sqlite:///hadith_optuna_fresh.db` to preserve the supplied study and keep labels for the two datasets separate. Run the cells in order. The main run requests 100 trials. Reduce `n_trials` for a quick check and skip the optional **Overnight Test** cell unless you want up to six additional hours of tuning. To inspect the fresh study, point the analysis notebook at the new database and use the same filtered CSV that produced the labels.

4. **Run the K-Means baseline in [Model.ipynb](Model.ipynb).** Generate both exports in step 1. The notebook reads the full export, and the AraBERT helper also reads the filtered export to build its cache key. Run the cells in order to compare TF-IDF and AraBERT on both matn variants. The baseline can take substantial time because it fits models with up to 10,000 clusters.

The shared [vectorizer.py](vectorizer.py) writes embeddings under `cache/arabert/`. Its cache key includes the filtered CSV fingerprint and pooling method, but omits the input column. If you need a clean comparison between text variants, move the cache aside between variants. For the Optuna search, where trials can switch variants, use TF-IDF alone or update the cache key in a scratch copy of the code before relying on AraBERT comparisons. The [commentRemoval.py](commentRemoval.py) helper is used by the EDA notebook to separate compiler commentary.
