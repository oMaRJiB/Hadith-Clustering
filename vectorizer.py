#Preprocessor Directives
import pandas as pd
import numpy as np
from functools import lru_cache
from sklearn.feature_extraction.text import TfidfVectorizer

import torch
from transformers import AutoTokenizer, AutoModel
from arabert.preprocess import ArabertPreprocessor
from sklearn.preprocessing import normalize
from tqdm.auto import tqdm
from pathlib import Path
import hashlib

class vectorizer:
    def __init__(self,df:pd.DataFrame):
        self.device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        self.model_name = "aubmindlab/bert-large-arabertv02"

        self.df = df.copy()

        self.preprocessor = ArabertPreprocessor(model_name=self.model_name)
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)

        self.model = None

    @lru_cache(maxsize=8)
    def get_tfidf(self,
                  texts,
                _preprocessor,
                _tokenizer,
                analyzer,
                ngram_range,
                max_df,
                min_df,
                max_features,
                norm,
                use_idf,
                smooth_idf,
                sublinear_tf):
        tfidf = TfidfVectorizer(
            preprocessor = self.preprocessor.preprocess if (_preprocessor == "AraBERT") else None,
            tokenizer=self.tokenizer.tokenize if (_tokenizer == "AraBERT") else None,
            token_pattern = None if (_tokenizer == "AraBERT") else r"(?u)[\w\u064B-\u065F\u0670]+",
            analyzer=analyzer,
            ngram_range=ngram_range,
            max_df=max_df,
            min_df=min_df,
            max_features=max_features,
            dtype=np.float32,
            norm=norm,
            use_idf=use_idf,
            smooth_idf=smooth_idf,
            sublinear_tf=sublinear_tf)
        
        return tfidf.fit_transform(self.df[texts])

    def get_arabert(self, texts,pooling,normalization):
        batch_size = 16
        max_length = 512
        texts = self.df[texts].tolist()

        # Validate pooling method
        if(pooling not in ["mean", "cls", "max"]):
            raise ValueError("Invalid pooling method")

        # Cache directory
        cache_dir = Path("cache/arabert")
        cache_dir.mkdir(parents=True, exist_ok=True)

        # Dataset fingerprint
        dataset_hash = hashlib.sha256(
            repr(texts).encode("utf-8")
        ).hexdigest()[:16]

        # Model identifier
        model_name = self.model_name.replace("/", "_")

        # Filename (independent of normalization)
        filename = f"{model_name}_pooling-{pooling}_maxlen-{max_length}_{dataset_hash}.npy"

        filepath = cache_dir / filename

        # Load existing embeddings
        if(filepath.exists()):
            print(f"Loading cached embeddings: {filename}")
            X = np.load(filepath)

        # Generate embeddings if not cached
        else:
            if(self.model==None):
                self.model = AutoModel.from_pretrained(model_name).to(self.device)
                self.model.eval()
            print(f"Generating embeddings: {filename}")

            embeddings = []
            self.model.eval()

            for i in tqdm(range(0, len(texts), batch_size)):
                # Preprocessing
                batch = [
                    self.preprocessor.preprocess(text)
                    for text in texts[i:i + batch_size]
                ]

                if any(not text.strip() for text in batch):
                    raise ValueError(f"Empty text in batch starting at {i}")

                # Tokenization
                inputs = self.tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                    return_tensors="pt").to(self.device)

                # Forward propagation
                with torch.inference_mode():
                    outputs = self.model(**inputs)

                    # Pooling
                    if(pooling == "mean"):
                        mask = inputs["attention_mask"].unsqueeze(-1)

                        vectors = (
                            (outputs.last_hidden_state * mask).sum(dim=1)
                            / mask.sum(dim=1).clamp(min=1)
                        )

                    elif(pooling == "cls"):
                        vectors = outputs.last_hidden_state[:, 0, :]
                    else:
                        mask = inputs["attention_mask"].unsqueeze(-1).bool()
                        vectors = outputs.last_hidden_state.masked_fill(~mask, float("-inf")).max(dim=1).values

                embeddings.append(vectors.cpu().numpy())

            X = np.concatenate(embeddings, axis=0)

            # Save unnormalized embeddings
            np.save(filepath, X)
            print(f"Saved embeddings: {filename}")

        # Apply normalization regardless of cache hit or miss
        if(normalization is not None):
            X = normalize(X, norm=normalization)
        return X