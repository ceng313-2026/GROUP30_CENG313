"""Models: baseline B0 (Assignment 1) and the context classifier (Assignment 2).

The model works on the *candidate* table produced by utils.build_candidates
(one row per identifier mention + its context) and returns a prediction table
with columns article_id, dataset_id, type (one row per predicted citation).

    B0  RegexMajorityBaseline   - keep dataset-like candidates, predict the
                                  majority type of their kind (DOI / Accession)
    ContextClassifier           - logistic regression on the context of every
                                  mention (Assignment 2)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import MENTION_FEATURES, add_mention_features
from .utils import attach_gold, f1_tuples

PRED_COLS = ["article_id", "dataset_id", "type"]


class BaseModel:
    name = "base"

    def fit(self, cands: pd.DataFrame, gold: pd.DataFrame) -> "BaseModel":
        return self

    def predict(self, cands: pd.DataFrame) -> pd.DataFrame:
        raise NotImplementedError


# --------------------------------------------------------------------------- #
# Shared filter: which candidates look like datasets at all?
# --------------------------------------------------------------------------- #
class DatasetFilterMixin:
    """Learns from training labels which DOI prefixes (repositories) and
    accession families actually occur as datasets, and drops the rest.

    Most DOIs in a paper point to other papers, so this filter is what keeps
    precision from collapsing.
    """

    min_precision = 0.05  # keep a DOI prefix only if >=5% of its mentions are datasets
    drop_references_doi = False

    def _fit_filter(self, cands: pd.DataFrame, gold: pd.DataFrame) -> None:
        lab = attach_gold(cands, gold).drop_duplicates(["article_id", "dataset_id"])
        lab["is_ds"] = lab["label"].ne("None")
        stats = lab.groupby(["kind", "pattern"])["is_ds"].agg(["mean", "sum"])
        keep = stats[(stats["mean"] >= self.min_precision) & (stats["sum"] > 0)]
        self.keep_patterns_ = set(keep.index)

    def _filter(self, cands: pd.DataFrame) -> pd.DataFrame:
        mask = [(k, p) in self.keep_patterns_ for k, p in zip(cands["kind"], cands["pattern"])]
        out = cands[mask]
        if self.drop_references_doi:
            out = out[~((out["kind"] == "DOI") & out["in_references"])]
        return out


# --------------------------------------------------------------------------- #
# B0 - regex + majority class
# --------------------------------------------------------------------------- #
class RegexMajorityBaseline(DatasetFilterMixin, BaseModel):
    name = "B0_regex_majority"

    def fit(self, cands, gold):
        self._fit_filter(cands, gold)
        g = gold.copy()
        g["kind"] = np.where(g["dataset_id"].str.contains(r"10\.\d{4,9}/"), "DOI", "Accession")
        self.majority_ = g.groupby("kind")["type"].agg(lambda s: s.value_counts().idxmax()).to_dict()
        return self

    def predict(self, cands):
        c = self._filter(cands).drop_duplicates(["article_id", "dataset_id"]).copy()
        c["type"] = c["kind"].map(self.majority_).fillna("Secondary")
        return c[PRED_COLS].reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Evaluation helpers
# --------------------------------------------------------------------------- #
def oracle_predictions(cands: pd.DataFrame, gold: pd.DataFrame) -> pd.DataFrame:
    """Perfect classifier on top of our candidates = recall upper bound."""
    lab = attach_gold(cands, gold)
    lab = lab[lab["label"] != "None"].drop_duplicates(["article_id", "dataset_id"])
    return lab.rename(columns={"label": "type"})[PRED_COLS]


def cross_validate(model_factory, cands: pd.DataFrame, gold: pd.DataFrame,
                   articles: list[str], n_splits: int = 5) -> dict:
    """GroupKFold over ARTICLES (a paper never appears in train and val).

    Returns the metric on the concatenated out-of-fold predictions plus the
    per-fold F1 scores.
    """
    articles = np.array(sorted(articles))
    gkf = GroupKFold(n_splits=n_splits)
    oof, fold_f1 = [], []
    for tr_idx, va_idx in gkf.split(articles, groups=articles):
        tr, va = set(articles[tr_idx]), set(articles[va_idx])
        model = model_factory()
        model.fit(cands[cands["article_id"].isin(tr)], gold[gold["article_id"].isin(tr)])
        pred = model.predict(cands[cands["article_id"].isin(va)])
        fold_f1.append(f1_tuples(pred, gold[gold["article_id"].isin(va)])["f1"])
        oof.append(pred)
    oof = pd.concat(oof, ignore_index=True) if oof else pd.DataFrame(columns=PRED_COLS)
    res = f1_tuples(oof, gold[gold["article_id"].isin(articles)])
    res["f1_fold_mean"], res["f1_fold_std"] = float(np.mean(fold_f1)), float(np.std(fold_f1))
    res["oof"] = oof
    return res


# --------------------------------------------------------------------------- #
# Assignment 2 - context classifier
# --------------------------------------------------------------------------- #


class ContextClassifier(BaseModel):
    """Classifies every *mention* of a candidate into None / Primary / Secondary
    with a logistic regression, then decides per (article, identifier).

    Features (each group can be switched off for the ablation study):
      * text    TF-IDF (1-2 grams) of the +-250 character context, identifier masked
      * meta    one-hot identifier kind and repository / accession family
      * numeric hand-crafted mention features (src.data.add_mention_features)

    Decision per (article, identifier):
      * dataset probability = max over its mentions of 1 - P(None)
        (one clear "data availability" mention is enough)
      * type = the larger of the mean P(Primary) and mean P(Secondary)
      * predicted if the dataset probability >= threshold; the threshold is tuned on
        an inner 20 % split of the *training* articles, so no validation data is used.
    """

    name = "context_classifier"

    def __init__(self, use_text=True, use_meta=True, use_numeric=True, C=1.0,
                 threshold=0.5, tune_threshold=True, max_features=50_000, random_state=42):
        self.use_text, self.use_meta, self.use_numeric = use_text, use_meta, use_numeric
        self.C = C
        self.threshold = threshold
        self.tune_threshold = tune_threshold
        self.max_features = max_features
        self.random_state = random_state

    # ---------------------------------------------------------------- features
    @staticmethod
    def _masked_context(cands):
        return [str(ctx).replace(str(ds).replace("https://doi.org/", ""), " IDTOKEN ")
                for ctx, ds in zip(cands["context"], cands["dataset_id"])]

    def _numeric(self, cands):
        num = cands[MENTION_FEATURES].astype(float).copy()
        num["n_mentions"] = np.log1p(num["n_mentions"])
        num["n_ids_window"] = np.log1p(num["n_ids_window"])
        return num.values

    def _features(self, cands, fit=False):
        if "n_mentions" not in cands:
            cands = add_mention_features(cands)
        blocks = []
        if self.use_text:
            text = self._masked_context(cands)
            if fit:
                self.vec_ = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=self.max_features,
                                            sublinear_tf=True, stop_words="english")
                blocks.append(self.vec_.fit_transform(text))
            else:
                blocks.append(self.vec_.transform(text))
        if self.use_meta:
            meta = cands[["kind", "pattern"]].astype(str)
            if fit:
                self.ohe_ = OneHotEncoder(handle_unknown="ignore", min_frequency=2)
                blocks.append(self.ohe_.fit_transform(meta))
            else:
                blocks.append(self.ohe_.transform(meta))
        if self.use_numeric:
            num = self._numeric(cands)
            if fit:
                self.scaler_ = StandardScaler()
                blocks.append(csr_matrix(self.scaler_.fit_transform(num)))
            else:
                blocks.append(csr_matrix(self.scaler_.transform(num)))
        return hstack(blocks).tocsr()

    # ------------------------------------------------------------------- model
    def _fit_once(self, cands, gold):
        lab = attach_gold(cands, gold)
        X = self._features(lab, fit=True)
        self.clf_ = LogisticRegression(C=self.C, max_iter=3000, class_weight="balanced")
        self.clf_.fit(X, lab["label"])
        return self

    def fit(self, cands, gold):
        cands = add_mention_features(cands)
        self.threshold_ = self.threshold
        if self.tune_threshold:
            arts = cands["article_id"].unique()
            if len(arts) >= 10:
                gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=self.random_state)
                tr_idx, va_idx = next(gss.split(arts, groups=arts))
                tr, va = set(arts[tr_idx]), set(arts[va_idx])
                self._fit_once(cands[cands.article_id.isin(tr)], gold[gold.article_id.isin(tr)])
                scores = self.aggregate(self.predict_proba_mentions(cands[cands.article_id.isin(va)]))
                g_va = gold[gold.article_id.isin(va)]
                grid = np.round(np.arange(0.2, 0.96, 0.05), 2)
                f1s = [f1_tuples(self._decide(scores, t), g_va)["f1"] for t in grid]
                self.threshold_ = float(grid[int(np.argmax(f1s))])
                self.threshold_curve_ = pd.DataFrame({"threshold": grid, "inner_f1": f1s})
        return self._fit_once(cands, gold)

    def predict_proba_mentions(self, cands):
        cands = add_mention_features(cands)
        P = self.clf_.predict_proba(self._features(cands))
        out = cands[["article_id", "dataset_id"]].copy()
        for c in ["None", "Primary", "Secondary"]:
            out[f"p_{c}"] = P[:, list(self.clf_.classes_).index(c)] if c in self.clf_.classes_ else 0.0
        return out

    @staticmethod
    def aggregate(probs):
        probs = probs.assign(p_dataset=1 - probs["p_None"])
        return probs.groupby(["article_id", "dataset_id"], as_index=False).agg(
            p_dataset=("p_dataset", "max"), p_Primary=("p_Primary", "mean"), p_Secondary=("p_Secondary", "mean"))

    @staticmethod
    def _decide(scores, threshold):
        keep = scores[scores["p_dataset"] >= threshold].copy()
        keep["type"] = np.where(keep["p_Primary"] >= keep["p_Secondary"], "Primary", "Secondary")
        return keep[PRED_COLS].reset_index(drop=True)

    def predict(self, cands):
        if cands.empty:
            return pd.DataFrame(columns=PRED_COLS)
        return self._decide(self.aggregate(self.predict_proba_mentions(cands)), self.threshold_)

    # ----------------------------------------------------------- interpretation
    def top_features(self, n=15):
        """Largest logistic-regression weights per class (only for the text + meta + numeric names)."""
        names = []
        if self.use_text:
            names += [f"word: {w}" for w in self.vec_.get_feature_names_out()]
        if self.use_meta:
            names += [f"meta: {w}" for w in self.ohe_.get_feature_names_out(["kind", "pattern"])]
        if self.use_numeric:
            names += [f"num: {w}" for w in MENTION_FEATURES]
        names = np.array(names)
        rows = {}
        for i, c in enumerate(self.clf_.classes_):
            order = np.argsort(self.clf_.coef_[i])[::-1][:n]
            rows[c] = [f"{names[j]} ({self.clf_.coef_[i][j]:+.2f})" for j in order]
        return pd.DataFrame(rows)

