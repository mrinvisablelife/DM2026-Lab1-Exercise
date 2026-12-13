from typing import Dict, Any, List
import pandas as pd
import numpy as np
from scipy.stats import pearsonr, spearmanr
from langchain_core.tools import tool


def make_tools(session):
    """Factory function that creates and returns feature filtering tools bound to the session."""

    @tool
    def variance_filter_tool(threshold: float = 0.0) -> Dict[str, Any]:
        """Filter terms in session.feature_matrix by sample variance.

        Identifies terms whose count variance across documents is at or above the threshold.
        Stores full report dataframe in session.store_result.

        Args:
            threshold: Minimum variance threshold to keep a term (defaults to 0.0).

        Returns:
            Dict containing result_id, threshold, total_terms, kept_count, removed_count, kept_terms, and removed_terms.
        """
        if session.feature_matrix is None or session.feature_names is None:
            return {"status": "error", "message": "No feature_matrix loaded. Build DTM first."}

        X_dense = session.feature_matrix.toarray()
        feature_names = session.feature_names

        # Compute population variance ddof=0 matching sklearn VarianceThreshold
        variances = np.var(X_dense, axis=0, ddof=0)

        # Create DataFrame for full report (Column 1: term, Column 2: variance)
        report_df = pd.DataFrame({"term": feature_names, "variance": variances})
        report_df = report_df.sort_values(by="variance", ascending=False).reset_index(drop=True)

        kept_df = report_df[report_df["variance"] >= threshold]
        removed_df = report_df[report_df["variance"] < threshold]

        kept_terms = kept_df["term"].tolist()
        removed_terms = removed_df["term"].tolist()

        result_id = session.next_result_id("variance_filter")
        summary = {
            "result_id": result_id,
            "threshold": threshold,
            "total_terms": len(feature_names),
            "kept_count": len(kept_terms),
            "removed_count": len(removed_terms),
            "kept_terms": kept_terms,
            "removed_terms": removed_terms,
        }

        session.store_result("variance_filter_tool", {"threshold": threshold}, summary, full_report=report_df)
        return summary

    @tool
    def pearson_filter_tool(target_class: str, threshold: float = 0.0) -> Dict[str, Any]:
        """Filter terms in session.feature_matrix by Pearson correlation with target_class.

        Computes linear correlation between term frequency counts and a one-vs-rest binary target.
        Stores full report dataframe in session.store_result.

        Args:
            target_class: The target category name to correlate against (required).
            threshold: Minimum Pearson correlation coefficient (r) to keep a term (defaults to 0.0).

        Returns:
            Dict containing result_id, target_class, threshold, total_terms, kept_count, removed_count, kept_terms, removed_terms, and correlations.
        """
        if session.feature_matrix is None or session.feature_names is None:
            return {"status": "error", "message": "No feature_matrix loaded. Build DTM first."}
        if session.labels is None:
            return {"status": "error", "message": "No category labels in session."}

        X_dense = session.feature_matrix.toarray()
        feature_names = session.feature_names
        labels = session.labels

        # Binary indicator target vector (1 for target_class, 0 otherwise)
        y = (labels == target_class).astype(float)

        pearson_scores = []
        for col_idx in range(X_dense.shape[1]):
            x = X_dense[:, col_idx]
            if np.std(x) == 0 or np.std(y) == 0:
                r_val = 0.0
            else:
                r_val, _ = pearsonr(x, y)
                if np.isnan(r_val):
                    r_val = 0.0
            pearson_scores.append(float(r_val))

        report_df = pd.DataFrame({"term": feature_names, "pearson_r": pearson_scores})
        report_df = report_df.sort_values(by="pearson_r", ascending=False).reset_index(drop=True)

        kept_df = report_df[report_df["pearson_r"] >= threshold]
        removed_df = report_df[report_df["pearson_r"] < threshold]

        kept_terms = kept_df["term"].tolist()
        removed_terms = removed_df["term"].tolist()
        corr_dict = {row["term"]: round(row["pearson_r"], 4) for _, row in report_df.iterrows()}

        result_id = session.next_result_id("pearson_filter")
        summary = {
            "result_id": result_id,
            "target_class": target_class,
            "threshold": threshold,
            "total_terms": len(feature_names),
            "kept_count": len(kept_terms),
            "removed_count": len(removed_terms),
            "kept_terms": kept_terms,
            "removed_terms": removed_terms,
            "correlations": corr_dict,
        }

        session.store_result("pearson_filter_tool", {"target_class": target_class, "threshold": threshold}, summary, full_report=report_df)
        return summary

    @tool
    def spearman_filter_tool(target_class: str, threshold: float = 0.0) -> Dict[str, Any]:
        """Filter terms in session.feature_matrix by Spearman rank correlation with target_class.

        Computes monotonic rank correlation between term frequency counts and a one-vs-rest binary target.
        Stores full report dataframe in session.store_result.

        Args:
            target_class: The target category name to correlate against (required).
            threshold: Minimum Spearman correlation coefficient (r) to keep a term (defaults to 0.0).

        Returns:
            Dict containing result_id, target_class, threshold, total_terms, kept_count, removed_count, kept_terms, removed_terms, and correlations.
        """
        if session.feature_matrix is None or session.feature_names is None:
            return {"status": "error", "message": "No feature_matrix loaded. Build DTM first."}
        if session.labels is None:
            return {"status": "error", "message": "No category labels in session."}

        X_dense = session.feature_matrix.toarray()
        feature_names = session.feature_names
        labels = session.labels

        # Binary indicator target vector (1 for target_class, 0 otherwise)
        y = (labels == target_class).astype(float)

        spearman_scores = []
        for col_idx in range(X_dense.shape[1]):
            x = X_dense[:, col_idx]
            if np.std(x) == 0 or np.std(y) == 0:
                r_val = 0.0
            else:
                r_val, _ = spearmanr(x, y)
                if np.isnan(r_val):
                    r_val = 0.0
            spearman_scores.append(float(r_val))

        report_df = pd.DataFrame({"term": feature_names, "spearman_r": spearman_scores})
        report_df = report_df.sort_values(by="spearman_r", ascending=False).reset_index(drop=True)

        kept_df = report_df[report_df["spearman_r"] >= threshold]
        removed_df = report_df[report_df["spearman_r"] < threshold]

        kept_terms = kept_df["term"].tolist()
        removed_terms = removed_df["term"].tolist()
        corr_dict = {row["term"]: round(row["spearman_r"], 4) for _, row in report_df.iterrows()}

        result_id = session.next_result_id("spearman_filter")
        summary = {
            "result_id": result_id,
            "target_class": target_class,
            "threshold": threshold,
            "total_terms": len(feature_names),
            "kept_count": len(kept_terms),
            "removed_count": len(removed_terms),
            "kept_terms": kept_terms,
            "removed_terms": removed_terms,
            "correlations": corr_dict,
        }

        session.store_result("spearman_filter_tool", {"target_class": target_class, "threshold": threshold}, summary, full_report=report_df)
        return summary

    return [variance_filter_tool, pearson_filter_tool, spearman_filter_tool]
