from typing import Dict, Any, List
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import CountVectorizer
from langchain_core.tools import tool


def make_tools(session):
    """Factory function that creates and returns DTM tools bound to the session."""

    @tool
    def build_dtm_tool(
        max_df: float = 1.0,
        min_df: int = 1,
        ngram_range: List[int] = [1, 1],
    ) -> Dict[str, Any]:
        """Build the document-term matrix from session.dataframe text.

        Vectorizes text using sklearn CountVectorizer, stores feature_matrix, feature_names,
        and count_vectorizer artifact in session, sets category labels, and reports sparsity.

        Args:
            max_df: Max document frequency for CountVectorizer (defaults to 1.0).
            min_df: Min document frequency for CountVectorizer (defaults to 1).
            ngram_range: List of [min_n, max_n] for n-gram extraction (defaults to [1, 1]).

        Returns:
            Dict containing result_id, n_documents, n_terms, non_zero, total_elements, sparsity_pct, and feature_names.
        """
        if session.dataframe is None:
            return {"status": "error", "message": "No dataset loaded in session."}

        df = session.dataframe
        text_series = df["text"].fillna("")

        # Convert list to tuple inside function body for CountVectorizer
        ng_range = tuple(ngram_range) if isinstance(ngram_range, list) else ngram_range

        vectorizer = CountVectorizer(max_df=max_df, min_df=min_df, ngram_range=ng_range)
        X = vectorizer.fit_transform(text_series)
        feature_names = vectorizer.get_feature_names_out().tolist()

        # Update session state
        session.feature_matrix = X
        session.feature_names = feature_names
        session.artifacts["count_vectorizer"] = vectorizer

        if "category_name" in df.columns:
            session.set_labels(df["category_name"].values)

        # Compute sparsity
        n_rows, n_cols = X.shape
        total_elements = n_rows * n_cols
        non_zero = int(X.nnz)
        sparsity_pct = 100.0 * (1.0 - non_zero / total_elements) if total_elements > 0 else 0.0

        result_id = session.next_result_id("build_dtm")
        summary = {
            "result_id": result_id,
            "n_documents": n_rows,
            "n_terms": n_cols,
            "non_zero": non_zero,
            "total_elements": total_elements,
            "sparsity_pct": round(sparsity_pct, 4),
            "feature_names": feature_names,
        }

        session.store_result("build_dtm_tool", {"max_df": max_df, "min_df": min_df, "ngram_range": ngram_range}, summary)
        return summary

    @tool
    def term_frequency_tool() -> Dict[str, Any]:
        """Aggregate term frequencies across all documents in session.feature_matrix.

        Calculates total corpus frequency per term, sorts terms by frequency descending,
        and records the result.

        Returns:
            Dict containing result_id, n_terms, term_frequencies, and top_terms.
        """
        if session.feature_matrix is None or session.feature_names is None:
            return {"status": "error", "message": "No feature_matrix loaded. Build DTM first."}

        X = session.feature_matrix
        feature_names = session.feature_names

        # Column sums across all documents
        counts = np.asarray(X.sum(axis=0)).ravel()

        term_freqs = {name: int(count) for name, count in zip(feature_names, counts)}
        sorted_terms = sorted(term_freqs.items(), key=lambda x: x[1], reverse=True)

        result_id = session.next_result_id("term_frequency")
        summary = {
            "result_id": result_id,
            "n_terms": len(feature_names),
            "term_frequencies": term_freqs,
            "top_terms": sorted_terms[:10],
        }

        session.store_result("term_frequency_tool", {}, summary)
        return summary

    @tool
    def dtm_heatmap_tool(n_terms: int, n_documents: int) -> Dict[str, Any]:
        """Build a heatmap visualization of a positional slice of session.feature_matrix.

        Args:
            n_terms: Number of terms/columns to include from positional index 0 (required).
            n_documents: Number of documents/rows to include from positional index 0 (required).

        Returns:
            Dict containing result_id, sliced_matrix, terms, documents, and shape.
        """
        if session.feature_matrix is None or session.feature_names is None:
            return {"status": "error", "message": "No feature_matrix loaded. Build DTM first."}

        X = session.feature_matrix
        feature_names = session.feature_names

        max_docs = min(n_documents, X.shape[0])
        max_terms = min(n_terms, X.shape[1])

        matrix_slice = X[0:max_docs, 0:max_terms].toarray()
        selected_terms = feature_names[0:max_terms]
        doc_indices = [f"Doc_{i}" for i in range(max_docs)]

        # Generate heatmap figure
        fig, ax = plt.subplots(figsize=(max(6, max_terms * 0.8), max(4, max_docs * 0.5)))
        sns.heatmap(
            matrix_slice,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=selected_terms,
            yticklabels=doc_indices,
            ax=ax,
        )
        ax.set_title(f"DTM Heatmap ({max_docs} Docs x {max_terms} Terms)")
        ax.set_xlabel("Terms")
        ax.set_ylabel("Documents")
        plt.tight_layout()

        session.pending_figure = fig

        result_id = session.next_result_id("dtm_heatmap")
        summary = {
            "result_id": result_id,
            "sliced_matrix": matrix_slice.tolist(),
            "terms": selected_terms,
            "documents": doc_indices,
            "shape": [max_docs, max_terms],
        }

        session.store_result("dtm_heatmap_tool", {"n_terms": n_terms, "n_documents": n_documents}, summary)
        return summary

    return [build_dtm_tool, term_frequency_tool, dtm_heatmap_tool]
