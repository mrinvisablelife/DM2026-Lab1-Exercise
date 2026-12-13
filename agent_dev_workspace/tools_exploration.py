import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from langchain_core.tools import tool
from sklearn.metrics.pairwise import cosine_similarity


def make_tools(session):

    @tool
    def cosine_similarity_tool(
        doc_idx1: int,
        doc_idx2: int,
    ) -> dict:
        """Computes the cosine similarity between two documents in session.feature_matrix.

        Handles empty or zero-count document vectors safely by returning 0.0
        similarity without causing division-by-zero errors.

        Args:
            doc_idx1: Index of the first document (row index in feature_matrix).
            doc_idx2: Index of the second document (row index in feature_matrix).

        Returns:
            Dict containing result_id, doc_idx1, doc_idx2, and similarity score.
        """
        if session.feature_matrix is None:
            return {
                "error": "No feature matrix found in session. Please run build_dtm_tool first."
            }

        X = session.feature_matrix
        n_docs = X.shape[0]

        if doc_idx1 < 0 or doc_idx1 >= n_docs:
            return {"error": f"doc_idx1 {doc_idx1} is out of bounds for matrix with {n_docs} documents."}
        if doc_idx2 < 0 or doc_idx2 >= n_docs:
            return {"error": f"doc_idx2 {doc_idx2} is out of bounds for matrix with {n_docs} documents."}

        v1 = X[doc_idx1]
        v2 = X[doc_idx2]

        if hasattr(v1, "toarray"):
            v1_arr = v1.toarray().ravel()
            v2_arr = v2.toarray().ravel()
        else:
            v1_arr = np.asarray(v1).ravel()
            v2_arr = np.asarray(v2).ravel()

        norm1 = np.linalg.norm(v1_arr)
        norm2 = np.linalg.norm(v2_arr)

        # Safeguard against division by zero for zero-norm vectors (e.g. empty text rows)
        if norm1 == 0.0 or norm2 == 0.0:
            similarity = 0.0
        else:
            similarity = float(cosine_similarity(v1_arr.reshape(1, -1), v2_arr.reshape(1, -1))[0, 0])

        result_id = session.next_result_id("cosine_similarity")
        summary = {
            "result_id": result_id,
            "doc_idx1": doc_idx1,
            "doc_idx2": doc_idx2,
            "similarity": float(similarity),
        }

        session.store_result(
            "cosine_similarity_tool",
            {"doc_idx1": doc_idx1, "doc_idx2": doc_idx2},
            summary,
        )
        return summary

    @tool
    def feature_correlation_matrix_tool(
        top_k: int = 20,
    ) -> dict:
        """Computes the Pearson correlation matrix over the top-variance terms in session.feature_matrix
        and generates an annotated heatmap set on session.pending_figure.

        Efficiently computes column variances directly on sparse matrices before
        slicing, avoiding dense memory overhead for large vocabularies.

        Args:
            top_k: Maximum number of top variance terms to include (default: 20).

        Returns:
            Dict containing result_id, top_terms, correlation_matrix, and n_terms.
        """
        if session.feature_matrix is None or session.feature_names is None:
            return {
                "error": "No feature matrix or feature names found in session. Please run build_dtm_tool first."
            }

        X = session.feature_matrix
        feature_names = np.array(session.feature_names)

        # Compute column variances without dense conversion to avoid Out-Of-Memory issues
        if hasattr(X, "power") and hasattr(X, "mean"):
            # Sparse matrix variance calculation: Var(X) = E[X^2] - (E[X])^2
            mean = np.asarray(X.mean(axis=0)).ravel()
            mean_sq = np.asarray(X.power(2).mean(axis=0)).ravel()
            variances = mean_sq - np.square(mean)
        else:
            X_dense = np.asarray(X)
            variances = np.var(X_dense, axis=0)

        # Sort terms by variance descending
        sorted_indices = np.argsort(variances)[::-1]
        k = min(top_k, len(feature_names))
        top_indices = sorted_indices[:k]

        # Slice ONLY the top_k columns before converting to dense
        selected_X_sparse = X[:, top_indices]
        if hasattr(selected_X_sparse, "toarray"):
            selected_X = selected_X_sparse.toarray()
        else:
            selected_X = np.asarray(selected_X_sparse)

        selected_terms = feature_names[top_indices].tolist()

        # Compute Pearson correlation matrix across top_k terms
        corr_matrix = np.corrcoef(selected_X, rowvar=False)

        # Handle edge case where corrcoef returns a scalar (1 term)
        if np.ndim(corr_matrix) == 0:
            corr_matrix = np.array([[float(corr_matrix)]])

        # Replace potential NaNs with 0.0
        corr_matrix = np.nan_to_num(corr_matrix, nan=0.0)

        # Plot correlation heatmap
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(
            corr_matrix,
            annot=True,
            fmt=".2f",
            xticklabels=selected_terms,
            yticklabels=selected_terms,
            cmap="coolwarm",
            ax=ax,
        )
        ax.set_title(f"Feature Correlation Matrix (Top-{k} Terms by Variance)")
        fig.tight_layout()

        session.pending_figure = fig

        result_id = session.next_result_id("feature_correlation")
        summary = {
            "result_id": result_id,
            "top_terms": selected_terms,
            "correlation_matrix": corr_matrix.tolist(),
            "n_terms": k,
        }

        session.store_result(
            "feature_correlation_matrix_tool",
            {"top_k": top_k},
            summary,
        )
        return summary

    return [cosine_similarity_tool, feature_correlation_matrix_tool]
