from typing import Literal, Optional
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from langchain_core.tools import tool
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import LabelBinarizer


def make_tools(session):

    @tool
    def reduce_dimensions_tool(
        method: Literal["pca", "tsne", "umap"] = "pca",
        n_components: int = 2,
        perplexity: float = 30.0,
        n_neighbors: int = 15,
        random_state: Optional[int] = 42,
    ) -> dict:
        """Reduces the dimensionality of session.feature_matrix using PCA, t-SNE, or UMAP,
        and generates a scatter plot set on session.pending_figure.

        Args:
            method: The reduction method to use ("pca", "tsne", or "umap").
            n_components: Number of target dimensions (typically 2).
            perplexity: Perplexity parameter for t-SNE (used when method="tsne").
            n_neighbors: Number of neighbors for UMAP (used when method="umap").
            random_state: Random seed for reproducibility.

        Returns:
            Dict containing result summary, method used, and coordinate metadata.
        """
        if session.feature_matrix is None:
            return {
                "error": "No feature matrix found in session. Please run build_dtm_tool first."
            }

        X = session.feature_matrix
        if hasattr(X, "toarray"):
            X_dense = X.toarray()
        else:
            X_dense = X

        if method == "pca":
            reducer = PCA(
                n_components=n_components, 
                random_state=random_state
            )
            coords = reducer.fit_transform(X_dense)
            explained_variance = (
                reducer.explained_variance_ratio_.tolist()
            )
        elif method == "tsne":
            reducer = TSNE(
                n_components=n_components,
                perplexity=perplexity,
                random_state=random_state,
                init="random"
            )
            coords = reducer.fit_transform(X_dense)
            explained_variance = None
        elif method == "umap":
            import umap

            reducer = umap.UMAP(
                n_components=n_components,
                n_neighbors=n_neighbors,
                random_state=random_state,
                n_jobs=1
            )
            
            coords = reducer.fit_transform(X_dense)
            explained_variance = None
        else:
            return {"error": f"Unsupported reduction method: {method}"}

        # Store reduced coordinates in session artifacts
        session.artifacts["reduced_coordinates"] = coords

        # Generate scatter plot as required by spec
        fig, ax = plt.subplots(figsize=(8, 6))
        categories = (
            session.dataframe["category_name"]
            if session.dataframe is not None
            and "category_name" in session.dataframe.columns
            else None
        )

        if categories is not None:
            unique_cats = categories.unique()
            for cat in unique_cats:
                idx = categories == cat
                ax.scatter(
                    coords[idx, 0],
                    coords[idx, 1],
                    label=str(cat),
                    alpha=0.7,
                )
            ax.legend()
        else:
            ax.scatter(coords[:, 0], coords[:, 1], alpha=0.7)

        ax.set_title(f"Dimensionality Reduction ({method.upper()})")
        ax.set_xlabel("Component 1")
        ax.set_ylabel("Component 2")
        fig.tight_layout()

        # Set pending figure for the chat widget
        session.pending_figure = fig

        result_id = session.next_result_id("reduce_dimensions")
        summary = {
            "result_id": result_id,
            "method": method,
            "n_components": n_components,
            "n_samples": coords.shape[0],
            "explained_variance_ratio": explained_variance,
            "coordinates": coords.tolist(),
        }

        session.store_result("reduce_dimensions_tool", {"method": method}, summary)
        return summary

    @tool
    def binarize_labels_tool() -> dict:
        """Binarizes document category labels into a one-hot encoded matrix.

        Reads 'category_name' (or falls back to 'category') from session.dataframe
        without mutating the working DataFrame. Handles 2-class binary edge cases
        to always produce a 2D matrix of shape (N, num_classes).

        Returns:
            Dict containing result_id, column, classes, n_samples, binarized_shape,
            and binarized_labels.
        """
        if session.dataframe is None:
            return {"error": "No dataframe found in session. Please load a dataset first."}

        df = session.dataframe
        if "category_name" in df.columns:
            target_col = "category_name"
        elif "category" in df.columns:
            target_col = "category"
        else:
            return {"error": "Neither 'category_name' nor 'category' column exists in session.dataframe."}

        labels = df[target_col].values
        lb = LabelBinarizer()
        binarized = lb.fit_transform(labels)

        # Handle 2-class edge case where sklearn LabelBinarizer returns shape (N, 1)
        if binarized.ndim == 1 or binarized.shape[1] == 1:
            if len(lb.classes_) == 2:
                binarized = np.hstack([1 - binarized, binarized])

        classes = [str(c) for c in lb.classes_]

        session.artifacts["binarized_labels"] = binarized
        session.artifacts["binarizer_classes"] = classes

        result_id = session.next_result_id("binarize_labels")
        summary = {
            "result_id": result_id,
            "column": target_col,
            "classes": classes,
            "n_samples": int(binarized.shape[0]),
            "binarized_shape": list(binarized.shape),
            "binarized_labels": binarized.tolist(),
        }

        session.store_result("binarize_labels_tool", {}, summary)
        return summary

    return [reduce_dimensions_tool, binarize_labels_tool]
