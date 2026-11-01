import os
from typing import Dict, Any, List
import pandas as pd
import nltk
import matplotlib.pyplot as plt
import seaborn as sns
from langchain_core.tools import tool

# Ensure necessary NLTK resource is downloaded quietly
try:
    nltk.data.find("tokenizers/punkt")
except LookupError:
    nltk.download("punkt", quiet=True)
try:
    nltk.data.find("tokenizers/punkt_tab")
except LookupError:
    nltk.download("punkt_tab", quiet=True)


def make_tools(session):
    """Factory function that creates and returns data manipulation tools bound to the session."""

    @tool
    def tokenize_tool() -> Dict[str, Any]:
        """Tokenize text in session.dataframe into unigrams using NLTK word_tokenize.

        Lowercases the text consistent with CountVectorizer standard preprocessing,
        tokenizes each document, updates session.dataframe['unigrams'], stores token lists
        in session.artifacts['tokens'], and records the result.

        Returns:
            Dict containing result_id, n_documents, and sample_tokens.
        """
        if session.dataframe is None:
            return {"status": "error", "message": "No dataset loaded in session."}

        tokens_list = []
        for text in session.dataframe["text"]:
            if pd.isna(text) or not str(text).strip():
                tokens_list.append([])
            else:
                tokens = nltk.word_tokenize(str(text).lower())
                tokens_list.append(tokens)

        session.dataframe["unigrams"] = tokens_list
        session.artifacts["tokens"] = tokens_list

        result_id = session.next_result_id("tokenize")
        summary = {
            "result_id": result_id,
            "n_documents": len(tokens_list),
            "sample_tokens": tokens_list[:3] if tokens_list else [],
        }

        session.store_result("tokenize_tool", {}, summary)
        return summary

    @tool
    def list_files_tool(subdirectory: str = ".") -> Dict[str, Any]:
        """List files and directories in the specified subdirectory.

        Args:
            subdirectory: Relative path to list (defaults to current directory ".").

        Returns:
            Dict containing result_id, subdirectory, directories, files, and total count.
        """
        target_path = os.path.abspath(subdirectory)
        if not os.path.exists(target_path):
            return {"status": "error", "message": f"Path '{subdirectory}' does not exist."}
        if not os.path.isdir(target_path):
            return {"status": "error", "message": f"Path '{subdirectory}' is not a directory."}

        entries = sorted(os.listdir(target_path))
        directories = [e for e in entries if os.path.isdir(os.path.join(target_path, e))]
        files = [e for e in entries if os.path.isfile(os.path.join(target_path, e))]

        result_id = session.next_result_id("list_files")
        summary = {
            "result_id": result_id,
            "subdirectory": subdirectory,
            "directories": directories,
            "files": files,
            "count": len(entries),
        }

        session.store_result("list_files_tool", {"subdirectory": subdirectory}, summary)
        return summary

    @tool
    def inspect_data_tool(n: int = 5) -> Dict[str, Any]:
        """Peek at the first n rows of the working DataFrame in session.

        Args:
            n: Number of rows to inspect (defaults to 5).

        Returns:
            Dict containing result_id, n_rows_requested, total_rows, columns, and sample rows (head).
        """
        if session.dataframe is None:
            return {"status": "error", "message": "No dataset loaded in session."}

        df = session.dataframe
        sample_rows = df.head(n).to_dict(orient="records")

        result_id = session.next_result_id("inspect_data")
        summary = {
            "result_id": result_id,
            "n_rows_requested": n,
            "total_rows": len(df),
            "columns": list(df.columns),
            "head": sample_rows,
        }

        session.store_result("inspect_data_tool", {"n": n}, summary)
        return summary

    @tool
    def check_missing_tool() -> Dict[str, Any]:
        """Check for missing, empty, or dummy null text values in session.dataframe.

        Identifies true NaNs, empty whitespace strings, and literal dummy strings like
        'None', 'NaN', 'null', or '<NA>'.

        Returns:
            Dict containing result_id, total_documents, missing_count, and missing_indices.
        """
        if session.dataframe is None:
            return {"status": "error", "message": "No dataset loaded in session."}

        df = session.dataframe
        missing_indices = []
        dummy_null_strings = {"none", "nan", "null", "<na>"}

        for idx, text in enumerate(df["text"]):
            if pd.isna(text):
                missing_indices.append(idx)
            else:
                s = str(text).strip()
                if not s or s.lower() in dummy_null_strings:
                    missing_indices.append(idx)

        result_id = session.next_result_id("check_missing")
        summary = {
            "result_id": result_id,
            "total_documents": len(df),
            "missing_count": len(missing_indices),
            "missing_indices": missing_indices,
        }

        session.store_result("check_missing_tool", {}, summary)
        return summary

    @tool
    def check_duplicates_tool(drop: bool = False) -> Dict[str, Any]:
        """Check for and optionally drop duplicate text documents in session.dataframe.

        Args:
            drop: If True, drops ALL copies of duplicated rows (using keep=False) from session.dataframe.

        Returns:
            Dict containing result_id, duplicate_count, dropped status, and remaining_documents.
        """
        if session.dataframe is None:
            return {"status": "error", "message": "No dataset loaded in session."}

        df = session.dataframe
        dup_mask = df.duplicated(subset=["text"], keep=False)
        duplicate_count = int(dup_mask.sum())

        if drop and duplicate_count > 0:
            session.dataframe = df[~dup_mask].reset_index(drop=True)
            dropped = True
        else:
            dropped = False

        result_id = session.next_result_id("check_duplicates")
        summary = {
            "result_id": result_id,
            "duplicate_count": duplicate_count,
            "dropped": dropped,
            "remaining_documents": len(session.dataframe),
        }

        session.store_result("check_duplicates_tool", {"drop": drop}, summary)
        return summary

    @tool
    def sample_data_tool(n: int, random_state: int = 42) -> Dict[str, Any]:
        """Subsample the working DataFrame in session.dataframe.

        Args:
            n: Number of documents to sample (required).
            random_state: Seed for random number generator for reproducibility (defaults to 42).

        Returns:
            Dict containing result_id, n_requested, sampled_count, and sampled_indices.
        """
        if session.dataframe is None:
            return {"status": "error", "message": "No dataset loaded in session."}

        df = session.dataframe
        sample_size = min(n, len(df))
        sampled_df = df.sample(n=sample_size, random_state=random_state)
        sampled_indices = sampled_df.index.tolist()

        session.dataframe = sampled_df.reset_index(drop=True)

        result_id = session.next_result_id("sample_data")
        summary = {
            "result_id": result_id,
            "n_requested": n,
            "sampled_count": sample_size,
            "sampled_indices": sampled_indices,
        }

        session.store_result("sample_data_tool", {"n": n, "random_state": random_state}, summary)
        return summary

    @tool
    def describe_data_tool() -> Dict[str, Any]:
        """Compute text length statistics overall and per category, and build a box plot figure.

        Calculates text character lengths, computes standard descriptive statistics (count, mean,
        std, min, quartiles, max), generates a boxplot grouped by category_name assigned to
        session.pending_figure, and stores the results.

        Returns:
            Dict containing result_id, overall_stats, and by_category_stats.
        """
        if session.dataframe is None:
            return {"status": "error", "message": "No dataset loaded in session."}

        df = session.dataframe
        df["text_length"] = df["text"].apply(lambda x: len(str(x)) if pd.notna(x) else 0)

        # Overall describe
        overall_desc = df["text_length"].describe().to_dict()

        # Per-category describe
        by_cat_stats = {}
        cat_col = "category_name" if "category_name" in df.columns else "category"
        if cat_col in df.columns:
            for cat, group in df.groupby(cat_col):
                by_cat_stats[str(cat)] = group["text_length"].describe().to_dict()

        # Build boxplot figure
        fig, ax = plt.subplots(figsize=(6, 4))
        if cat_col in df.columns:
            sns.boxplot(data=df, x=cat_col, y="text_length", ax=ax)
            ax.set_title("Document Text Length by Category")
            ax.set_xlabel("Category")
            ax.set_ylabel("Text Length (characters)")
        else:
            sns.boxplot(y=df["text_length"], ax=ax)
            ax.set_title("Document Text Length Distribution")
            ax.set_ylabel("Text Length (characters)")

        plt.tight_layout()
        session.pending_figure = fig

        result_id = session.next_result_id("describe_data")
        summary = {
            "result_id": result_id,
            "overall_stats": overall_desc,
            "by_category_stats": by_cat_stats,
        }

        session.store_result("describe_data_tool", {}, summary)
        return summary

    return [
        tokenize_tool,
        list_files_tool,
        inspect_data_tool,
        check_missing_tool,
        check_duplicates_tool,
        sample_data_tool,
        describe_data_tool,
    ]
