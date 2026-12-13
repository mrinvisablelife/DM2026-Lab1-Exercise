import os
import tempfile
from typing import Dict, Any, List, Optional, Literal
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from langchain_core.tools import tool
import PAMI.extras.convert.DF2DB as db_converter


def make_tools(session):
    """Factory function that creates and returns pattern mining tools bound to the session."""

    @tool
    def mine_patterns_tool(
        category_name: str,
        filtering_method: Literal["variance", "tfidf", "term_frequency"],
        algorithm: Literal["fpgrowth", "topk", "maxfpgrowth"] = "fpgrowth",
        min_sup: Optional[int] = None,
        k: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Mine frequent word co-occurrence patterns for a specific category using PAMI algorithms.

        Args:
            category_name: The category to filter documents by and mine patterns for.
            filtering_method: Per-category vocabulary filtering approach ('variance', 'tfidf', or 'term_frequency').
            algorithm: PAMI mining algorithm to use ('fpgrowth', 'topk', or 'maxfpgrowth'). Defaults to 'fpgrowth'.
            min_sup: Minimum support threshold (integer count). Required for 'fpgrowth' and 'maxfpgrowth'.
            k: Top-K patterns count. Required for 'topk'.

        Returns:
            Dict containing result_id, category_name, filtering_method, algorithm, pattern_count, and patterns list.
        """
        if session.dataframe is None:
            return {"status": "error", "message": "No dataframe loaded in session."}

        df = session.dataframe
        if "category_name" not in df.columns or "text" not in df.columns:
            return {"status": "error", "message": "Dataframe missing required 'category_name' or 'text' columns."}

        # Step 1: Filter to target category and drop empty texts
        cat_df = df[df["category_name"] == category_name]
        if cat_df.empty:
            return {"status": "error", "message": f"No documents found for category '{category_name}'."}

        texts = cat_df["text"].dropna().tolist()
        texts = [t for t in texts if t.strip()]

        if not texts:
            result_id = session.next_result_id("mine_patterns")
            summary = {
                "result_id": result_id,
                "category_name": category_name,
                "filtering_method": filtering_method,
                "algorithm": algorithm,
                "pattern_count": 0,
                "patterns": [],
                "note": "no valid non-empty text documents found in category",
            }
            session.store_result("mine_patterns_tool", {"category_name": category_name}, summary)
            return summary

        # Fit category-local vectorizer with English stopwords removed
        vectorizer = CountVectorizer(stop_words="english")
        try:
            X = vectorizer.fit_transform(texts)
        except ValueError:
            # Vocabulary empty after stopword removal
            result_id = session.next_result_id("mine_patterns")
            summary = {
                "result_id": result_id,
                "category_name": category_name,
                "filtering_method": filtering_method,
                "algorithm": algorithm,
                "pattern_count": 0,
                "patterns": [],
                "note": "no terms survived stopword removal",
            }
            session.store_result("mine_patterns_tool", {"category_name": category_name}, summary)
            return summary

        feature_names = np.array(vectorizer.get_feature_names_out())
        X_dense = X.toarray()

        if X_dense.shape[1] == 0:
            result_id = session.next_result_id("mine_patterns")
            summary = {
                "result_id": result_id,
                "category_name": category_name,
                "filtering_method": filtering_method,
                "algorithm": algorithm,
                "pattern_count": 0,
                "patterns": [],
                "note": "no terms survived filtering",
            }
            session.store_result("mine_patterns_tool", {"category_name": category_name}, summary)
            return summary

        # Step 2: Vocabulary filtering
        if filtering_method == "variance":
            scores = np.var(X_dense, axis=0, ddof=0)
            low, high = np.percentile(scores, 5), np.percentile(scores, 95)
            kept_indices = np.where((scores > low) & (scores < high))[0]
        elif filtering_method == "term_frequency":
            scores = np.sum(X_dense, axis=0)
            low, high = np.percentile(scores, 5), np.percentile(scores, 95)
            kept_indices = np.where((scores > low) & (scores < high))[0]
        elif filtering_method == "tfidf":
            tfidf_transformer = TfidfTransformer()
            X_tfidf = tfidf_transformer.fit_transform(X_dense).toarray()
            scores = np.mean(X_tfidf, axis=0)
            p20 = np.percentile(scores, 20)
            kept_indices = np.where(scores >= p20)[0]
        else:
            return {"status": "error", "message": f"Unknown filtering method '{filtering_method}'."}

        # Step 3: Handle 0 terms surviving
        if len(kept_indices) == 0:
            result_id = session.next_result_id("mine_patterns")
            summary = {
                "result_id": result_id,
                "category_name": category_name,
                "filtering_method": filtering_method,
                "algorithm": algorithm,
                "pattern_count": 0,
                "patterns": [],
                "note": "no terms survived filtering",
            }
            session.store_result("mine_patterns_tool", {"category_name": category_name}, summary)
            return summary

        kept_terms = feature_names[kept_indices]
        filtered_X = X_dense[:, kept_indices]

        # Step 4: Convert surviving terms into transactional database via PAMI DF2DB helper
        binary_df = pd.DataFrame(filtered_X, columns=kept_terms)

        with tempfile.NamedTemporaryFile(mode="w", delete=False, suffix=".txt") as temp_db:
            temp_db_path = temp_db.name

        output_file = temp_db_path + "_out.txt"

        try:
            converter = db_converter.DF2DB(binary_df)
            converter.convert2TransactionalDatabase(temp_db_path, ">=", 1)

            # Mine transactional database with selected PAMI algorithm using .mine()
            if algorithm == "fpgrowth":
                if min_sup is None:
                    return {"status": "error", "message": "min_sup is required for algorithm 'fpgrowth'."}
                from PAMI.frequentPattern.basic import FPGrowth
                obj = FPGrowth.FPGrowth(iFile=temp_db_path, minSup=min_sup, sep="\t")
                obj.mine()
                obj.save(output_file)

            elif algorithm == "topk":
                if k is None:
                    return {"status": "error", "message": "k is required for algorithm 'topk'."}
                from PAMI.frequentPattern.topk import FAE
                obj = FAE.FAE(iFile=temp_db_path, k=k, sep="\t")
                obj.mine()
                obj.save(output_file)

            elif algorithm == "maxfpgrowth":
                if min_sup is None:
                    return {"status": "error", "message": "min_sup is required for algorithm 'maxfpgrowth'."}
                from PAMI.frequentPattern.maximal import MaxFPGrowth
                obj = MaxFPGrowth.MaxFPGrowth(iFile=temp_db_path, minSup=min_sup, sep="\t")
                obj.mine()
                obj.save(output_file)

            else:
                return {"status": "error", "message": f"Unknown algorithm '{algorithm}'."}

            # Step 5: Parse patterns output file
            patterns = []
            if os.path.exists(output_file):
                with open(output_file, "r") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        parts = line.split(":")
                        if len(parts) >= 2:
                            itemset = parts[0].strip().split("\t")
                            try:
                                sup = float(parts[1].strip())
                                sup = int(sup) if sup.is_integer() else sup
                            except ValueError:
                                sup = parts[1].strip()
                            patterns.append({"pattern": itemset, "support": sup})
        finally:
            if os.path.exists(temp_db_path):
                os.remove(temp_db_path)
            if os.path.exists(output_file):
                os.remove(output_file)

        # Store artifact and result
        artifact_key = f"patterns_{category_name}_{filtering_method}_{algorithm}"
        session.artifacts[artifact_key] = patterns

        result_id = session.next_result_id("mine_patterns")
        summary = {
            "result_id": result_id,
            "category_name": category_name,
            "filtering_method": filtering_method,
            "algorithm": algorithm,
            "pattern_count": len(patterns),
            "patterns": patterns,
        }

        session.store_result("mine_patterns_tool", {"category_name": category_name}, summary)
        return summary

    return [mine_patterns_tool]
