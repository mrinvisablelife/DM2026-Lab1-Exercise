import pytest
import numpy as np
from agent_pipeline.session_state import SessionState
from agent_pipeline.workspace_loader import load_workspace_tools
from tools_dtm import make_tools as make_dtm_tools
from tools_reduction import make_tools as make_reduction_tools


def test_reduce_dimensions_tool_pca_known_answer_7():
    session = SessionState()
    premade_tools, _ = load_workspace_tools("premade_tools", session)
    load_dataset_tool = next(t for t in premade_tools if t.name == "load_dataset_tool")
    load_dataset_tool.invoke({
        "file_path": "agent_dev/sample_fixture.csv",
        "text_column": "text",
        "label_column": "label",
    })

    dtm_tools = make_dtm_tools(session)
    build_dtm_tool = next(t for t in dtm_tools if t.name == "build_dtm_tool")
    build_dtm_tool.invoke({})

    reduction_tools = make_reduction_tools(session)
    reduce_dimensions_tool = next(t for t in reduction_tools if t.name == "reduce_dimensions_tool")

    res = reduce_dimensions_tool.invoke({"method": "pca", "n_components": 2})

    # Known Answer #7 assertions for PCA
    assert res["method"] == "pca"
    assert session.pending_figure is not None  # Plotting requirement check

    coords = np.array(res["coordinates"])
    expected_doc0 = np.array([2.3669, 0.8871])
    assert np.allclose(coords[0], expected_doc0, atol=1e-3)

    explained = res["explained_variance_ratio"]
    assert explained[0] == pytest.approx(0.7532, abs=1e-3)
    assert explained[1] == pytest.approx(0.1965, abs=1e-3)


def test_reduce_dimensions_tool_tsne_known_answer_8():
    session = SessionState()
    premade_tools, _ = load_workspace_tools("premade_tools", session)
    load_dataset_tool = next(t for t in premade_tools if t.name == "load_dataset_tool")
    load_dataset_tool.invoke({
        "file_path": "agent_dev/sample_fixture.csv",
        "text_column": "text",
        "label_column": "label",
    })

    dtm_tools = make_dtm_tools(session)
    build_dtm_tool = next(t for t in dtm_tools if t.name == "build_dtm_tool")
    build_dtm_tool.invoke({})

    reduction_tools = make_reduction_tools(session)
    reduce_dimensions_tool = next(t for t in reduction_tools if t.name == "reduce_dimensions_tool")

    res = reduce_dimensions_tool.invoke({
        "method": "tsne",
        "perplexity": 2,
        "random_state": 42,
    })

    assert res["method"] == "tsne"
    assert session.pending_figure is not None

    coords = np.array(res["coordinates"])
    assert coords.shape == (8, 2)


def test_reduce_dimensions_tool_umap_known_answer_9():
    session = SessionState()
    premade_tools, _ = load_workspace_tools("premade_tools", session)
    load_dataset_tool = next(t for t in premade_tools if t.name == "load_dataset_tool")
    load_dataset_tool.invoke({
        "file_path": "agent_dev/sample_fixture.csv",
        "text_column": "text",
        "label_column": "label",
    })

    dtm_tools = make_dtm_tools(session)
    build_dtm_tool = next(t for t in dtm_tools if t.name == "build_dtm_tool")
    build_dtm_tool.invoke({})

    reduction_tools = make_reduction_tools(session)
    reduce_dimensions_tool = next(t for t in reduction_tools if t.name == "reduce_dimensions_tool")

    res = reduce_dimensions_tool.invoke({
        "method": "umap",
        "n_neighbors": 3,
        "random_state": 42,
    })

    assert res["method"] == "umap"
    assert session.pending_figure is not None

    coords = np.array(res["coordinates"])
    expected_doc0 = np.array([6.6811, -6.8218])
    assert np.allclose(coords[0], expected_doc0, atol=1e-1)


def test_binarize_labels_tool():
    session = SessionState()
    premade_tools, _ = load_workspace_tools("premade_tools", session)
    load_dataset_tool = next(t for t in premade_tools if t.name == "load_dataset_tool")
    load_dataset_tool.invoke({
        "file_path": "agent_dev/sample_fixture.csv",
        "text_column": "text",
        "label_column": "label",
    })

    reduction_tools = make_reduction_tools(session)
    binarize_labels_tool = next(t for t in reduction_tools if t.name == "binarize_labels_tool")

    res = binarize_labels_tool.invoke({})

    assert "result_id" in res
    assert res["column"] in ["category_name", "category"]
    assert set(res["classes"]) == {"catA", "catB"}
    assert res["n_samples"] == 8
    assert res["binarized_shape"] == [8, 2]

    binarized = np.array(res["binarized_labels"])
    assert binarized.shape == (8, 2)
    # Each row must sum to 1 (one-hot encoding)
    assert np.all(binarized.sum(axis=1) == 1)

    # Check artifact storage
    assert "binarized_labels" in session.artifacts
    assert session.artifacts["binarized_labels"].shape == (8, 2)
