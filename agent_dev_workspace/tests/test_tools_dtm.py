import pytest
from agent_pipeline.session_state import SessionState
from agent_pipeline.workspace_loader import load_workspace_tools
from tools_dtm import make_tools


def test_build_dtm_tool():
    session = SessionState()
    premade_tools, _ = load_workspace_tools("premade_tools", session)
    load_dataset_tool = next(t for t in premade_tools if t.name == "load_dataset_tool")
    load_dataset_tool.invoke({
        "file_path": "agent_dev/sample_fixture.csv",
        "text_column": "text",
        "label_column": "label",
    })

    tools = make_tools(session)
    build_dtm_tool = next(t for t in tools if t.name == "build_dtm_tool")

    res = build_dtm_tool.invoke({})

    # Known Answer #4 assertions
    assert res["n_documents"] == 8
    assert res["n_terms"] == 5
    assert res["feature_names"] == ["alpha", "always", "beta", "delta", "gamma"]
    assert res["non_zero"] == 21
    assert res["total_elements"] == 40
    assert res["sparsity_pct"] == pytest.approx(47.5, abs=1e-3)

    assert session.feature_matrix is not None
    assert session.feature_matrix.shape == (8, 5)
    assert session.artifacts.get("count_vectorizer") is not None


def test_term_frequency_tool():
    session = SessionState()
    premade_tools, _ = load_workspace_tools("premade_tools", session)
    load_dataset_tool = next(t for t in premade_tools if t.name == "load_dataset_tool")
    load_dataset_tool.invoke({
        "file_path": "agent_dev/sample_fixture.csv",
        "text_column": "text",
        "label_column": "label",
    })

    tools = make_tools(session)
    build_dtm_tool = next(t for t in tools if t.name == "build_dtm_tool")
    term_frequency_tool = next(t for t in tools if t.name == "term_frequency_tool")

    build_dtm_tool.invoke({})
    res = term_frequency_tool.invoke({})

    # Known Answer #14 assertions
    freqs = res["term_frequencies"]
    assert freqs["alpha"] == 6
    assert freqs["always"] == 7
    assert freqs["beta"] == 3
    assert freqs["delta"] == 4
    assert freqs["gamma"] == 7


def test_dtm_heatmap_tool():
    session = SessionState()
    premade_tools, _ = load_workspace_tools("premade_tools", session)
    load_dataset_tool = next(t for t in premade_tools if t.name == "load_dataset_tool")
    load_dataset_tool.invoke({
        "file_path": "agent_dev/sample_fixture.csv",
        "text_column": "text",
        "label_column": "label",
    })

    tools = make_tools(session)
    build_dtm_tool = next(t for t in tools if t.name == "build_dtm_tool")
    dtm_heatmap_tool = next(t for t in tools if t.name == "dtm_heatmap_tool")

    build_dtm_tool.invoke({})

    # Known Answer #21 assertions (Full matrix max cutoff)
    res_full = dtm_heatmap_tool.invoke({"n_terms": 20, "n_documents": 20})
    assert res_full["shape"] == [8, 5]
    assert res_full["terms"] == ["alpha", "always", "beta", "delta", "gamma"]
    expected_full_matrix = [
        [3, 1, 1, 0, 0],
        [2, 1, 1, 0, 0],
        [1, 1, 1, 0, 0],
        [0, 1, 0, 1, 3],
        [0, 1, 0, 1, 2],
        [0, 1, 0, 1, 1],
        [0, 1, 0, 1, 1],
        [0, 0, 0, 0, 0],
    ]
    assert res_full["sliced_matrix"] == expected_full_matrix
    assert session.pending_figure is not None

    # Known Answer #21 assertions (Specific 3x2 slice)
    res_slice = dtm_heatmap_tool.invoke({"n_terms": 2, "n_documents": 3})
    assert res_slice["shape"] == [3, 2]
    assert res_slice["sliced_matrix"] == [[3, 1], [2, 1], [1, 1]]
