import pytest
from agent_pipeline.session_state import SessionState
from agent_pipeline.workspace_loader import load_workspace_tools
from tools_dtm import make_tools as make_dtm_tools
from tools_filtering import make_tools as make_filtering_tools


def test_variance_filter_tool():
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

    filtering_tools = make_filtering_tools(session)
    variance_filter_tool = next(t for t in filtering_tools if t.name == "variance_filter_tool")

    res = variance_filter_tool.invoke({"threshold": 0.15})

    # Known Answer #5 assertions
    assert res["kept_count"] == 4
    assert res["removed_count"] == 1
    assert "always" in res["removed_terms"]
    assert set(res["kept_terms"]) == {"alpha", "beta", "delta", "gamma"}

    # Verify full_report dataframe in stored result
    result_id = res["result_id"]
    stored = session.results_store[result_id]
    report_df = stored["full_report"]

    assert report_df.columns[0] == "term"
    assert report_df.columns[1] == "variance"

    # Verify individual term variances
    var_dict = dict(zip(report_df["term"], report_df["variance"]))
    assert var_dict["alpha"] == pytest.approx(1.1875, abs=1e-3)
    assert var_dict["gamma"] == pytest.approx(1.109375, abs=1e-3)
    assert var_dict["delta"] == pytest.approx(0.25, abs=1e-3)
    assert var_dict["beta"] == pytest.approx(0.234375, abs=1e-3)
    assert var_dict["always"] == pytest.approx(0.109375, abs=1e-3)


def test_pearson_filter_tool():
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

    filtering_tools = make_filtering_tools(session)
    pearson_filter_tool = next(t for t in filtering_tools if t.name == "pearson_filter_tool")

    res = pearson_filter_tool.invoke({"target_class": "catB", "threshold": 0.0})

    # Known Answer #6 assertions for target_class="catB"
    corrs = res["correlations"]
    assert corrs["delta"] == pytest.approx(1.0000, abs=1e-3)
    assert corrs["gamma"] == pytest.approx(0.8307, abs=1e-3)
    assert corrs["always"] == pytest.approx(0.3780, abs=1e-3)
    assert corrs["alpha"] == pytest.approx(-0.6882, abs=1e-3)
    assert corrs["beta"] == pytest.approx(-0.7746, abs=1e-3)

    # Verify report_df structure
    result_id = res["result_id"]
    stored = session.results_store[result_id]
    report_df = stored["full_report"]

    assert report_df.columns[0] == "term"
    assert report_df.columns[1] == "pearson_r"


def test_spearman_filter_tool():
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

    filtering_tools = make_filtering_tools(session)
    spearman_filter_tool = next(t for t in filtering_tools if t.name == "spearman_filter_tool")

    res = spearman_filter_tool.invoke({"target_class": "catB", "threshold": 0.0})

    # Known Answer #6 assertions for Spearman r with target_class="catB"
    corrs = res["correlations"]
    assert corrs["delta"] == pytest.approx(1.0000, abs=1e-3)
    assert corrs["gamma"] == pytest.approx(0.9363, abs=1e-3)
    assert corrs["always"] == pytest.approx(0.3780, abs=1e-3)
    assert corrs["alpha"] == pytest.approx(-0.7500, abs=1e-3)
    assert corrs["beta"] == pytest.approx(-0.7746, abs=1e-3)

    # Verify report_df structure
    result_id = res["result_id"]
    stored = session.results_store[result_id]
    report_df = stored["full_report"]

    assert report_df.columns[0] == "term"
    assert report_df.columns[1] == "spearman_r"
