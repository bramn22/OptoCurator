"""WP5 verification tests: Focused unit column (header, probability bar chart, KDE grid, actions & Undo/Redo/Unassign)."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
from PyQt6.QtCore import QPointF, Qt
from PyQt6.QtGui import QTextDocument
from PyQt6.QtTest import QTest

from optocurator.ui.theme import (
    COLOR_DIVIDER,
    COLOR_TEXT,
    FOCUSED_UNIT_HEADER_HEIGHT,
)
from optocurator.ui.view_clusters import (
    ClusterProbabilityBarWidget,
    ClusteringView,
    MarginalDistributionsWidget,
    _BoldTopClusterAxisItem,
)


def _make_view() -> ClusteringView:
    return ClusteringView(load_mock=True, start_with_clusters=True)


def _plain_html(html: str) -> str:
    doc = QTextDocument()
    doc.setHtml(html)
    return doc.toPlainText().strip()


def test_wp5_focused_unit_header_and_return_to_suggested_button(qapp, qtbot):
    """Header has 64px height, title/session labels, and '↩ Suggested unit' button + G shortcut."""
    view = _make_view()
    view.show()
    qapp.processEvents()
    qtbot.waitUntil(
        lambda: view.active_candidate is not None
        and (view._active_learning_worker is None or not view._active_learning_worker.isRunning()),
        timeout=10000,
    )

    assert view.focused_unit_header.height() == FOCUSED_UNIT_HEADER_HEIGHT == 64

    # Ensure active learning is on and we have an active candidate + another unit
    view.set_active_learning_mode(True)
    qtbot.waitUntil(
        lambda: view.active_candidate is not None
        and (view._active_learning_worker is None or not view._active_learning_worker.isRunning()),
        timeout=10000,
    )
    assert view.active_candidate is not None
    cand_gid = view.active_candidate.global_unit_id

    # Find a different unit in the pool
    all_gids = list(view._pooled_units_map.keys())
    other_gid = next(g for g in all_gids if g != cand_gid)

    # Focus the active candidate: button should be hidden
    view.select_pooled_unit(cand_gid)
    qapp.processEvents()
    rec_cand = view._pooled_units_map[cand_gid]
    assert view.lbl_focused_unit_title.text() == f"Unit {rec_cand['unit_id']}"
    assert str(rec_cand["session_id"]).split("_")[0] in view.lbl_focused_unit_session.text()
    assert view.btn_return_to_candidate.isHidden()

    # Focus a different unit while AL is ON: button becomes visible
    view.select_pooled_unit(other_gid)
    qapp.processEvents()
    rec_other = view._pooled_units_map[other_gid]
    assert view.lbl_focused_unit_title.text() == f"Unit {rec_other['unit_id']}"
    assert not view.btn_return_to_candidate.isHidden()
    assert view.btn_return_to_candidate.isEnabled()

    # Turning AL OFF hides the button even when inspecting another unit
    view.set_active_learning_mode(False)
    qapp.processEvents()
    assert view.btn_return_to_candidate.isHidden()

    # Turning AL back ON restores button visibility while focused on other_gid
    view.set_active_learning_mode(True)
    qapp.processEvents()
    assert not view.btn_return_to_candidate.isHidden()

    # Clicking the button returns to active suggestion and hides button
    view.btn_return_to_candidate.click()
    qapp.processEvents()
    assert view._current_selected_gid == cand_gid
    assert view.btn_return_to_candidate.isHidden()

    # Inspect other_gid again and press 'G' to return to active suggestion
    view.select_pooled_unit(other_gid)
    qapp.processEvents()
    assert not view.btn_return_to_candidate.isHidden()
    QTest.keyClick(view, Qt.Key.Key_G)
    qapp.processEvents()
    assert view._current_selected_gid == cand_gid
    assert view.btn_return_to_candidate.isHidden()

    view.close()


def test_wp5_cluster_probability_bar_chart_widget(qapp):
    """Probability bar chart renders all clusters in order, bolds top C<id>, formats 0-100%, tooltip, click & outline."""
    bar_widget = ClusterProbabilityBarWidget()
    bar_widget.show()
    qapp.processEvents()

    assert bar_widget.lbl_title.text() == "Cluster probability"
    assert bar_widget.lbl_threshold_legend.text() == "- - Auto-assign 85%"
    assert isinstance(bar_widget._bottom_axis, _BoldTopClusterAxisItem)

    left_ticks = bar_widget.plot_widget.getAxis("left")._tickLevels
    assert left_ticks is not None
    assert left_ticks[0] == [(0.0, "0%"), (0.5, "50%"), (1.0, "100%")]

    cluster_order = [2, 4, 0]
    probs = {0: 0.22, 2: 0.37, 4: 0.41}
    colors = {0: "#1f77b4", 2: "#ff7f0e", 4: "#2ca02c"}
    names = {0: "Alpha", 2: "Beta", 4: "Name"}

    bar_widget.set_probabilities(
        probabilities=probs,
        cluster_colors=colors,
        cluster_names=names,
        threshold=0.85,
        cluster_order=cluster_order,
    )
    qapp.processEvents()

    assert len(bar_widget.bar_items) == 3
    assert bar_widget._bar_cids == [2, 4, 0]
    assert bar_widget._bottom_axis._bold_label == "C4"

    bottom_ticks = bar_widget.plot_widget.getAxis("bottom")._tickLevels
    assert bottom_ticks is not None
    assert bottom_ticks[0] == [(0, "C2"), (1, "C4"), (2, "C0")]

    # Hover over bar index 1 (C4) -> tooltip "Name (C4): 41%"
    vb = bar_widget.plot_widget.getViewBox()
    scene_pos_c4 = vb.mapViewToScene(QPointF(1.0, 0.2))
    bar_widget._on_mouse_moved(scene_pos_c4)
    assert bar_widget.plot_widget.toolTip() == "Name (C4): 41%"

    # Hover outside bars clears tooltip
    scene_pos_empty = vb.mapViewToScene(QPointF(1.45, 0.2))
    bar_widget._on_mouse_moved(scene_pos_empty)
    assert bar_widget.plot_widget.toolTip() == ""

    # Clicking bar index 1 emits cluster_clicked(4)
    emitted = []
    bar_widget.cluster_clicked.connect(emitted.append)
    fake_click = SimpleNamespace(
        button=lambda: Qt.MouseButton.LeftButton,
        scenePos=lambda: scene_pos_c4,
    )
    bar_widget._on_mouse_clicked(fake_click)
    assert emitted == [4]

    # set_inspected_cluster applies dark COLOR_TEXT outline to that bar and COLOR_DIVIDER to others
    bar_widget.set_inspected_cluster(4)
    for cid, bar in zip(bar_widget._bar_cids, bar_widget.bar_items):
        pen_col = bar.opts["pen"].color().name().upper()
        if cid == 4:
            assert pen_col == COLOR_TEXT.upper()
        else:
            assert pen_col == COLOR_DIVIDER.upper()

    bar_widget.close()


def test_wp5_cluster_probability_bar_click_opens_inspector_in_view(qapp, qtbot):
    """Clicking a probability bar in ClusteringView opens that cluster in the inspector and outlines the bar."""
    view = _make_view()
    view.show()
    qapp.processEvents()
    qtbot.waitUntil(
        lambda: len(view.cluster_prob_bar._bar_cids) > 0
        and (view._active_learning_worker is None or not view._active_learning_worker.isRunning()),
        timeout=10000,
    )

    assert len(view.cluster_prob_bar._bar_cids) > 0
    target_idx = 0
    target_cid = view.cluster_prob_bar._bar_cids[target_idx]

    vb = view.cluster_prob_bar.plot_widget.getViewBox()
    scene_pos = vb.mapViewToScene(QPointF(float(target_idx), 0.1))
    fake_click = SimpleNamespace(
        button=lambda: Qt.MouseButton.LeftButton,
        scenePos=lambda: scene_pos,
    )
    view.cluster_prob_bar._on_mouse_clicked(fake_click)
    qapp.processEvents()

    assert view._comparison_cluster_id == target_cid
    assert view.comparison_pane.isVisible()
    pen_col = view.cluster_prob_bar.bar_items[target_idx].opts["pen"].color().name().upper()
    assert pen_col == COLOR_TEXT.upper()

    view.close()


def test_wp5_response_metrics_kde_grid_legend_lines_overlays_and_values(qapp):
    """Response metrics KDE grid shows 4 mini-plots, dynamic legend, dark unit lines, cluster overlays, and formatted values."""
    widget = MarginalDistributionsWidget()
    widget.show()
    qapp.processEvents()

    assert widget.lbl_title.text() == "Response metrics"
    assert _plain_html(widget.lbl_legend.text()) == "■ All · | Unit"
    assert list(widget.plots.keys()) == ["latency_ms", "jitter_ms", "reliability", "salt_p_value"]

    pop_df = pd.DataFrame(
        {
            "latency_ms": [4.0, 6.0, 8.0, 12.4, 15.0],
            "jitter_ms": [0.5, 0.8, 1.2, 1.8, 2.5],
            "reliability": [0.40, 0.65, 0.85, 0.90, 0.95],
            "salt_p_value": [0.002, 0.01, 0.032, 0.15, 0.50],
        }
    )
    widget.update_distributions(pop_df)

    # Set finite unit values including SALT <= 0.01 floor
    widget.set_candidate_values(
        {
            "latency_ms": 12.4,
            "jitter_ms": 1.2,
            "reliability": 0.85,
            "salt_p_value": 0.004,
        }
    )
    qapp.processEvents()

    assert widget.value_items["latency_ms"].toPlainText() == "12.4"
    assert widget.value_items["jitter_ms"].toPlainText() == "1.2"
    assert widget.value_items["reliability"].toPlainText() == "0.85"
    assert widget.value_items["salt_p_value"].toPlainText() == "≤ 0.01"

    for key, line in widget.lines.items():
        assert line.isVisible()
        pen = line.pen
        assert pen.color().name().upper() == COLOR_TEXT.upper()
        assert pen.style() == Qt.PenStyle.SolidLine

    # Test SALT > 0.01 formatting ("0.03") and NaN/None ("—")
    widget.set_candidate_values(
        {
            "latency_ms": float("nan"),
            "jitter_ms": None,
            "reliability": 0.50,
            "salt_p_value": 0.032,
        }
    )
    assert widget.value_items["latency_ms"].toPlainText() == "—"
    assert widget.value_items["jitter_ms"].toPlainText() == "—"
    assert not widget.lines["latency_ms"].isVisible()
    assert not widget.lines["jitter_ms"].isVisible()
    assert widget.value_items["salt_p_value"].toPlainText() == "0.03"

    # Cluster overlay updates legend and curves, and clear resets them
    cluster_df = pop_df.iloc[:3].copy()
    widget.update_cluster_distribution(cluster_df, color_hex="#E74C3C", cluster_name="Fast PV")
    qapp.processEvents()
    assert _plain_html(widget.lbl_legend.text()) == "■ All · ■ Fast PV · | Unit"
    for key, curve in widget.cluster_curves.items():
        x_data, y_data = curve.getData()
        assert x_data is not None and len(x_data) > 0
        assert y_data is not None and len(y_data) > 0

    widget.clear_cluster_distribution()
    qapp.processEvents()
    assert _plain_html(widget.lbl_legend.text()) == "■ All · | Unit"
    for curve in widget.cluster_curves.values():
        x_data, _ = curve.getData()
        assert x_data is None or len(x_data) == 0

    widget.close()


def test_wp5_action_row_undo_redo_and_unassign(qapp, qtbot):
    """Action row has Undo/Skip/Unassign (Save hidden), Unassign visibility tracks cluster_id>=0, Undo/Redo & Backspace work."""
    view = _make_view()
    view.show()
    qapp.processEvents()
    qtbot.waitUntil(
        lambda: (view._active_learning_worker is None or not view._active_learning_worker.isRunning())
        and view.active_candidate is not None,
        timeout=10000,
    )

    def _wait_worker_idle() -> None:
        qtbot.waitUntil(
            lambda: view._active_learning_worker is None or view._active_learning_worker.isFinished(),
            timeout=10000,
        )
        qapp.processEvents()

    assert hasattr(view, "btn_undo") and not view.btn_undo.isHidden()
    assert hasattr(view, "btn_skip_candidate") and not view.btn_skip_candidate.isHidden()
    assert hasattr(view, "btn_unassign")
    assert view.btn_save_pool.isHidden()

    # Pick an initially assigned unit and focus it -> btn_unassign is visible
    test_gid = next(
        gid for gid, rec in view._pooled_units_map.items() if int(rec.get("cluster_id", -1)) >= 0
    )
    view.select_pooled_unit(test_gid)
    qapp.processEvents()
    assert not view.btn_unassign.isHidden()
    assert view.btn_unassign.isEnabled()

    # Unassign it via unassign_focused_unit() -> cluster_id becomes -1 and btn_unassign hides
    assert view.unassign_focused_unit()
    _wait_worker_idle()
    assert view._pooled_units_map[test_gid]["cluster_id"] == -1
    assert view._unit_status_map[test_gid] == "Unassigned"
    assert view.btn_unassign.isHidden()

    # Assign to an existing cluster
    target_cid = next(iter(view._cluster_cards.keys()))
    assert view.assign_candidate_to_cluster(target_cid, unit_id=test_gid)
    _wait_worker_idle()

    assert view._pooled_units_map[test_gid]["cluster_id"] == target_cid
    assert view._unit_status_map[test_gid] == "Curated"
    assert view.btn_undo.isEnabled()

    # Focus the assigned unit -> Unassign button becomes visible and enabled
    view.select_pooled_unit(test_gid)
    qapp.processEvents()
    assert not view.btn_unassign.isHidden()
    assert view.btn_unassign.isEnabled()

    # Undo restores unassigned state AND previous focused unit
    assert view.undo()
    _wait_worker_idle()
    assert view._pooled_units_map[test_gid]["cluster_id"] == -1
    assert view._unit_status_map[test_gid] == "Unassigned"
    assert view._current_selected_gid == test_gid
    assert view.btn_unassign.isHidden()

    # Redo restores assignment
    assert view.redo()
    _wait_worker_idle()
    assert view._pooled_units_map[test_gid]["cluster_id"] == target_cid
    assert view._unit_status_map[test_gid] == "Curated"

    # Focus assigned unit and test Backspace unassigns and hides btn_unassign
    view.select_pooled_unit(test_gid)
    view.activateWindow()
    view.setFocus()
    qapp.processEvents()
    assert not view.btn_unassign.isHidden()

    QTest.keyClick(view, Qt.Key.Key_Backspace)
    qtbot.waitUntil(
        lambda: view._pooled_units_map[test_gid]["cluster_id"] == -1 and view.btn_unassign.isHidden(),
        timeout=5000,
    )
    _wait_worker_idle()
    assert view._pooled_units_map[test_gid]["cluster_id"] == -1
    assert view._unit_status_map[test_gid] == "Unassigned"
    assert view.btn_unassign.isHidden()

    view.close()


def test_wp5_marginal_kde_boundary_values_and_domain_clamping(qapp):
    """Boundary metric values stay strictly inside physical domain bounds and use tighter bandwidth than Scott's rule."""
    import pandas as pd
    import pytest
    from scipy.stats import gaussian_kde
    from optocurator.ui.view_clusters import MarginalDistributionsWidget

    widget = MarginalDistributionsWidget()
    try:
        df = pd.DataFrame(
            {
                "latency_ms": [0.0, 2.5, 5.0, 10.0, 18.0],
                "jitter_ms": [0.0, 0.5, 1.2, 2.8, 4.5],
                "reliability": [0.0, 0.25, 0.6, 0.85, 1.0],
                "salt_p_value": [0.001, 0.01, 0.05, 0.4, 1.0],
            }
        )
        widget.update_distributions(df)
        qapp.processEvents()

        expected_domains = {
            "latency_ms": (0.0, None),
            "jitter_ms": (0.0, None),
            "reliability": (0.0, 1.0),
            "salt_p_value": (-3.0, 0.0),  # log10 space for min=0.001 -> [-3.0, 0.0]
        }

        for key, (dom_lo, dom_hi) in expected_domains.items():
            vals = df[key].to_numpy(dtype=np.float64)
            pop_min, pop_max = widget._pop_bounds[key]
            assert pop_min >= dom_lo - 1e-12
            if key == "salt_p_value":
                assert pop_min == pytest.approx(-3.0)
                assert pop_max == pytest.approx(0.0)
            else:
                assert pop_min <= float(np.min(vals))
                assert pop_max >= float(np.max(vals))
            if dom_hi is not None:
                assert pop_max <= dom_hi + 1e-12

            x, y = widget.curves[key].getData()
            assert x is not None and len(x) > 2
            assert float(x[0]) == pytest.approx(pop_min)
            assert float(x[-1]) == pytest.approx(pop_max)
            assert np.all(x >= dom_lo - 1e-12)
            if dom_hi is not None:
                assert np.all(x <= dom_hi + 1e-12)
            assert np.all(np.isfinite(y))
            assert float(np.max(y)) == pytest.approx(1.0)

        # Verify _evaluate_bounded_kde produces a tighter (narrower) peak than default Scott's bandwidth
        sample = np.array([4.0, 4.4, 4.8, 5.0, 5.3, 5.7, 6.0], dtype=np.float64)
        grid = np.linspace(0.0, 15.0, 200)
        tight_dens = MarginalDistributionsWidget._evaluate_bounded_kde("latency_ms", sample, grid)
        scott_raw = gaussian_kde(sample)(grid) + gaussian_kde(sample)(-grid)
        scott_dens = scott_raw / float(np.max(scott_raw))
        assert float(np.trapezoid(tight_dens, grid)) < float(np.trapezoid(scott_dens, grid))
    finally:
        widget.close()


def test_wp5_marginal_kde_constant_boundary_values(qapp):
    """Constant boundary values produce non-degenerate ranges strictly within physical domains."""
    import pandas as pd
    from optocurator.ui.view_clusters import MarginalDistributionsWidget

    widget = MarginalDistributionsWidget()
    try:
        # Case 1: reliability == 1.0, salt_p_value == 1.0, latency_ms == 0.0, jitter_ms == 0.0
        df_hi_lo = pd.DataFrame(
            {
                "latency_ms": [0.0, 0.0, 0.0, 0.0],
                "jitter_ms": [0.0, 0.0, 0.0, 0.0],
                "reliability": [1.0, 1.0, 1.0, 1.0],
                "salt_p_value": [1.0, 1.0, 1.0, 1.0],
            }
        )
        widget.update_distributions(df_hi_lo)
        qapp.processEvents()

        for key in ("latency_ms", "jitter_ms"):
            lo, hi = widget._pop_bounds[key]
            assert hi > lo
            assert lo >= 0.0
            x, y = widget.curves[key].getData()
            assert np.all(x >= 0.0) and np.all(np.isfinite(y))

        lo, hi = widget._pop_bounds["reliability"]
        assert hi > lo
        assert 0.0 <= lo and hi <= 1.0
        x, y = widget.curves["reliability"].getData()
        assert np.all(x >= 0.0) and np.all(x <= 1.0) and np.all(np.isfinite(y))

        s_lo, s_hi = widget._pop_bounds["salt_p_value"]
        assert s_lo < s_hi <= 0.0
        sx, sy = widget.curves["salt_p_value"].getData()
        assert np.all(sx >= s_lo - 1e-12) and np.all(sx <= s_hi + 1e-12) and np.all(np.isfinite(sy))

        # Case 2: all reliability == 0.0 and salt_p_value == 0.0
        df_zero = pd.DataFrame(
            {
                "latency_ms": [5.0, 5.0, 5.0],
                "jitter_ms": [0.0, 0.0, 0.0],
                "reliability": [0.0, 0.0, 0.0],
                "salt_p_value": [0.0, 0.0, 0.0],
            }
        )
        widget.update_distributions(df_zero)
        qapp.processEvents()

        lo, hi = widget._pop_bounds["reliability"]
        assert hi > lo
        assert 0.0 <= lo and hi <= 1.0
        x, y = widget.curves["reliability"].getData()
        assert np.all(x >= 0.0) and np.all(x <= 1.0) and np.all(np.isfinite(y))

        s_lo, s_hi = widget._pop_bounds["salt_p_value"]
        assert s_lo < s_hi <= 0.0
        sx, sy = widget.curves["salt_p_value"].getData()
        assert np.all(sx >= s_lo - 1e-12) and np.all(sx <= s_hi + 1e-12) and np.all(np.isfinite(sy))
    finally:
        widget.close()


def test_wp5_marginal_kde_cluster_overlay_full_axis_and_single_unit(qapp):
    """Narrow cluster overlay and 1-unit cluster span full [pop_min, pop_max] with smooth tapering inside domain bounds."""
    import pandas as pd
    import pytest
    from optocurator.ui.view_clusters import MarginalDistributionsWidget

    widget = MarginalDistributionsWidget()
    try:
        pop_df = pd.DataFrame(
            {
                "latency_ms": [1.0, 3.0, 6.0, 10.0, 15.0, 20.0],
                "jitter_ms": [0.1, 0.4, 0.9, 1.5, 2.5, 4.0],
                "reliability": [0.1, 0.3, 0.5, 0.7, 0.85, 1.0],
                "salt_p_value": [0.001, 0.005, 0.02, 0.1, 0.5, 0.9],
            }
        )
        widget.update_distributions(pop_df)

        # Narrow cluster overlay: reliability in [0.7, 0.95] on [0.1, 1.0] population
        narrow_df = pd.DataFrame(
            {
                "latency_ms": [2.0, 3.0, 4.0, 5.0],
                "jitter_ms": [0.2, 0.3, 0.5, 0.7],
                "reliability": [0.7, 0.78, 0.88, 0.95],
                "salt_p_value": [0.002, 0.004, 0.008, 0.015],
            }
        )
        widget.update_cluster_distribution(narrow_df, color_hex="#2563EB", cluster_name="Fast")
        qapp.processEvents()

        rel_x, rel_y = widget.cluster_curves["reliability"].getData()
        pop_lo, pop_hi = widget._pop_bounds["reliability"]
        assert float(rel_x[0]) == pytest.approx(pop_lo)
        assert float(rel_x[-1]) == pytest.approx(pop_hi)
        assert np.all(rel_x >= 0.0) and np.all(rel_x <= 1.0)
        assert np.all(np.isfinite(rel_y)) and float(np.max(rel_y)) == pytest.approx(1.0)
        # Smoothly tapered tail far from cluster values (at pop_lo ~ 0.028)
        assert float(rel_y[1]) < 0.05

        # 1-unit cluster right at upper/lower boundaries (reliability=1.0, jitter_ms=0.1)
        single_df = pd.DataFrame(
            {
                "latency_ms": [1.0],
                "jitter_ms": [0.1],
                "reliability": [1.0],
                "salt_p_value": [0.001],
            }
        )
        widget.update_cluster_distribution(single_df, color_hex="#10B981", cluster_name="Singleton")
        qapp.processEvents()

        for key in ("latency_ms", "jitter_ms", "reliability", "salt_p_value"):
            cx, cy = widget.cluster_curves[key].getData()
            p_lo, p_hi = widget._pop_bounds[key]
            assert cx is not None and len(cx) > 2
            assert float(cx[0]) == pytest.approx(p_lo)
            assert float(cx[-1]) == pytest.approx(p_hi)
            if key == "salt_p_value":
                assert np.all(cx >= p_lo - 1e-12) and np.all(cx <= 0.0 + 1e-12)
            elif key == "reliability":
                assert np.all(cx >= 0.0) and np.all(cx <= 1.0)
            else:
                assert np.all(cx >= 0.0)
            assert np.all(np.isfinite(cy)) and float(np.max(cy)) == pytest.approx(1.0)
    finally:
        widget.close()


def test_wp5_marginal_axis_bounds_and_clean_ticks(qapp):
    """Verify uniform _compute_clean_range_ticks, log10 SALT p axis, midpoint subticks, and non-dropped edge labels."""
    import pandas as pd
    import pytest
    from PyQt6.QtGui import QImage, QPainter
    from optocurator.ui.view_clusters import (
        MarginalDistributionsWidget,
        _compute_clean_range_ticks,
    )

    # 1. _compute_clean_range_ticks(0.0, 9.5, max_ticks=4): strictly uniform ticks starting at 0
    ticks_0_95 = _compute_clean_range_ticks(0.0, 9.5, max_ticks=4)[0]
    assert 2 <= len(ticks_0_95) <= 4
    assert ticks_0_95[0] == (0.0, "0")
    positions = np.array([pos for pos, _lbl in ticks_0_95], dtype=np.float64)
    diffs = np.diff(positions)
    assert np.allclose(diffs, diffs[0], atol=1e-9), f"Non-uniform tick spacing: {ticks_0_95}"

    def _drawn_labels(axis_item) -> list[str]:
        img = QImage(200, 60, QImage.Format.Format_ARGB32)
        painter = QPainter(img)
        try:
            specs = axis_item.generateDrawSpecs(painter)
        finally:
            painter.end()
        assert specs is not None
        _axis_spec, _tick_specs, text_specs = specs
        return [str(txt) for _rect, _flags, txt in text_specs]

    def _assert_midpoint_subticks(axis_item) -> None:
        assert len(axis_item._tickLevels) >= 2
        major = axis_item._tickLevels[0]
        minor = axis_item._tickLevels[1]
        assert len(minor) >= len(major) - 1
        assert all(lbl == "" for _pos, lbl in minor)
        minor_pos = [float(pos) for pos, _lbl in minor]
        for idx in range(len(major) - 1):
            expected_mid = 0.5 * (float(major[idx][0]) + float(major[idx + 1][0]))
            assert any(abs(mp - expected_mid) < 1e-6 for mp in minor_pos), (
                f"Missing midpoint {expected_mid} in {minor_pos} for major {major}"
            )

    widget = MarginalDistributionsWidget()
    try:
        widget.show()

        # 2. Full-range SALT p dataset [0.0099, 1.0] (100 perms) + latency/jitter/reliability checks
        import math

        df_full = pd.DataFrame(
            {
                "latency_ms": [2.0, 4.5, 7.0, 9.5],
                "jitter_ms": [0.3, 0.8, 1.4, 2.2],
                "reliability": [0.4, 0.6, 0.8, 0.9],
                "salt_p_value": [1.0 / 101.0, 0.03, 0.25, 1.0],
            }
        )
        widget.update_distributions(df_full)
        qapp.processEvents()

        # latency_ms and jitter_ms: start at 0.0, strict padding=0.0 viewRange, uniform major ticks, midpoint subticks, edge "0" drawn
        for key in ("latency_ms", "jitter_ms"):
            lo, hi = widget._pop_bounds[key]
            assert lo == pytest.approx(0.0)
            assert hi > 0.0
            xr = widget.plots[key].getViewBox().viewRange()[0]
            assert xr[0] == pytest.approx(lo, abs=1e-9)
            assert xr[1] == pytest.approx(hi, abs=1e-9)
            bottom_ax = widget.plots[key].getAxis("bottom")
            ax_ticks = bottom_ax._tickLevels[0]
            assert ax_ticks[0] == (0.0, "0")
            t_pos = np.array([p for p, _l in ax_ticks], dtype=np.float64)
            t_diffs = np.diff(t_pos)
            assert len(t_diffs) >= 1 and np.allclose(t_diffs, t_diffs[0], atol=1e-9)
            _assert_midpoint_subticks(bottom_ax)
            assert "0" in _drawn_labels(bottom_ax)

        # reliability: (0.0, 1.0), strict padding=0.0 viewRange, exact major ticks, midpoint subticks, edge "0" and "1" drawn
        assert widget._pop_bounds["reliability"] == (0.0, 1.0)
        rel_xr = widget.plots["reliability"].getViewBox().viewRange()[0]
        assert rel_xr[0] == pytest.approx(0.0, abs=1e-9)
        assert rel_xr[1] == pytest.approx(1.0, abs=1e-9)
        rel_ax = widget.plots["reliability"].getAxis("bottom")
        assert rel_ax._tickLevels[0] == [(0.0, "0"), (0.5, "0.5"), (1.0, "1")]
        _assert_midpoint_subticks(rel_ax)
        rel_drawn = _drawn_labels(rel_ax)
        assert "0" in rel_drawn and "1" in rel_drawn

        salt_ax = widget.plots["salt_p_value"].getAxis("bottom")

        # SALT Case 4: Full-range dataset [0.0099, 1.0] -> (-2.0, 0.0), labels ["≤0.01", "0.1", "1"]
        assert widget._pop_bounds["salt_p_value"] == (pytest.approx(-2.0), pytest.approx(0.0))
        salt_xr_full = widget.plots["salt_p_value"].getViewBox().viewRange()[0]
        assert salt_xr_full[0] == pytest.approx(-2.0, abs=1e-9)
        assert salt_xr_full[1] == pytest.approx(0.0, abs=1e-9)
        _assert_midpoint_subticks(salt_ax)
        assert _drawn_labels(salt_ax) == ["≤0.01", "0.1", "1"]

        # Candidate value mapping in log10 space: 0.1 -> -1.0, 1/101 -> clamped to -2.0 with readout "≤ 0.01"
        widget.set_candidate_values({"salt_p_value": 0.1})
        assert widget.lines["salt_p_value"].value() == pytest.approx(-1.0)
        widget.set_candidate_values({"salt_p_value": 1.0 / 101.0})
        assert widget.lines["salt_p_value"].value() == pytest.approx(-2.0)
        assert widget.value_labels["salt_p_value"].text() == "≤ 0.01"

        # SALT Case 1: Cutoff dataset [0.0099, 0.05] -> (-2.0, log10(0.05)), labels ["≤0.01", "0.05"], 1 midpoint subtick
        df_cutoff = df_full.copy()
        df_cutoff["salt_p_value"] = [1.0 / 101.0, 0.02, 0.03, 0.05]
        widget.update_distributions(df_cutoff)
        qapp.processEvents()

        hi_005 = math.log10(0.05)
        assert widget._pop_bounds["salt_p_value"] == (pytest.approx(-2.0), pytest.approx(hi_005))
        salt_xr_cut = widget.plots["salt_p_value"].getViewBox().viewRange()[0]
        assert salt_xr_cut[0] == pytest.approx(-2.0, abs=1e-9)
        assert salt_xr_cut[1] == pytest.approx(hi_005, abs=1e-9)
        assert _drawn_labels(salt_ax) == ["≤0.01", "0.05"]
        _assert_midpoint_subticks(salt_ax)
        assert len(salt_ax._tickLevels[1]) == 1

        # SALT Case 2: Constant at floor (all 0.0099 / all 0.01) -> (-2.0, -1.0), labels ["≤0.01", "0.1"]
        for const_vals in ([1.0 / 101.0] * 4, [0.01] * 4):
            df_const = df_full.copy()
            df_const["salt_p_value"] = const_vals
            widget.update_distributions(df_const)
            qapp.processEvents()
            assert widget._pop_bounds["salt_p_value"] == (pytest.approx(-2.0), pytest.approx(-1.0))
            salt_xr_const = widget.plots["salt_p_value"].getViewBox().viewRange()[0]
            assert salt_xr_const[0] == pytest.approx(-2.0, abs=1e-9)
            assert salt_xr_const[1] == pytest.approx(-1.0, abs=1e-9)
            assert _drawn_labels(salt_ax) == ["≤0.01", "0.1"]

        # SALT Case 3: 1000-perm dataset [0.000999, 0.05] -> (-3.0, log10(0.05)), labels ["≤0.001", "0.01", "0.05"]
        df_1000 = df_full.copy()
        df_1000["salt_p_value"] = [1.0 / 1001.0, 0.005, 0.02, 0.05]
        widget.update_distributions(df_1000)
        qapp.processEvents()

        assert widget._pop_bounds["salt_p_value"] == (pytest.approx(-3.0), pytest.approx(hi_005))
        salt_xr_1000 = widget.plots["salt_p_value"].getViewBox().viewRange()[0]
        assert salt_xr_1000[0] == pytest.approx(-3.0, abs=1e-9)
        assert salt_xr_1000[1] == pytest.approx(hi_005, abs=1e-9)
        _assert_midpoint_subticks(salt_ax)
        assert _drawn_labels(salt_ax) == ["≤0.001", "0.01", "0.05"]

        widget.set_candidate_values({"salt_p_value": 1.0 / 1001.0})
        assert widget.lines["salt_p_value"].value() == pytest.approx(-3.0)
        assert widget.value_labels["salt_p_value"].text() == "≤ 0.001"
    finally:
        widget.close()
