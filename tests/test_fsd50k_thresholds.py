import numpy as np
import pytest
from scripts.select_fsd50k_thresholds import choose_threshold,threshold_curve
from scripts.evaluate_fsd50k_thresholds import independent_binary_metrics


def test_curve_matches_direct_counts_including_ties_and_float32_boundaries():
    truth=np.array([[1,0,1],[0,1,0],[0,0,0]],dtype=bool)
    scores=np.array([[.3,.3,.1],[0,1,.1],[.3,.5,0]],dtype=np.float32)
    grid=[0,.1,.3,.5,1]
    curve=threshold_curve(truth,scores,grid)
    for j,t in enumerate(grid):
        direct=independent_binary_metrics(truth,scores,t)
        assert curve['TP'][j]==direct['TP']
        assert curve['FP'][j]==direct['FP']
        assert curve['FN'][j]==direct['FN']
        for metric in ('precision','recall','f1'):
            assert curve[metric][j]==pytest.approx(direct['micro'][metric])


def test_tie_break_chooses_highest_threshold_on_validation():
    best,curve=choose_threshold([[1,0]],[[.7,.2]],[.1,.3,.4,.5,.6,.8])
    assert best==4
    assert curve['threshold'][best]==pytest.approx(.6)
    assert curve['f1'][best]==1


def test_selected_threshold_can_improve_over_point_three():
    truth=np.array([[1,0],[1,0]],dtype=bool)
    scores=np.array([[.15,.01],[.2,.02]])
    grid=np.arange(1001)/1000
    best,curve=choose_threshold(truth,scores,grid)
    assert grid[best]==pytest.approx(.15)
    assert curve['f1'][best]==1
    assert curve['f1'][300]==0


def test_rejects_incomplete_predictions_instead_of_tuning_partial_validation():
    with pytest.raises(ValueError):choose_threshold([[1]],[[np.nan]],[0,.5,1])
