"""Check the multi-patch training gradient against the actual window scores."""
import numpy as np
from scipy.optimize import check_grad

from fit_head import window_loss, window_scores


def test_window_loss_matches_inference_and_gradient():
    features = np.array([[1., .2], [-1.4, 2.], [3., 1.], [.4, -2.], [.1, .5]])
    counts = np.array([2, 1, 2])
    y = np.array([0., 1., 0.])
    weights = np.array([.5, 1.5, 2.])
    params = np.array([.7, -.4, .15])
    args = (features, np.array([0, 2, 3]), np.repeat(np.arange(3), counts), 2*y-1, counts, weights, .1)
    prob = window_scores(features, counts, params)
    expected = -weights @ np.log(np.where(y, prob, 1-prob)) + 5*(params[:-1] @ params[:-1])
    np.testing.assert_allclose(window_loss(params, *args)[0], expected, atol=1e-12)
    assert check_grad(lambda x: window_loss(x, *args)[0], lambda x: window_loss(x, *args)[1], params) < 1e-6
