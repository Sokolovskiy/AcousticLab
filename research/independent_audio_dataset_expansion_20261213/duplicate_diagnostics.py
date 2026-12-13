"""Check legacy correlation flags for degenerate sliding windows without changing legacy code."""
import numpy as np
from scipy import signal


def nondegenerate_correlation(left, right, threshold=.985):
    if len(left)>len(right):
        left,right=right,left
    if len(left)<8000 or np.std(left)<1e-7 or np.std(right)<1e-7:
        return False,0.
    left=np.asarray(left,dtype=np.float64)
    right=np.asarray(right,dtype=np.float64)
    centered=left-left.mean()
    correlation=signal.correlate(right,centered,mode='valid',method='fft')
    sums=np.r_[0.,np.cumsum(right)]
    squares=np.r_[0.,np.cumsum(right*right)]
    length=len(left)
    variance=squares[length:]-squares[:-length]-(sums[length:]-sums[:-length])**2/length
    valid=variance>max(float(variance.max())*1e-8,1e-8)
    if not np.any(valid):
        return False,0.
    denominator=np.sqrt(variance[valid]*np.sum(centered*centered))
    score=float(np.max(np.abs(correlation[valid])/denominator))
    return score>=threshold,min(score,1.)
