"""Sigma points must preserve a valid covariance, not flip negative eigenvalues."""
import numpy as np
import pytest
from kinesis.analytic.ukf import UnscentedKalmanFilter

def filter_():
    return UnscentedKalmanFilter(lambda x,u:x, lambda x:x, np.eye(3), np.eye(3), alpha=0.5)

def test_indefinite_and_asymmetric_covariance_rejected():
    ukf=filter_()
    for covariance in (
        np.array([[1.,.9,.9],[.9,1.,-.9],[.9,-.9,1.]]),
        np.array([[1.,.5,0.],[0.,1.,0.],[0.,0.,1.]]),
    ):
        with pytest.raises(ValueError, match="covariance"):
            ukf._generate_sigma_points(np.zeros(3),covariance)

def test_singular_covariance_sigma_points_reconstruct_exact_zero_direction():
    ukf=filter_()
    cov=np.diag([1.,0.,4.])
    sigmas=ukf._generate_sigma_points(np.zeros(3),cov)
    observed=sigmas.T @ (ukf.wc[:,None]*sigmas)
    np.testing.assert_allclose(observed,cov,atol=1e-14)
