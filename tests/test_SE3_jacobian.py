from lie import SE3, SE3Tangent, Vec3
import numpy as np
from hypothesis import given, strategies as st, assume
from conftest import se3_tangents



def _numerical_se3_left_jacobian(xi: SE3Tangent, h: float = 1e-6) -> np.ndarray: 
    """ Left Jacobian computed via finite differences in the tangent space

        J_l is the Jacobian around 0 of the R^6 -> R^6 function

           g(e) = Exp(xi+e) [-]_L Exp(xi)   (i.e. Exp(xi+e) = g(e) [+]_L Exp(xi))

        i.e. the 6x6 matrix in first order approximation

           g(e) ~= J_l @ e + O(||e||^2)
    """
    T = SE3.Exp(xi)
    basis = h*np.eye(6)
    cols = []
    for e in basis:  # loop over rows of basis
        xip = SE3Tangent.from_numpy(xi.to_numpy() + e) # increment along the natural basis
        g = (SE3.Exp(xip) * T.inverse()).Log()
        cols.append(g.to_numpy()/h)
    return np.column_stack(cols)


def _numerical_se3_right_jacobian(xi: SE3Tangent, h: float = 1e-6) -> np.ndarray: 
    """ Right Jacobian computed via finite differences in the tangent space

        J_r is the Jacobian around 0 of the R^6 -> R^6 function

           g(e) = Exp(xi+e) [-]_R Exp(xi)   (i.e. Exp(xi+e) = Exp(xi) [+]_R g(e)

        i.e. the 6x6 matrix in first order approximation

           g(e) ~= J_r @ e + O(||e||^2)
    """
    T = SE3.Exp(xi)
    basis = h*np.eye(6)
    cols = []
    for e in basis:  # loop over rows of basis
        xip = SE3Tangent.from_numpy(xi.to_numpy() + e) # increment along the natural basis
        g = (T.inverse() * SE3.Exp(xip)).Log()
             # = SE3.Exp(xip) RMINUS T
        cols.append(g.to_numpy()/h)
    return np.column_stack(cols)

@given(xi=se3_tangents())
def test_se3_left_jacobian_matches_numerical(xi):
    assert np.allclose(SE3.left_jacobian(xi), _numerical_se3_left_jacobian(xi), atol=1e-4)


@given(xi=se3_tangents())
def test_se3_right_jacobian_matches_numerical(xi):
    assert np.allclose(SE3.right_jacobian(xi), _numerical_se3_right_jacobian(xi), atol=1e-4)

@given(xi=se3_tangents())
def test_se3_left_jacobian_inverse(xi):
    assert np.allclose(SE3.left_jacobian(xi) @ SE3.left_jacobian_inv(xi), np.eye(6))

@given(xi=se3_tangents())
def test_se3_right_jacobian_inverse(xi):
    assert np.allclose(SE3.right_jacobian(xi) @ SE3.right_jacobian_inv(xi), np.eye(6))
