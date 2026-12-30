import numpy as np
import pytest

from overfit_audit._validation import as_returns_1d, as_returns_2d


@pytest.mark.parametrize("matrix", [False, True])
def test_refuse_lossy_return_conversion(matrix: bool) -> None:
    validate = as_returns_2d if matrix else as_returns_1d
    values = np.array([0.01, -0.02, 0.03])
    if matrix:
        values = values[:, None]
    with pytest.raises(ValueError, match="strategy.*masked"):
        validate(np.ma.masked_less(values, 0), name="strategy")
    with pytest.raises(ValueError, match="strategy.*real"):
        validate(values + 1j, name="strategy")
    np.testing.assert_array_equal(validate(np.ma.array(values, mask=False)), values)
