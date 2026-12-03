import torch
from models.common.correlation import FunctionCorrelation


def test_correlation_output_shape():
    first = torch.randn(1, 4, 8, 8)
    second = torch.randn(1, 4, 8, 8)

    output = FunctionCorrelation(first, second, 1)

    assert output.shape == (1, 49, 8, 8)
    assert torch.isfinite(output).all()


def test_correlation_stride():
    first = torch.randn(1, 4, 8, 8)
    second = torch.randn(1, 4, 8, 8)

    output = FunctionCorrelation(first, second, 2)

    assert output.shape == (1, 49, 4, 4)
    assert torch.isfinite(output).all()


def test_identical_inputs_center_correlation():
    first = torch.randn(1, 4, 8, 8)

    output = FunctionCorrelation(first, first, 1)

    expected = (first * first).mean(dim=1)

    assert torch.allclose(output[:, 24], expected)


if __name__ == "__main__":
    test_correlation_output_shape()
    test_correlation_stride()
    test_identical_inputs_center_correlation()
    print("All CPU correlation tests passed!")
