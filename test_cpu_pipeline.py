import torch
from pipelines.dmvton_pipeline import DMVTONPipeline


def test_cpu_pipeline():
    torch.set_num_threads(2)

    pipeline = DMVTONPipeline(
        align_corners=False,
        checkpoints=None
    )

    pipeline = pipeline.cpu().eval()

    person = torch.randn(1, 3, 256, 192)
    clothes = torch.randn(1, 3, 256, 192)
    clothes_edge = torch.ones(1, 1, 256, 192)

    with torch.no_grad():
        result, warped_cloth = pipeline(
            person,
            clothes,
            clothes_edge,
            phase="test"
        )

    assert result.shape == (1, 3, 256, 192)
    assert warped_cloth.shape == (1, 3, 256, 192)
    assert torch.isfinite(result).all()
    assert torch.isfinite(warped_cloth).all()

    print("Full DM-VTON CPU pipeline test passed!")


if __name__ == "__main__":
    test_cpu_pipeline()
