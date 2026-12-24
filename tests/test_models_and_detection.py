import torch

from ultrasound_ai.gradcam import GradCAM
from ultrasound_ai.models import UltrasoundCNN, build_classifier, build_detector


def test_classifier_and_gradcam_shapes() -> None:
    for arch in ("ultrasound_cnn", "resnet18", "mobilenet_v3_small"):
        model = build_classifier(arch, num_classes=2, pretrained=False)
        x = torch.randn(2, 3, 64, 64)
        out = model(x)
        assert out.shape == (2, 2)

    cnn = UltrasoundCNN(num_classes=2)
    cam_gen = GradCAM(cnn, cnn.features[-2])
    heatmap = cam_gen.generate(torch.randn(1, 3, 64, 64), target_class=1)
    cam_gen.close()
    assert heatmap.shape == (64, 64)
    assert 0.0 <= float(heatmap.min()) <= float(heatmap.max()) <= 1.0


def test_fasterrcnn_detector_forward_and_inference() -> None:
    detector = build_detector(num_classes=2, pretrained_backbone=False)
    images = [torch.rand(3, 128, 128)]
    targets = [{"boxes": torch.tensor([[20.0, 20.0, 60.0, 60.0]]), "labels": torch.tensor([1])}]

    detector.train()
    losses = detector(images, targets)
    assert "loss_classifier" in losses and "loss_box_reg" in losses

    detector.eval()
    with torch.no_grad():
        preds = detector(images)
    assert len(preds) == 1
    assert "boxes" in preds[0] and "scores" in preds[0]
