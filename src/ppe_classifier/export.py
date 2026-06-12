from pathlib import Path

import torch


def export_onnx(model, output_path: Path, image_size: int) -> None:
    model.cpu()
    model.eval()
    dummy_input = torch.randn(1, 3, image_size, image_size)
    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
        opset_version=11,
    )


def quantize_model(model, train_loader, output_path: Path, calibration_batches: int = 10) -> None:
    model.cpu()
    model.eval()
    model.qconfig = torch.quantization.get_default_qconfig("fbgemm")
    prepared_model = torch.quantization.prepare(model, inplace=False)

    with torch.no_grad():
        for batch_index, (images, _) in enumerate(train_loader):
            if batch_index >= calibration_batches:
                break
            prepared_model(images)

    quantized_model = torch.quantization.convert(prepared_model)
    torch.save(quantized_model.state_dict(), output_path)

