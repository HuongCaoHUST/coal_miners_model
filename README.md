# PPE Classifier

Dự án Python để huấn luyện và so sánh mô hình multi-label nhận diện đồ bảo hộ:
`Helmet`, `Lamp`, `Mask`, `Shoes`, `Suit`.

Mặc định dữ liệu có cấu trúc giống Roboflow/Kaggle:

```text
dataset/
  train/
    _classes.csv
    image_1.jpg
  valid/
    _classes.csv
    image_2.jpg
  test/
    _classes.csv
    image_3.jpg
```

## Cài đặt

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

Nếu không muốn cài editable package:

```bash
pip install -r requirements.txt
```

## Huấn luyện

```bash
ppe-train --data-root /path/to/coal_miners_datasets-4 --output-dir outputs
```

Hoặc chạy wrapper cũ:

```bash
python train.py --data-root /path/to/coal_miners_datasets-4 --output-dir outputs
```

Mỗi lần huấn luyện sẽ tạo một thư mục run riêng trong `--output-dir`, ví dụ:

```text
outputs/
  efficientnet_lite0/
    results.csv
    metrics.json
    config.json
    weights_best.pth
    weights_last.pth
```

Nếu thư mục đã tồn tại, run tiếp theo sẽ tự tăng số như `efficientnet_lite02`, `efficientnet_lite03`.

Các file đầu ra chính trong mỗi run:

- `results.csv`: log theo từng epoch, gồm train loss, validation loss, validation F1, threshold, learning rate
- `metrics.json`: metric cuối cùng trên test set
- `config.json`: cấu hình của run
- `weights_best.pth`: checkpoint tốt nhất theo validation macro F1
- `weights_last.pth`: checkpoint epoch cuối cùng
- `predictions.png` nếu bật `--visualize`
- `model.onnx` nếu bật `--export-onnx`
- `weights_quantized.pth` nếu bật `--quantize`

## Các mô hình hỗ trợ

Chọn mô hình bằng `--model`:

| Preset | Tên model trong timm | Vai trò so sánh |
|---|---|---|
| `resnet18` | `resnet18` | Baseline CNN |
| `mobilenetv3_small` | `mobilenetv3_small_100` | Mô hình nhẹ |
| `densenet121` | `densenet121` | CNN mạnh hơn baseline |
| `efficientnet_lite0` | `efficientnet_lite0` | Mô hình chính |
| `vit_tiny` | `vit_tiny_patch16_224` | Vision Transformer |

Bạn cũng có thể dùng model bất kỳ của `timm` bằng `--model-name`; tham số này sẽ ghi đè `--model`.

## Lệnh CLI thường dùng

Train mặc định với EfficientNet-Lite0:

```bash
python train.py \
  --data-root coal_miners_datasets-4 \
  --output-dir outputs
```

Train một model cụ thể:

```bash
python train.py \
  --data-root coal_miners_datasets-4 \
  --output-dir outputs \
  --model vit_tiny
```

Train không dùng pretrained weights:

```bash
python train.py \
  --data-root coal_miners_datasets-4 \
  --output-dir outputs \
  --model resnet18 \
  --no-pretrained
```

Train và xuất thêm ảnh dự đoán, ONNX:

```bash
python train.py \
  --data-root coal_miners_datasets-4 \
  --output-dir outputs \
  --model efficientnet_lite0 \
  --visualize \
  --export-onnx
```

Train với model bất kỳ trong `timm`:

```bash
python train.py \
  --data-root coal_miners_datasets-4 \
  --output-dir outputs \
  --model-name convnext_tiny
```

Train bằng các thư mục split chỉ định thủ công:

```bash
python train.py \
  --train-dir coal_miners_datasets-4/train \
  --valid-dir coal_miners_datasets-4/valid \
  --test-dir coal_miners_datasets-4/test \
  --output-dir outputs \
  --model densenet121
```

## Ví dụ nhanh

```bash
ppe-train \
  --data-root /kaggle/working/coal_miners_datasets-4 \
  --model efficientnet_lite0 \
  --epochs 50 \
  --batch-size 64 \
  --patience 20 \
  --export-onnx \
  --visualize
```

Train đủ 5 mô hình để lấy kết quả so sánh:

```bash
for model in resnet18 mobilenetv3_small densenet121 efficientnet_lite0 vit_tiny; do
  ppe-train \
    --data-root /kaggle/working/coal_miners_datasets-4 \
    --output-dir outputs \
    --model "$model" \
    --epochs 50 \
    --batch-size 64 \
    --patience 20
done
```

Xem toàn bộ tham số:

```bash
ppe-train --help
```
