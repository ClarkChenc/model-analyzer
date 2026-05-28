import torch
import torchvision.models as models

model = models.resnet18(pretrained=True)
model.eval()

input_data = torch.randn(1, 3, 224, 224)

torch.onnx.export(model, input_data, "./tmp/resnet18.onnx", verbose=True)