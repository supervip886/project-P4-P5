"""
Minimal predict script template for the trained Faster R-CNN model.

Usage example:
    python predict.py --model-path model.pth --image path/to/image.jpg

This script prints detected boxes and labels to stdout. For production use,
please adapt visualization and batching as needed.
"""
import argparse
import torch
from PIL import Image
import torchvision.transforms as T


def load_model(model_path: str, num_classes: int):
    import torchvision
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

    model = torchvision.models.detection.fasterrcnn_resnet50_fpn(pretrained=False)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    model.load_state_dict(torch.load(model_path, map_location='cpu'))
    model.eval()
    return model


def predict(model, image_path: str, threshold: float = 0.5):
    img = Image.open(image_path).convert('RGB')
    transform = T.Compose([T.ToTensor()])
    tensor = transform(img)

    with torch.no_grad():
        outputs = model([tensor])

    out = outputs[0]
    boxes = out['boxes']
    labels = out['labels']
    scores = out['scores']

    results = []
    for box, label, score in zip(boxes, labels, scores):
        if score >= threshold:
            results.append({'box': box.tolist(), 'label': int(label.item()), 'score': float(score.item())})

    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-path', required=True)
    parser.add_argument('--image', required=True)
    parser.add_argument('--num-classes', type=int, default=13)
    parser.add_argument('--threshold', type=float, default=0.5)
    args = parser.parse_args()

    model = load_model(args.model_path, args.num_classes)
    results = predict(model, args.image, args.threshold)
    for r in results:
        print(r)
