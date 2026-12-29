import torch
from PIL import Image
from transformers import CLIPProcessor, CLIPModel


MODEL_NAME = "openai/clip-vit-base-patch32"


def main():
    print("Loading CLIP model...")

    processor = CLIPProcessor.from_pretrained(MODEL_NAME)
    model = CLIPModel.from_pretrained(MODEL_NAME)

    model.eval()

    image = Image.new("RGB", (224, 224), color="gray")

    prompts = [
        "a photo of a smiling person",
        "a photo of a person who is not smiling",
    ]

    inputs = processor(
        text=prompts,
        images=image,
        return_tensors="pt",
        padding=True,
    )

    with torch.no_grad():
        outputs = model(**inputs)

    scores = outputs.logits_per_image[0]

    print("CLIP loaded successfully.")
    print("Scores:")

    for prompt, score in zip(prompts, scores):
        print(f"- {prompt}: {score.item():.4f}")

    predicted_index = scores.argmax().item()
    print("\nPredicted prompt:")
    print(prompts[predicted_index])


if __name__ == "__main__":
    main()
