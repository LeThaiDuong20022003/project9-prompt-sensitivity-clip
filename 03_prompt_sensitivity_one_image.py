import torch
from datasets import load_dataset
from transformers import CLIPProcessor, CLIPModel


MODEL_NAME = "openai/clip-vit-base-patch32"


def main():
    print("Loading one image from CelebA...")

    dataset = load_dataset(
        "flwrlabs/celeba",
        "img_align+identity+attr",
        split="train",
        streaming=True,
    )

    sample = next(iter(dataset))
    image = sample["image"].convert("RGB")

    print("Ground-truth Smiling label:", sample["Smiling"])

    positive_prompts = [
        "a photo of a smiling person",
        "a face with a smile",
        "a person who is smiling",
        "a smiling human face",
        "someone showing a smile",
    ]

    negative_prompt = "a photo of a person who is not smiling"

    all_prompts = positive_prompts + [negative_prompt]

    print("Loading CLIP model...")

    processor = CLIPProcessor.from_pretrained(MODEL_NAME)
    model = CLIPModel.from_pretrained(MODEL_NAME)
    model.eval()

    inputs = processor(
        text=all_prompts,
        images=image,
        return_tensors="pt",
        padding=True,
    )

    with torch.no_grad():
        outputs = model(**inputs)

    scores = outputs.logits_per_image[0]

    negative_score = scores[-1].item()
    positive_scores = scores[:-1]

    print("\nPrompt results:")

    probabilities = []

    for prompt, positive_score_tensor in zip(
        positive_prompts,
        positive_scores,
    ):
        positive_score = positive_score_tensor.item()

        pair_scores = torch.tensor(
            [positive_score, negative_score]
        )

        pair_probabilities = torch.softmax(pair_scores, dim=0)
        positive_probability = pair_probabilities[0].item()

        probabilities.append(positive_probability)

        print(f"\nPrompt: {prompt}")
        print(f"Positive score: {positive_score:.4f}")
        print(f"Positive probability: {positive_probability:.4f}")

    ensemble_probability = sum(probabilities) / len(probabilities)

    print("\nPrompt ensemble:")
    print(f"Average positive probability: {ensemble_probability:.4f}")


if __name__ == "__main__":
    main()