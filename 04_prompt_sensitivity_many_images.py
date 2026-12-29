from pathlib import Path

import pandas as pd
import torch
from datasets import load_dataset
from transformers import CLIPProcessor, CLIPModel


MODEL_NAME = "openai/clip-vit-base-patch32"
NUMBER_OF_IMAGES = 20


POSITIVE_PROMPTS = [
    "a photo of a smiling person",
    "a face with a smile",
    "a person who is smiling",
    "a smiling human face",
    "someone showing a smile",
]

NEGATIVE_PROMPT = "a photo of a person who is not smiling"


def get_positive_probabilities(model, processor, image):
    prompts = POSITIVE_PROMPTS + [NEGATIVE_PROMPT]

    inputs = processor(
        text=prompts,
        images=image,
        return_tensors="pt",
        padding=True,
    )

    with torch.no_grad():
        outputs = model(**inputs)

    scores = outputs.logits_per_image[0]

    negative_score = scores[-1]
    positive_scores = scores[:-1]

    probabilities = []

    for positive_score in positive_scores:
        pair_scores = torch.stack(
            [positive_score, negative_score]
        )

        pair_probabilities = torch.softmax(pair_scores, dim=0)
        positive_probability = pair_probabilities[0].item()

        probabilities.append(positive_probability)

    return probabilities


def main():
    print("Loading CelebA...")

    dataset = load_dataset(
        "flwrlabs/celeba",
        "img_align+identity+attr",
        split="train",
        streaming=True,
    )

    print("Loading CLIP model...")

    processor = CLIPProcessor.from_pretrained(MODEL_NAME)
    model = CLIPModel.from_pretrained(MODEL_NAME)
    model.eval()

    results = []

    for index, sample in enumerate(dataset):
        if index >= NUMBER_OF_IMAGES:
            break

        print(f"Processing image {index + 1}/{NUMBER_OF_IMAGES}")

        image = sample["image"].convert("RGB")

        probabilities = get_positive_probabilities(
            model=model,
            processor=processor,
            image=image,
        )

        row = {
            "sample_index": index,
            "celeb_id": sample["celeb_id"],
            "ground_truth_smiling": int(sample["Smiling"]),
        }

        for prompt_index, probability in enumerate(probabilities):
            column_name = f"prompt_{prompt_index + 1}"
            row[column_name] = probability

        row["ensemble"] = sum(probabilities) / len(probabilities)

        results.append(row)

    results_df = pd.DataFrame(results)

    output_directory = Path("results")
    output_directory.mkdir(exist_ok=True)

    output_path = output_directory / "prompt_scores_20.csv"
    results_df.to_csv(output_path, index=False)

    print("\nExperiment finished.")
    print(f"Saved results to: {output_path}")
    print("\nFirst rows:")
    print(results_df.head())


if __name__ == "__main__":
    main()
