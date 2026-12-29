from pathlib import Path

import numpy as np
import pandas as pd
import torch
from datasets import load_dataset
from transformers import CLIPProcessor, CLIPModel


MODEL_NAME = "openai/clip-vit-base-patch32"
NUMBER_OF_IMAGES = 300
SEED = 2026


POSITIVE_PROMPTS = [
    "a photo of a smiling person",
    "a face with a smile",
    "a person who is smiling",
    "a smiling human face",
    "someone showing a smile",
]

NEGATIVE_PROMPT = "a photo of a person who is not smiling"


def calculate_probabilities(model, processor, image):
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
        probabilities.append(pair_probabilities[0].item())

    return probabilities


def create_identity_split(data):
    rng = np.random.default_rng(SEED)

    unique_ids = data["celeb_id"].unique()
    shuffled_ids = rng.permutation(unique_ids)

    number_of_validation_ids = max(
        1,
        len(unique_ids) // 3,
    )

    validation_ids = set(
        shuffled_ids[:number_of_validation_ids]
    )

    data = data.copy()
    data["split"] = np.where(
        data["celeb_id"].isin(validation_ids),
        "validation",
        "test",
    )

    return data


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

    rows = []

    for index, sample in enumerate(dataset):
        if index >= NUMBER_OF_IMAGES:
            break

        print(f"Processing image {index + 1}/{NUMBER_OF_IMAGES}")

        image = sample["image"].convert("RGB")
        probabilities = calculate_probabilities(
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
            row[f"prompt_{prompt_index + 1}"] = probability

        row["ensemble"] = sum(probabilities) / len(probabilities)

        rows.append(row)

    data = pd.DataFrame(rows)
    data = create_identity_split(data)

    output_directory = Path("results")
    output_directory.mkdir(exist_ok=True)

    output_path = (
        output_directory
        / "prompt_scores_identity_split.csv"
    )

    data.to_csv(output_path, index=False)

    validation = data[data["split"] == "validation"]
    test = data[data["split"] == "test"]

    validation_ids = set(validation["celeb_id"])
    test_ids = set(test["celeb_id"])

    overlap = validation_ids.intersection(test_ids)

    print("\nExperiment finished.")
    print(f"Saved results to: {output_path}")
    print(f"Total images: {len(data)}")
    print(f"Validation images: {len(validation)}")
    print(f"Test images: {len(test)}")
    print(f"Validation identities: {len(validation_ids)}")
    print(f"Test identities: {len(test_ids)}")
    print(f"Identity overlap: {len(overlap)}")

    print("\nRows per split:")
    print(data["split"].value_counts())


if __name__ == "__main__":
    main()