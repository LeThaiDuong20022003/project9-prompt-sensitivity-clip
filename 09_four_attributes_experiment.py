from pathlib import Path

import numpy as np
import pandas as pd
import torch
from datasets import load_dataset
from transformers import CLIPProcessor, CLIPModel


MODEL_NAME = "openai/clip-vit-base-patch32"
NUMBER_OF_IMAGES = 5000
SEED = 2026


ATTRIBUTES = {
    "smiling": {
        "label": "Smiling",
        "positive_prompts": [
            "a photo of a smiling person",
            "a face with a smile",
            "a person who is smiling",
            "a smiling human face",
            "someone showing a smile",
        ],
        "negative_prompt": (
            "a photo of a person who is not smiling"
        ),
    },
    "eyeglasses": {
        "label": "Eyeglasses",
        "positive_prompts": [
            "a photo of a person wearing eyeglasses",
            "a face with eyeglasses",
            "a person who is wearing glasses",
            "a human face with spectacles",
            "someone wearing eyeglasses",
        ],
        "negative_prompt": (
            "a photo of a person not wearing eyeglasses"
        ),
    },
    "mouth_open": {
        "label": "Mouth_Slightly_Open",
        "positive_prompts": [
            "a photo of a person with their mouth slightly open",
            "a face with a slightly open mouth",
            "a person whose mouth is slightly open",
            "a human face showing a slightly open mouth",
            "someone with their lips slightly apart",
        ],
        "negative_prompt": (
            "a photo of a person with their mouth closed"
        ),
    },
    "bangs": {
        "label": "Bangs",
        "positive_prompts": [
            "a photo of a person with bangs",
            "a face with hair bangs",
            "a person who has bangs",
            "a human face with fringe hair",
            "someone whose hair has bangs",
        ],
        "negative_prompt": (
            "a photo of a person without bangs"
        ),
    },
}


def build_prompt_list():
    all_prompts = []
    prompt_positions = {}

    for attribute_name, settings in ATTRIBUTES.items():
        start_index = len(all_prompts)

        all_prompts.extend(
            settings["positive_prompts"]
        )

        negative_index = len(all_prompts)
        all_prompts.append(
            settings["negative_prompt"]
        )

        prompt_positions[attribute_name] = {
            "positive_start": start_index,
            "negative_index": negative_index,
        }

    return all_prompts, prompt_positions


def calculate_all_scores(
    model,
    processor,
    image,
    all_prompts,
    prompt_positions,
):
    inputs = processor(
        text=all_prompts,
        images=image,
        return_tensors="pt",
        padding=True,
    )

    with torch.no_grad():
        outputs = model(**inputs)

    scores = outputs.logits_per_image[0]
    result = {}

    for attribute_name in ATTRIBUTES:
        positions = prompt_positions[attribute_name]

        positive_start = positions["positive_start"]
        negative_index = positions["negative_index"]

        positive_scores = scores[
            positive_start:positive_start + 5
        ]

        negative_score = scores[negative_index]

        probabilities = []

        for positive_score in positive_scores:
            pair_scores = torch.stack(
                [positive_score, negative_score]
            )

            pair_probabilities = torch.softmax(
                pair_scores,
                dim=0,
            )

            probabilities.append(
                pair_probabilities[0].item()
            )

        for prompt_index, probability in enumerate(
            probabilities
        ):
            column_name = (
                f"{attribute_name}__p{prompt_index + 1}"
            )
            result[column_name] = probability

        result[
            f"{attribute_name}__ensemble"
        ] = sum(probabilities) / len(probabilities)

    return result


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

    processor = CLIPProcessor.from_pretrained(
        MODEL_NAME
    )

    model = CLIPModel.from_pretrained(
        MODEL_NAME
    )

    model.eval()

    all_prompts, prompt_positions = build_prompt_list()

    rows = []

    for index, sample in enumerate(dataset):
        if index >= NUMBER_OF_IMAGES:
            break

        print(
            f"Processing image "
            f"{index + 1}/{NUMBER_OF_IMAGES}"
        )

        image = sample["image"].convert("RGB")

        scores = calculate_all_scores(
            model=model,
            processor=processor,
            image=image,
            all_prompts=all_prompts,
            prompt_positions=prompt_positions,
        )

        row = {
            "sample_index": index,
            "celeb_id": sample["celeb_id"],
        }

        for attribute_name, settings in ATTRIBUTES.items():
            label_name = settings["label"]

            row[
                f"{attribute_name}__ground_truth"
            ] = int(sample[label_name])

        row.update(scores)
        rows.append(row)

    data = pd.DataFrame(rows)
    data = create_identity_split(data)

    output_directory = Path("results")
    output_directory.mkdir(exist_ok=True)

    output_path = (
        output_directory
        / "four_attributes_identity_split.csv"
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


if __name__ == "__main__":
    main()