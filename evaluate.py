

import argparse
import json

import numpy as np
import tensorflow as tf

IMG_SIZE = 128


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="data/raw")
    parser.add_argument("--model_path", type=str, default="models/best_model.keras")
    parser.add_argument("--labels_path", type=str, default="models/class_names.json")
    parser.add_argument("--batch_size", type=int, default=32)
    args = parser.parse_args()

    model = tf.keras.models.load_model(args.model_path)
    with open(args.labels_path, "r") as f:
        class_names = json.load(f)

    # Same seed and split as train.py, so this is genuinely unseen-during-training data.
    # shuffle=True (matching train.py) is required here - without it, the validation
    # split is taken from the raw alphabetically-sorted file list, which clusters the
    # split inside only the last few classes instead of spreading across all letters.
    val_ds = tf.keras.utils.image_dataset_from_directory(
        args.data_dir,
        validation_split=0.2,
        subset="validation",
        seed=42,
        image_size=(IMG_SIZE, IMG_SIZE),
        batch_size=args.batch_size,
        label_mode="categorical",
        shuffle=True,
    )
    ds_class_names = val_ds.class_names
    assert ds_class_names == class_names, (
        "Class order mismatch between class_names.json and the dataset folders. "
        "Did you add/remove a letter folder since training?"
    )

    num_classes = len(class_names)
    confusion = np.zeros((num_classes, num_classes), dtype=int)

    for images, labels in val_ds:
        preds = model.predict(images, verbose=0)
        true_idx = np.argmax(labels.numpy(), axis=1)
        pred_idx = np.argmax(preds, axis=1)
        for t, p in zip(true_idx, pred_idx):
            confusion[t, p] += 1

    # Per-letter accuracy
    print("\nPer-letter accuracy:")
    print("-" * 30)
    per_letter_acc = []
    for i, name in enumerate(class_names):
        total = confusion[i].sum()
        correct = confusion[i, i]
        acc = correct / total if total > 0 else 0.0
        per_letter_acc.append((name, acc, total))
        print(f"  {name}: {acc*100:5.1f}%  ({correct}/{total})")

    # Flag the weakest letters
    per_letter_acc.sort(key=lambda x: x[1])
    print("\nWeakest 5 letters (lowest accuracy):")
    print("-" * 30)
    for name, acc, total in per_letter_acc[:5]:
        print(f"  {name}: {acc*100:5.1f}%  ({total} validation samples)")

    # Top confused pairs (excluding the diagonal)
    print("\nTop confused pairs (true -> predicted, count):")
    print("-" * 30)
    pairs = []
    for i in range(num_classes):
        for j in range(num_classes):
            if i != j and confusion[i, j] > 0:
                pairs.append((confusion[i, j], class_names[i], class_names[j]))
    pairs.sort(reverse=True)
    for count, true_label, pred_label in pairs[:10]:
        print(f"  {true_label} -> {pred_label}: {count} times")

    overall_acc = np.trace(confusion) / confusion.sum()
    print(f"\nOverall validation accuracy (recomputed): {overall_acc*100:.2f}%")


if __name__ == "__main__":
    main()
