# ============================================================
# SMART AI CHECKOUT SYSTEM
# Automated Computer Vision-Based Retail Billing Using YOLOv8
# ============================================================


# 1. INSTALLATION

import subprocess
import sys
import os
import io

subprocess.check_call([
    sys.executable,
    "-m",
    "pip",
    "install",
    "-q",
    "ultralytics"
])


# 2. IMPORT LIBRARIES

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from collections import Counter
from datetime import datetime
from ultralytics import YOLO


# 3. CONFIGURATION

CURRENCY = "₹"

TAX_RATE = 0.05

CONF_THRESHOLD = 0.35

IOU_THRESHOLD = 0.50

MULTI_IMAGE_MODE = "separate"

CUSTOM_WEIGHTS = None


# 4. PRODUCT PRICE CATALOG

PRICE_CATALOG = {

    "banana": 27.88,
    "apple": 46.47,
    "orange": 41.82,
    "broccoli": 111.52,
    "carrot": 23.23,
    "hot dog": 232.33,
    "pizza": 557.58,
    "donut": 116.16,
    "cake": 743.44,
    "sandwich": 325.26,
    "bottle": 167.27,
    "cup": 185.86,
    "bowl": 278.79,
    "wine glass": 371.72,
    "knife": 464.65,
    "fork": 139.40,
    "spoon": 139.40,
    "book": 928.37,
    "cell phone": 18493.07

}


# 5. LOAD YOLOv8 MODEL

print("Loading YOLOv8 model...")

model = YOLO(
    CUSTOM_WEIGHTS if CUSTOM_WEIGHTS else "yolov8m.pt"
)

print("YOLOv8 model loaded successfully!")


# 6. MAP PRODUCT NAMES TO YOLO CLASS IDs

name_to_id = {
    name.lower(): class_id
    for class_id, name in model.names.items()
}

valid_ids = [
    name_to_id[item]
    for item in PRICE_CATALOG
    if item in name_to_id
]

missing = [
    item
    for item in PRICE_CATALOG
    if item not in name_to_id
]

if missing:
    print("Products ignored:", missing)

if not valid_ids:
    raise RuntimeError("No matching product classes found.")


# 7. UPLOAD PRODUCT IMAGES

from google.colab import files

print("\nUpload one or more product images...")

uploaded = files.upload()

image_paths = list(uploaded.keys())

if not image_paths:
    raise RuntimeError(
        "No images uploaded. Please run the cell again and upload images."
    )

print("\nUploaded images:")

for path in image_paths:
    print(path)


# 8. DETECT PRODUCTS

per_image_counts = []

annotated = []

print("\nStarting product detection...\n")

for path in image_paths:

    # Run YOLO prediction

    results = model.predict(
        source=path,
        conf=CONF_THRESHOLD,
        iou=IOU_THRESHOLD,
        classes=valid_ids,
        verbose=False
    )

    res = results[0]

    # Extract detected product names

    names = [
        model.names[int(class_id)].lower()
        for class_id in res.boxes.cls
    ]

    # Count detected products

    per_image_counts.append(
        Counter(names)
    )

    # Convert annotated image BGR to RGB

    output_image = cv2.cvtColor(
        res.plot(),
        cv2.COLOR_BGR2RGB
    )

    annotated.append(
        (path, output_image, len(names))
    )

    print(
        f"{os.path.basename(path)}: "
        f"{len(names)} products detected"
    )


# 9. AGGREGATE PRODUCT COUNTS

if MULTI_IMAGE_MODE == "single_cart":

    total_counts = Counter()

    for counts in per_image_counts:

        for item, quantity in counts.items():

            total_counts[item] = max(
                total_counts[item],
                quantity
            )

else:

    total_counts = Counter()

    for counts in per_image_counts:

        total_counts.update(counts)


# 10. DISPLAY DETECTED IMAGES

n = len(annotated)

cols = min(n, 2)

rows = (n + cols - 1) // cols

fig, axes = plt.subplots(
    rows,
    cols,
    figsize=(8 * cols, 6 * rows)
)

axes = np.array(axes).reshape(-1)

for ax in axes:
    ax.axis("off")

for ax, (path, image, count) in zip(
    axes,
    annotated
):

    ax.imshow(image)

    ax.set_title(
        f"{os.path.basename(path)} "
        f"({count} items detected)"
    )

plt.tight_layout()

plt.show()


# 11. DISPLAY DETECTION SUMMARY

print("\n")
print("=" * 50)
print("           PRODUCT DETECTION SUMMARY")
print("=" * 50)

if total_counts:

    for item, quantity in sorted(total_counts.items()):

        print(
            f"{item.title():<20} : {quantity}"
        )

    print("-" * 50)

    print(
        "Total detected products:",
        sum(total_counts.values())
    )

else:

    print("No billable products detected.")


# 12. GENERATE BILLING DATAFRAME

rows_ = []

for item, quantity in sorted(total_counts.items()):

    unit = PRICE_CATALOG[item]

    amount = round(
        unit * quantity,
        2
    )

    rows_.append({

        "Item": item.title(),

        "Qty": quantity,

        "Unit Price": unit,

        "Amount": amount

    })


# 13. GENERATE DIGITAL RECEIPT

print("\n" + "=" * 50)

print("          AI SMART CHECKOUT RECEIPT")

print(
    " ",
    datetime.now().strftime("%Y-%m-%d %H:%M:%S")
)

print("=" * 50)


if not rows_:

    print("No billable products detected.")
    
else:

    df = pd.DataFrame(rows_)

    # Calculate subtotal

    subtotal = round(
        df["Amount"].sum(),
        2
    )

    # Calculate 5% tax

    tax = round(
        subtotal * TAX_RATE,
        2
    )

    # Calculate final amount

    total = round(
        subtotal + tax,
        2
    )

    # Print receipt headings

    print(
        f"{'Item':<16}"
        f"{'Qty':>5}"
        f"{'Unit':>10}"
        f"{'Amount':>12}"
    )

    print("-" * 50)

    # Print individual products

    for r in rows_:

        print(
            f"{r['Item']:<16}"
            f"{r['Qty']:>5}"
            f"{CURRENCY + format(r['Unit Price'], '.2f'):>10}"
            f"{CURRENCY + format(r['Amount'], '.2f'):>12}"
        )

    print("-" * 50)

    # Print subtotal

    print(
        f"{'Subtotal':<31}"
        f"{CURRENCY + format(subtotal, '.2f'):>19}"
    )

    # Print tax

    print(
        f"{'Tax (5%)':<31}"
        f"{CURRENCY + format(tax, '.2f'):>19}"
    )

    print("=" * 50)

    # Print final total

    print(
        f"{'TOTAL':<31}"
        f"{CURRENCY + format(total, '.2f'):>19}"
    )

    print("=" * 50)


    # 14. SAVE RECEIPT AS CSV

    df.to_csv(
        "receipt.csv",
        index=False
    )

    print("\nReceipt successfully saved as receipt.csv")


    # 15. DOWNLOAD RECEIPT

    files.download("receipt.csv")


# ============================================================
#             SMART AI CHECKOUT COMPLETED
# ============================================================
