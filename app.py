
from flask import Flask, render_template, request, send_file, url_for
from ultralytics import YOLO
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from reportlab.lib import colors
from werkzeug.utils import secure_filename

import os
import cv2
import uuid

app = Flask(__name__)

# ==========================================
# 1. MODEL CONFIGURATION
# ==========================================

MODEL_PATH = "models/best.pt"

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError("models/best.pt not found!")

model = YOLO(MODEL_PATH)

print("YOLO MODEL LOADED")
print("Model Classes:", model.names)

# ==========================================
# 2. FOLDERS
# ==========================================

UPLOAD_FOLDER = "uploads"
RESULT_FOLDER = "static/results"
REPORT_FOLDER = "static/reports"

for folder in [UPLOAD_FOLDER, RESULT_FOLDER, REPORT_FOLDER]:
    os.makedirs(folder, exist_ok=True)

# ==========================================
# 3. DETECTION SETTINGS
# ==========================================

CONFIDENCE = 0.10
IOU_THRESHOLD = 0.50

TILE_SIZE = 640
TILE_OVERLAP = 0.20
INFERENCE_SIZE = 960

MAX_DETECTIONS = 300

# ==========================================
# 4. MATERIAL CLASSES
# ==========================================

MATERIALS = {
    "brick": "Brick",
    "concrete": "Concrete",
    "metal": "Metal",
    "plastic": "Plastic",
    "wood": "Wood"
}

RECOMMENDATIONS = {
    "Brick": "Reuse for non-structural work or recycle as aggregate.",
    "Concrete": "Crush and recycle as recycled aggregate.",
    "Metal": "Segregate and send for metal recycling.",
    "Plastic": "Send to an appropriate plastic recycling facility.",
    "Wood": "Reuse where possible or send for wood recycling."
}


def normalize_class(name):
    return str(name).strip().lower()


# ==========================================
# 5. GENERATE IMAGE TILES
# ==========================================

def generate_tiles(image):

    height, width = image.shape[:2]

    step = max(1, int(TILE_SIZE * (1 - TILE_OVERLAP)))

    tiles = []

    for y in range(0, height, step):

        for x in range(0, width, step):

            x2 = min(x + TILE_SIZE, width)
            y2 = min(y + TILE_SIZE, height)

            x1 = max(0, x2 - TILE_SIZE)
            y1 = max(0, y2 - TILE_SIZE)

            tile = image[y1:y2, x1:x2]

            if tile.size == 0:
                continue

            tiles.append({
                "image": tile,
                "x": x1,
                "y": y1
            })

            if x2 == width:
                break

        if y2 == height:
            break

    return tiles


# ==========================================
# 6. REMOVE DUPLICATE DETECTIONS
# ==========================================

def remove_duplicate_boxes(detections):

    final_detections = []

    class_ids = set(
        item["class_id"] for item in detections
    )

    for class_id in class_ids:

        class_items = [
            item for item in detections
            if item["class_id"] == class_id
        ]

        boxes = []
        scores = []

        for item in class_items:

            x1, y1, x2, y2 = item["box"]

            boxes.append([
                int(x1),
                int(y1),
                int(x2 - x1),
                int(y2 - y1)
            ])

            scores.append(float(item["confidence"]))

        indexes = cv2.dnn.NMSBoxes(
            boxes,
            scores,
            score_threshold=CONFIDENCE,
            nms_threshold=0.45
        )

        if len(indexes) > 0:

            for index in indexes.flatten():

                final_detections.append(
                    class_items[int(index)]
                )

    return final_detections


# ==========================================
# 7. TILED YOLO DETECTION
# ==========================================

def detect_waste_objects(image):

    tiles = generate_tiles(image)

    all_detections = []

    print("\n========== TILED DETECTION ==========")

    print("Image Size:", image.shape)
    print("Number of Tiles:", len(tiles))

    for tile_number, tile_data in enumerate(tiles, start=1):

        tile = tile_data["image"]

        offset_x = tile_data["x"]
        offset_y = tile_data["y"]

        print(
            f"Processing Tile {tile_number}/{len(tiles)}"
        )

        results = model.predict(
            source=tile,
            conf=CONFIDENCE,
            iou=IOU_THRESHOLD,
            imgsz=INFERENCE_SIZE,
            max_det=MAX_DETECTIONS,
            verbose=False
        )

        result = results[0]

        if result.boxes is None:
            continue

        for box in result.boxes:

            class_id = int(box.cls[0])

            confidence = float(box.conf[0])

            x1, y1, x2, y2 = box.xyxy[0].tolist()

            # Convert tile coordinates to original image coordinates

            x1 += offset_x
            x2 += offset_x

            y1 += offset_y
            y2 += offset_y

            all_detections.append({
                "class_id": class_id,
                "class_name": str(
                    result.names[class_id]
                ),
                "confidence": confidence,
                "box": [x1, y1, x2, y2]
            })

    raw_count = len(all_detections)

    # Remove duplicate overlapping detections

    final_detections = remove_duplicate_boxes(
        all_detections
    )

    print("Raw Tile Detections:", raw_count)
    print("After Duplicate Removal:", len(final_detections))

    print("=====================================\n")

    return final_detections, raw_count


# ==========================================
# 8. MATERIAL COUNTING
# ==========================================

def calculate_summary(detections):

    summary = {
        "Brick": 0,
        "Concrete": 0,
        "Metal": 0,
        "Plastic": 0,
        "Wood": 0
    }

    recognized = []

    for item in detections:

        material = MATERIALS.get(
            normalize_class(item["class_name"])
        )

        if material is None:

            print(
                "Unknown model class:",
                item["class_name"]
            )

            continue

        summary[material] += 1

        recognized.append({
            "class": material,
            "confidence": round(
                item["confidence"] * 100, 2
            ),
            "recommendation": RECOMMENDATIONS[material],
            "box": item["box"]
        })

    total_objects = sum(summary.values())

    return total_objects, summary, recognized


# ==========================================
# 9. DRAW DETECTION BOXES
# ==========================================

def draw_detections(image, detections):

    output = image.copy()

    class_colors = {
        "Brick": (0, 100, 255),
        "Concrete": (255, 150, 0),
        "Metal": (0, 200, 100),
        "Plastic": (255, 0, 200),
        "Wood": (0, 200, 255)
    }

    for index, item in enumerate(detections, start=1):

        material = MATERIALS.get(
            normalize_class(item["class_name"])
        )

        if material is None:
            continue

        x1, y1, x2, y2 = [
            int(v) for v in item["box"]
        ]

        confidence = item["confidence"] * 100

        color = class_colors[material]

        cv2.rectangle(
            output,
            (x1, y1),
            (x2, y2),
            color,
            2
        )

        label = (
            f"{material} {confidence:.1f}%"
        )

        cv2.putText(
            output,
            label,
            (x1, max(y1 - 8, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2
        )

    return output


# ==========================================
# 10. PDF REPORT
# ==========================================

def generate_pdf_report(total, summary, detections):

    path = os.path.join(
        REPORT_FOLDER,
        "C&D_Waste_Report.pdf"
    )

    pdf = canvas.Canvas(path, pagesize=A4)

    width, height = A4

    y = height - 60

    def check_page(space=70):

        nonlocal y

        if y < space:

            pdf.showPage()

            y = height - 60

    pdf.setFont("Helvetica-Bold", 19)

    pdf.drawString(
        50, y,
        "C&D Waste Detection Report"
    )

    y -= 45

    pdf.setFont("Helvetica-Bold", 14)

    pdf.drawString(
        50, y,
        f"Total Detected Objects: {total}"
    )

    y -= 40

    pdf.setFont("Helvetica-Bold", 14)

    pdf.drawString(
        50, y,
        "Material-wise Detection Summary"
    )

    y -= 30

    pdf.setFillColor(colors.lightgrey)

    pdf.rect(50, y - 6, 490, 25, fill=1, stroke=0)

    pdf.setFillColor(colors.black)

    pdf.setFont("Helvetica-Bold", 11)

    pdf.drawString(60, y + 2, "Material")

    pdf.drawString(300, y + 2, "Object Count")

    y -= 30

    pdf.setFont("Helvetica", 11)

    for material, count in summary.items():

        check_page()

        pdf.drawString(60, y, material)

        pdf.drawString(300, y, str(count))

        y -= 23

    y -= 25

    pdf.setFont("Helvetica-Bold", 14)

    check_page()

    pdf.drawString(
        50, y,
        "Individual Object Details"
    )

    y -= 30

    for index, item in enumerate(detections, start=1):

        check_page(100)

        pdf.setFont("Helvetica-Bold", 11)

        pdf.drawString(
            60, y,
            f"Object {index}: {item['class']}"
        )

        y -= 20

        pdf.setFont("Helvetica", 10)

        pdf.drawString(
            70, y,
            f"Confidence: {item['confidence']}%"
        )

        y -= 20

        pdf.drawString(
            70, y,
            "Management: " + item["recommendation"]
        )

        y -= 30

    if not detections:

        pdf.drawString(
            60, y,
            "No recognized waste objects detected."
        )

    pdf.save()

    return path


# ==========================================
# 11. HOME PAGE
# ==========================================

@app.route("/")
def home():

    return render_template("index.html")


# ==========================================
# 12. PREDICTION ROUTE
# ==========================================

@app.route("/predict", methods=["POST"])
def predict():

    if "image" not in request.files:

        return "Image upload field is missing.", 400

    file = request.files["image"]

    if not file.filename:

        return "Please select an image.", 400

    filename = secure_filename(file.filename)

    unique_name = str(uuid.uuid4()) + "_" + filename

    image_path = os.path.join(
        UPLOAD_FOLDER,
        unique_name
    )

    file.save(image_path)

    image = cv2.imread(image_path)

    if image is None:

        return "Invalid image file.", 400

    try:

        # Run tiled detection

        raw_detections, raw_count = detect_waste_objects(
            image
        )

        # Calculate material counts

        total, summary, detections = calculate_summary(
            raw_detections
        )

        # Terminal results

        print("\n========== FINAL RESULTS ==========")

        print("Raw Detections:", raw_count)

        print("Recognized Objects:", total)

        for material, count in summary.items():

            print(f"{material}: {count}")

        for index, item in enumerate(detections, start=1):

            print(
                f"Object {index}: {item['class']} "
                f"- {item['confidence']}%"
            )

        print("===================================\n")

        # Draw boxes

        annotated = draw_detections(
            image,
            raw_detections
        )

        result_filename = "result_" + unique_name

        result_path = os.path.join(
            RESULT_FOLDER,
            result_filename
        )

        if not cv2.imwrite(result_path, annotated):

            return "Could not save result image.", 500

        result_image = url_for(
            "static",
            filename="results/" + result_filename
        )

        # Generate report

        generate_pdf_report(
            total,
            summary,
            detections
        )

        return render_template(
            "index.html",
            result_image=result_image,
            summary=summary,
            detections=detections,
            total_objects=total,
            raw_count=raw_count,
            report_available=True
        )

    except Exception as error:

        print("ERROR:", str(error))

        return f"Detection error: {str(error)}", 500


# ==========================================
# 13. DOWNLOAD REPORT
# ==========================================

@app.route("/download-report")
def download_report():

    report_path = os.path.join(
        REPORT_FOLDER,
        "C&D_Waste_Report.pdf"
    )

    if not os.path.exists(report_path):

        return "Please run detection first.", 404

    return send_file(
        report_path,
        as_attachment=True,
        download_name="C&D_Waste_Report.pdf"
    )


# ==========================================
# 14. RUN FLASK
# ==========================================

if __name__ == "__main__":

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )
