# C&D Waste Management System

## AI-Based Construction & Demolition Waste Detection

This project is an AI-based Construction and Demolition waste management system using computer vision and YOLOv11.

### Waste Classes

- Brick
- Concrete
- Metal
- Plastic
- Wood

### Technologies

- Python
- YOLOv11
- Ultralytics
- Flask
- OpenCV
- HTML
- CSS
- JavaScript
- Chart.js
- ReportLab
- Roboflow

### Dataset

- Training images: 69
- Validation images: 19
- Test images: 10
- Total images: 98
- Classes: 5

### Model

YOLOv11n

Validation metrics obtained during training:

- mAP50: 73.6%
- mAP50-95: 67.0%

### Features

- C&D waste image upload
- Automatic waste detection
- Bounding-box visualization
- Detection confidence
- Material counting
- Waste summary chart
- Waste-management recommendations
- PDF report generation
- PDF report download

### Project Structure

CC&D_Waste_Project
+-- app.py
+-- train.py
+-- requirements.txt
+-- README.md
+-- yolo11n.pt
+-- dataset
+-- models
+-- templates
+-- static
+-- uploads
+-- runs
+-- venv

### Running the Application

Activate the virtual environment:

.\venv\Scripts\Activate.ps1

Run the Flask application:

python app.py

Open in a browser:

http://127.0.0.1:5000

### Note

The reported mAP values are validation metrics obtained from the available validation dataset and should not be interpreted as guaranteed real-world performance.

## Application Screenshots

### Home Page
![Home Page](./screenshots/home-page.png)

### Detection Result
![Detection Result](./screenshots/detection-result.png)

### Material-wise Object Count
![Material Count](./screenshots/material-count.png)

### Waste Management Recommendations
![Waste Recommendations](./screenshots/waste-recommendations.png)

### Complete Application Output
![Full Output](./screenshots/full-output.png)
## Project Presentation

## Project Presentation

[Download Project PPT](PPT/CD_Waste_Management_Presentation%20-%20Copy.pptx)