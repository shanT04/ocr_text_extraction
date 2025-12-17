import cv2
import pytesseract
import matplotlib.pyplot as plt
import os

# SET TESSERACT PATH
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

file_name = "photo.jpg.png"

if not os.path.exists(file_name):
    print("Image not found")
    exit()

# LOAD IMAGE
image = cv2.imread(file_name)
rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# LIGHT PREPROCESSING (DO NOT OVERPROCESS)
gray = cv2.GaussianBlur(gray, (5, 5), 0)

# OCR CONFIG
config = r'--oem 3 --psm 6'

data = pytesseract.image_to_data(
    gray,
    output_type=pytesseract.Output.DICT,
    config=config
)

n = len(data["text"])
line_boxes = {}

for i in range(n):
    text = data["text"][i].strip()
    conf = int(data["conf"][i])

    if conf > 60 and text != "":
        x, y, w, h = (
            data["left"][i],
            data["top"][i],
            data["width"][i],
            data["height"][i],
        )

        # 🔴 WORD BOX
        cv2.rectangle(rgb, (x, y), (x + w, y + h), (255, 0, 0), 2)

        # 🟢 LINE GROUPING USING line_num
        line_id = data["line_num"][i]

        if line_id not in line_boxes:
            line_boxes[line_id] = [x, y, x + w, y + h]
        else:
            box = line_boxes[line_id]
            line_boxes[line_id] = [
                min(box[0], x),
                min(box[1], y),
                max(box[2], x + w),
                max(box[3], y + h),
            ]

# DRAW LINE BOXES
for box in line_boxes.values():
    cv2.rectangle(rgb, (box[0], box[1]), (box[2], box[3]), (0, 255, 0), 3)

# DISPLAY RESULT
plt.figure(figsize=(10, 12))
plt.imshow(rgb)
plt.title("Red = Words | Green = Lines (Tesseract OCR)")
plt.axis("off")
plt.show()

