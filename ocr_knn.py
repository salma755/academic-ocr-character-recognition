import pandas as pd
import numpy as np
import cv2
import tkinter as tk
from tkinter import filedialog
from PIL import Image, ImageTk
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
import joblib
import os
import matplotlib.colors as mcolors

# ================================
#  1. Feature Extraction (Hu + Pixels)
# ================================
def extract_features(img):
    m = cv2.moments(img)
    hu = cv2.HuMoments(m)
    for i in range(7):
        if hu[i] != 0:
            hu[i] = -1 * np.sign(hu[i]) * np.log10(np.abs(hu[i]))
        else:
            hu[i] = 0
    hu = hu.flatten()
    pixels = cv2.resize(img, (14, 14)).flatten() / 255.0
    return np.hstack([pixels, hu])


def preprocess(img):
    if len(img.shape) == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, img = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    coords = cv2.findNonZero(img)
    if coords is None: return np.zeros((28, 28), dtype=np.uint8)
    x, y, w, h = cv2.boundingRect(coords)
    img = img[y:y + h, x:x + w]
    pad = int(max(w, h) * 0.2)
    img = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    img = cv2.resize(img, (28, 28))
    return img

# ================================
#  2. Training MODEL
# ================================
MODEL_F = "academic_v3_100k.pkl"
SCALER_F = "scaler_v3_100k.pkl"

if os.path.exists(MODEL_F) and os.path.exists(SCALER_F):
    knn = joblib.load(MODEL_F)
    scaler = joblib.load(SCALER_F)
else:
    print(" Training the upgraded model (100 thousand samples)...")
    df = pd.read_csv("A_Z Handwritten Data.csv").sample(frac=1).reset_index(drop=True).head(100000)
    y_train = df.iloc[:, 0].values
    X_train = [extract_features(preprocess(r.reshape(28, 28).astype("uint8"))) for r in df.iloc[:, 1:].values]

    scaler = StandardScaler()
    X_train = scaler.fit_transform(np.array(X_train))
    knn = KNeighborsClassifier(n_neighbors=5, weights='distance', n_jobs=-1)
    knn.fit(X_train, y_train)
    joblib.dump(knn, MODEL_F)
    joblib.dump(scaler, SCALER_F)
# ================================
#  3. GUI and Advanced Word Segmentation Logic
# ================================
class OCRApp:
    def __init__(self, root):
        self.root = root
        self.root.title("🧠 Academic OCR System - Word Spacing Edition")
        self.root.geometry("1400x950")
        self.root.configure(bg="#f8f9fa")

        self.primary_color = "#1e293b"
        self.accent_color = "#10b981"
        self.bg_color = "#f8f9fa"
        self.panel_color = "#ffffff"
        self.text_color = "#0f172a"
        self.sub_text_color = "#64748b"

        # Header
        header = tk.Frame(root, bg=self.primary_color, height=80)
        header.pack(fill="x", side="top")
        header.pack_propagate(False)

        tk.Label(header, text="🧠 Smart OCR System (With Word Detection)", bg=self.primary_color, fg="#f1f5f9",
                 font=("Segoe UI", 22, "bold")).pack(side="left", padx=30, pady=20)

        self.upload_btn = tk.Button(header, text="📂 Upload Image", command=self.run, bg=self.accent_color, fg="white",
                                    font=("Segoe UI", 12, "bold"), relief="flat", padx=25, cursor="hand2",
                                    activebackground="#059669", activeforeground="white")
        self.upload_btn.pack(side="right", padx=30, pady=18)

        # Main layout
        self.main_layout = tk.Frame(root, bg=self.bg_color)
        self.main_layout.pack(fill="both", expand=True, padx=30, pady=30)

        # Canvas Frame (Left)
        self.canvas_frame = tk.Frame(self.main_layout, bg=self.panel_color, bd=1, relief="solid")
        self.canvas_frame.pack(side="left", fill="both", expand=True, padx=(0, 15))

        self.canvas = tk.Canvas(self.canvas_frame, bg=self.panel_color, bd=0, highlightthickness=0)
        self.canvas.pack(fill="both", expand=True, padx=10, pady=10)
        self.img_on_canvas = self.canvas.create_image(0, 0, anchor=tk.NW)

        # Sidebar Frame (Right)
        self.sidebar = tk.Frame(self.main_layout, bg=self.panel_color, width=380, bd=1, relief="solid")
        self.sidebar.pack(side="right", fill="both", padx=(15, 0))
        self.sidebar.pack_propagate(False)

        tk.Label(self.sidebar, text="RECOGNITION RESULT", bg=self.panel_color, fg=self.sub_text_color,
                 font=("Segoe UI", 11, "bold")).pack(anchor="w", padx=25, pady=(30, 8))

        result_box = tk.Frame(self.sidebar, bg="#f1f5f9", bd=0)
        result_box.pack(fill="both", expand=True, padx=25, pady=(0, 25))

        self.result_var = tk.StringVar(value="Waiting for input...")
        self.result_label = tk.Label(result_box, textvariable=self.result_var, font=("Consolas", 20, "bold"),
                                     bg="#f1f5f9", fg=self.text_color, anchor="nw", justify="left", wraplength=330,
                                     padx=20, pady=20)
        self.result_label.pack(fill="both", expand=True)

        self.original_cv_img = None

    def run(self):
        path = filedialog.askopenfilename()
        if not path: return
        self.original_cv_img = cv2.imread(path)
        if self.original_cv_img is None: return

        detected_chars = self.detect_characters()
        self.update_ui_with_results(detected_chars)

    def detect_characters(self):
        img = self.original_cv_img.copy()
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # زيادة تحسين الثنائية لتقليل الضوضاء وزيادة دقة الاستخلاص
        blurred = cv2.GaussianBlur(gray, (3, 3), 0)
        _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        detected_chars = []
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            if h > 14 and w > 4 and (h * w) > 60:
                roi = preprocess(thresh[y:y + h, x:x + w])
                feat = scaler.transform([extract_features(roi)])
                pred = knn.predict(feat)[0]
                char = chr(int(pred) + 65)
                detected_chars.append({'x': x, 'y': y, 'w': w, 'h': h, 'label': char})
        return detected_chars

    def update_ui_with_results(self, detected_chars):
        if not detected_chars:
            self.result_var.set("No characters detected.")
            self.show_image_on_canvas(self.original_cv_img)
            return

        # 1. الترتيب العمودي المبدئي (حسب الأسطر)
        detected_chars.sort(key=lambda d: d['y'])

        avg_h = np.mean([d['h'] for d in detected_chars])
        avg_w = np.mean([d['w'] for d in detected_chars])
        y_threshold = avg_h * 0.6

        lines = []
        current_line = [detected_chars[0]]
        for char in detected_chars[1:]:
            if abs(char['y'] - current_line[-1]['y']) <= y_threshold:
                current_line.append(char)
            else:
                lines.append(current_line)
                current_line = [char]
        lines.append(current_line)

        # 2. الترتيب الأفقي داخل كل سطر مع حساب مسافات الكلمات (Space Detection)
        sorted_elements = []
        space_width_threshold = avg_w * 0.8  # إذا كانت الفجوة أكبر من 80% من متوسط عرض الحروف، نعتبرها مسافة كلمة

        for line_idx, line in enumerate(lines):
            line.sort(key=lambda d: d['x'])  # ترتيب من اليسار لليمين

            for i in range(len(line)):
                sorted_elements.append(line[i])
                # فحص ما إذا كان هناك فجوة كبيرة بين الحرف الحالي والحرف القادم لإضافة مسافة
                if i < len(line) - 1:
                    current_char = line[i]
                    next_char = line[i + 1]
                    gap = next_char['x'] - (current_char['x'] + current_char['w'])

                    if gap > space_width_threshold:
                        # إضافة عنصر وهمي يمثل المسافة "Space" لتطابق الصورة مع الـ Result تماماً
                        sorted_elements.append({
                            'is_space': True,
                            'x': current_char['x'] + current_char['w'],
                            'y': current_char['y'],
                            'w': int(gap),
                            'h': current_char['h']
                        })
            if line_idx < len(lines) - 1:
                sorted_elements.append({'is_newline': True})
        img_with_boxes = self.original_cv_img.copy()
        final_string = ""
        box_colors = list(mcolors.TABLEAU_COLORS.values())
        color_index = 0

        for element in sorted_elements:
            if 'is_newline' in element:
                final_string += "\n"
                continue

            if 'is_space' in element:
                final_string += " "
                continue
            final_string += element['label']
            color = self.hex_to_bgr(box_colors[color_index % len(box_colors)])

            cv2.rectangle(img_with_boxes, (element['x'], element['y']),
                          (element['x'] + element['w'], element['y'] + element['h']), color, 3)
            self.draw_fancy_label(img_with_boxes, element['label'], (element['x'], element['y']), color)
            color_index += 1

        self.result_var.set(final_string)
        self.show_image_on_canvas(img_with_boxes)

    def draw_fancy_label(self, img, text, pos, color):
        font = cv2.FONT_HERSHEY_DUPLEX
        scale = 0.9
        thickness = 2
        (text_width, text_height), _ = cv2.getTextSize(text, font, scale, thickness)
        text_bg_pos = (pos[0], pos[1] - text_height - 10)
        cv2.rectangle(img, text_bg_pos, (pos[0] + text_width, pos[1]), color, -1)
        cv2.putText(img, text, (pos[0], pos[1] - 8), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)

    def hex_to_bgr(self, hex_color):
        rgb = mcolors.hex2color(hex_color)
        return (int(rgb[2] * 255), int(rgb[1] * 255), int(rgb[0] * 255))

    def show_image_on_canvas(self, cv_img):
        if cv_img is None: return
        h, w = cv_img.shape[:2]
        frame_w = self.canvas_frame.winfo_width() - 20
        frame_h = self.canvas_frame.winfo_height() - 20

        if frame_w <= 1 or frame_h <= 1:
            frame_w, frame_h = 950, 750

        scale_factor = min(frame_w / w, frame_h / h)

        if scale_factor < 1.0:
            displayed_img = cv2.resize(cv_img, (int(w * scale_factor), int(h * scale_factor)),
                                       interpolation=cv2.INTER_AREA)
        else:
            displayed_img = cv_img

        rgb = cv2.cvtColor(displayed_img, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        self.tk_img = ImageTk.PhotoImage(pil_img)
        self.canvas.config(scrollregion=(0, 0, pil_img.size[0], pil_img.size[1]))
        self.canvas.itemconfig(self.img_on_canvas, image=self.tk_img)


if __name__ == "__main__":
    root = tk.Tk()
    app = OCRApp(root)
    root.mainloop()