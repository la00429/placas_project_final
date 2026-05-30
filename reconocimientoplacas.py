"""
================================================================================
RECONOCIMIENTO DE PLACAS COLOMBIANAS - SISTEMA DE MACHINE LEARNING
================================================================================
Autor: Generado por IA
Fecha: 2026-05-11
Descripción: Sistema completo de ANPR (Automatic Number Plate Recognition)
             para placas vehiculares colombianas usando:
             - YOLOv8 para detección de placas
             - Random Forest para clasificación Carro/Moto
             - EasyOCR para reconocimiento de caracteres
             - Validación con expresiones regulares

Formatos soportados:
  • Particulares (carros): ABC-123  → fondo amarillo, texto negro
  • Motocicletas: ABC-12 o ABC-123 → fondo amarillo, texto negro (más pequeña)
  • Servicio público: ABC-123      → fondo blanco, texto negro
  • Diplomáticas: CD-1234          → fondo azul, texto blanco
  • Remolques: R-12345             → fondo verde, texto blanco

REQUISITOS DE INSTALACIÓN:
  pip install ultralytics easyocr opencv-python-headless numpy scikit-learn
  pip install Pillow matplotlib imutils

  # Para GPU (opcional, recomendado):
  pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
================================================================================
"""

import cv2
import numpy as np
import re
import os
import json
from pathlib import Path
from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict
from collections import Counter

import matplotlib.pyplot as plt
from PIL import Image

# ──────────────────────────────────────────────────────────────────────────────
# 1. IMPORTACIONES DE ML
# ──────────────────────────────────────────────────────────────────────────────
try:
    from ultralytics import YOLO
except ImportError:
    raise ImportError("Instale ultralytics: pip install ultralytics")

try:
    import easyocr
except ImportError:
    raise ImportError("Instale easyocr: pip install easyocr")

try:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import classification_report, accuracy_score
except ImportError:
    raise ImportError("Instale scikit-learn: pip install scikit-learn")


# ──────────────────────────────────────────────────────────────────────────────
# 2. CONFIGURACIÓN Y CONSTANTES
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class Config:
    """Configuración global del sistema."""
    # Modelos
    YOLO_MODEL: str = "yolov8n.pt"          # YOLOv8 nano (rápido) o "yolov8s.pt"
    CONFIDENCE_THRESHOLD: float = 0.5       # Umbral de confianza YOLO
    IOU_THRESHOLD: float = 0.45

    # OCR
    OCR_LANGUAGES: Tuple[str, ...] = ("es", "en")
    OCR_GPU: bool = True

    # Clasificación
    VEHICLE_CLASSES: Tuple[str, ...] = ("carro", "moto", "desconocido")

    # Procesamiento de imagen
    PLATE_MIN_AREA: int = 2000
    PLATE_MAX_AREA: int = 500000

    # Colores de placas colombianas (HSV ranges)
    YELLOW_PLATE_HSV: Tuple[Tuple[int, int, int], Tuple[int, int, int]] = (
        (15, 80, 100), (35, 255, 255)       # Amarillo
    )
    WHITE_PLATE_HSV: Tuple[Tuple[int, int, int], Tuple[int, int, int]] = (
        (0, 0, 180), (180, 30, 255)          # Blanco
    )
    BLUE_PLATE_HSV: Tuple[Tuple[int, int, int], Tuple[int, int, int]] = (
        (100, 80, 80), (130, 255, 255)       # Azul
    )
    RED_PLATE_HSV: Tuple[Tuple[int, int, int], Tuple[int, int, int]] = (
        (0, 100, 100), (10, 255, 255)        # Rojo (carga pública)
    )
    GREEN_PLATE_HSV: Tuple[Tuple[int, int, int], Tuple[int, int, int]] = (
        (35, 80, 80), (85, 255, 255)         # Verde (remolques)
    )


CONFIG = Config()


# ──────────────────────────────────────────────────────────────────────────────
# 3. EXPRESIONES REGULARES PARA VALIDACIÓN DE PLACAS COLOMBIANAS
# ──────────────────────────────────────────────────────────────────────────────

class PlateValidator:
    """
    Validador de formatos de placas colombianas según normativa actual.

    Fuentes:
    - Ministerio de Transporte de Colombia
    - RUNT (Registro Único Nacional de Tránsito)
    """

    # Particulares (carros): 3 letras + 3 números
    PARTICULAR = re.compile(r'^[A-Z]{3}[-\s]?\d{3}$')

    # Motocicletas: 3 letras + 2 o 3 números
    MOTO = re.compile(r'^[A-Z]{3}[-\s]?\d{2,3}$')

    # Servicio público: 3 letras + 3 números
    PUBLICO = re.compile(r'^[A-Z]{3}[-\s]?\d{3}$')

    # Diplomáticas: CD/CC/M/OI/A + 4 dígitos
    DIPLOMATICA = re.compile(r'^(CD|CC|M|OI|A)[-\s]?\d{4}$')

    # Remolques/Semirremolques: R o S + 5 dígitos
    REMOLQUE = re.compile(r'^[RS][-\s]?\d{5}$')

    # Vehículos de colección
    COLECCION = re.compile(r'^[A-Z]{3}[-\s]?\d{3}$')

    @classmethod
    def validate(cls, text: str) -> Dict[str, any]:
        """
        Valida una placa y retorna información detallada.

        Args:
            text: Texto de la placa detectada

        Returns:
            Dict con: valido, tipo, formato_estandar, confianza
        """
        text_clean = text.upper().strip().replace(" ", "")

        if cls.PARTICULAR.match(text_clean):
            return {
                "valido": True,
                "tipo": "particular",
                "subtipo": "carro",
                "formato_estandar": text_clean[:3] + "-" + text_clean[-3:],
                "descripcion": "Vehículo particular (carro/camioneta)"
            }

        if cls.MOTO.match(text_clean) and len(text_clean.replace("-", "")) == 5:
            return {
                "valido": True,
                "tipo": "particular",
                "subtipo": "moto",
                "formato_estandar": text_clean[:3] + "-" + text_clean[-2:],
                "descripcion": "Motocicleta particular"
            }

        if cls.DIPLOMATICA.match(text_clean):
            prefijo = text_clean[:2] if text_clean[:2] in ["CD", "CC", "OI"] else text_clean[0]
            return {
                "valido": True,
                "tipo": "diplomatica",
                "subtipo": prefijo,
                "formato_estandar": prefijo + "-" + text_clean[-4:],
                "descripcion": f"Vehículo diplomático ({prefijo})"
            }

        if cls.REMOLQUE.match(text_clean):
            return {
                "valido": True,
                "tipo": "remolque",
                "subtipo": text_clean[0],
                "formato_estandar": text_clean[0] + "-" + text_clean[-5:],
                "descripcion": "Remolque/Semirremolque"
            }

        return {
            "valido": False,
            "tipo": "desconocido",
            "subtipo": None,
            "formato_estandar": text_clean,
            "descripcion": "Formato no reconocido"
        }


# ──────────────────────────────────────────────────────────────────────────────
# 4. EXTRACTOR DE CARACTERÍSTICAS PARA CLASIFICACIÓN CARRO/MOTO
# ──────────────────────────────────────────────────────────────────────────────

class FeatureExtractor:
    """
    Extrae características de la imagen de la placa para clasificación
    usando Random Forest.

    Características utilizadas:
    1. Relación de aspecto (ancho/alto)
    2. Área de la placa
    3. Densidad de texto (pixeles oscuros / área total)
    4. Proporción de color amarillo
    5. Proporción de color blanco
    6. Número de contornos detectados
    7. Desviación estándar de intensidad
    8. Momentos de Hu (invariantes a escala/rotación)
    """

    @staticmethod
    def extract(plate_image: np.ndarray) -> np.ndarray:
        """
        Extrae vector de características de la imagen de la placa.

        Args:
            plate_image: Imagen BGR de la placa recortada

        Returns:
            np.ndarray: Vector de características (8 dimensiones)
        """
        if plate_image is None or plate_image.size == 0:
            return np.zeros(8)

        h, w = plate_image.shape[:2]
        gray = cv2.cvtColor(plate_image, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(plate_image, cv2.COLOR_BGR2HSV)

        # 1. Relación de aspecto
        aspect_ratio = w / h if h > 0 else 0

        # 2. Área
        area = w * h

        # 3. Densidad de texto (umbral invertido)
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        text_density = np.sum(thresh > 0) / area if area > 0 else 0

        # 4. Proporción de amarillo
        lower_yellow = np.array(CONFIG.YELLOW_PLATE_HSV[0])
        upper_yellow = np.array(CONFIG.YELLOW_PLATE_HSV[1])
        yellow_mask = cv2.inRange(hsv, lower_yellow, upper_yellow)
        yellow_ratio = np.sum(yellow_mask > 0) / area if area > 0 else 0

        # 5. Proporción de blanco
        lower_white = np.array(CONFIG.WHITE_PLATE_HSV[0])
        upper_white = np.array(CONFIG.WHITE_PLATE_HSV[1])
        white_mask = cv2.inRange(hsv, lower_white, upper_white)
        white_ratio = np.sum(white_mask > 0) / area if area > 0 else 0

        # 6. Número de contornos
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        num_contours = len(contours)

        # 7. Desviación estándar de intensidad
        std_intensity = np.std(gray)

        # 8. Primer momento de Hu (simplificado)
        moments = cv2.moments(gray)
        hu_moment = moments['mu20'] / moments['m00'] if moments['m00'] > 0 else 0

        features = np.array([
            aspect_ratio,
            np.log1p(area),
            text_density,
            yellow_ratio,
            white_ratio,
            num_contours,
            std_intensity,
            hu_moment
        ])

        return features


# ──────────────────────────────────────────────────────────────────────────────
# 5. CLASIFICADOR DE TIPO DE VEHÍCULO (RANDOM FOREST)
# ──────────────────────────────────────────────────────────────────────────────

class VehicleTypeClassifier:
    """
    Clasificador de tipo de vehículo usando Random Forest.

    Diferencia entre placas de carros y motos basándose en:
    - Relación de aspecto (motos suelen ser más verticales/cuadradas)
    - Tamaño relativo
    - Densidad de caracteres

    Referencia: Breiman, L. (2001). Random forests. Machine Learning, 45(1), 5-32.
    """

    def __init__(self):
        self.model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            random_state=42,
            class_weight='balanced'
        )
        self.scaler = StandardScaler()
        self.is_trained = False

    def train(self, X: np.ndarray, y: np.ndarray) -> Dict:
        """
        Entrena el clasificador.

        Args:
            X: Matriz de características (n_samples, n_features)
            y: Etiquetas (0=carro, 1=moto, 2=desconocido)

        Returns:
            Dict con métricas de entrenamiento
        """
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        self.model.fit(X_train_scaled, y_train)
        self.is_trained = True

        y_pred = self.model.predict(X_test_scaled)
        accuracy = accuracy_score(y_test, y_pred)

        # Construir labels y target_names dinámicamente: si alguna clase
        # no aparece en y_test (p. ej. 'desconocido'), classification_report
        # fallará si target_names tiene tamaño distinto. Tomamos las clases
        # presentes en y_test y en y_pred para cubrir ambos casos.
        unique_labels = np.unique(np.concatenate([y_test, y_pred])).tolist()
        target_names = []
        for lab in unique_labels:
            idx = int(lab)
            if idx < len(CONFIG.VEHICLE_CLASSES):
                target_names.append(CONFIG.VEHICLE_CLASSES[idx])
            else:
                target_names.append(f"class_{idx}")

        report = classification_report(
            y_test,
            y_pred,
            labels=unique_labels,
            target_names=target_names,
            zero_division=0
        )

        return {
            "accuracy": accuracy,
            "report": report,
            "feature_importance": dict(zip(
                ["aspect_ratio", "area", "text_density", "yellow_ratio", 
                 "white_ratio", "num_contours", "std_intensity", "hu_moment"],
                self.model.feature_importances_
            ))
        }

    def predict(self, features: np.ndarray) -> Tuple[str, float]:
        """
        Predice el tipo de vehículo.

        Args:
            features: Vector de características

        Returns:
            Tuple (clase_predicha, confianza)
        """
        if not self.is_trained:
            # Fallback: usar heurística basada en relación de aspecto
            aspect = features[0]
            if aspect > 2.5:
                return "carro", 0.7
            elif aspect > 1.5:
                return "moto", 0.6
            else:
                return "desconocido", 0.5

        features_scaled = self.scaler.transform(features.reshape(1, -1))
        proba = self.model.predict_proba(features_scaled)[0]
        pred_idx = np.argmax(proba)

        return CONFIG.VEHICLE_CLASSES[pred_idx], float(proba[pred_idx])


# ──────────────────────────────────────────────────────────────────────────────
# 6. DETECTOR DE PLACAS CON YOLO
# ──────────────────────────────────────────────────────────────────────────────

class PlateDetector:
    """
    Detector de placas usando YOLOv8.

    Estrategia:
    1. Usar YOLO pre-entrenado en COCO para detectar vehículos
    2. Dentro de la ROI del vehículo, aplicar segmentación por color para
       localizar la placa
    3. Recortar la región de la placa para OCR

    Referencia: Jocher, G., et al. (2023). ultralytics/yolov8. GitHub.
    """

    def __init__(self, model_path: str = None):
        """
        Inicializa el detector.

        Args:
            model_path: Ruta al modelo YOLO. Si es None, descarga yolov8n.pt
        """
        self.model_path = model_path or CONFIG.YOLO_MODEL
        print(f"[INFO] Cargando modelo YOLO: {self.model_path}")
        self.model = YOLO(self.model_path)
        print("[INFO] Modelo YOLO cargado correctamente")

    def detect_vehicles(self, image: np.ndarray) -> List[Dict]:
        """
        Detecta vehículos en la imagen.

        Args:
            image: Imagen BGR

        Returns:
            Lista de dicts con: bbox, class, confidence
        """
        results = self.model(image, conf=CONFIG.CONFIDENCE_THRESHOLD, verbose=False)
        detections = []

        # Clases COCO relevantes: car(2), motorcycle(3), bus(5), truck(7)
        vehicle_classes = {2: "carro", 3: "moto", 5: "bus", 7: "camion"}

        for result in results:
            boxes = result.boxes
            for box in boxes:
                cls_id = int(box.cls[0])
                if cls_id in vehicle_classes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    detections.append({
                        "bbox": (x1, y1, x2, y2),
                        "class": vehicle_classes[cls_id],
                        "confidence": float(box.conf[0])
                    })

        return detections

    def detect_plate_by_color(self, image: np.ndarray, vehicle_bbox: Tuple = None) -> List[Dict]:
        """
        Detecta placas usando segmentación por color (HSV).

        Estrategia específica para placas colombianas:
        - Amarillas: particulares (carros y motos)
        - Blancas: servicio público
        - Azules: diplomáticas
        - Rojas: carga pública
        - Verdes: remolques

        Args:
            image: Imagen BGR completa
            vehicle_bbox: Bounding box del vehículo (opcional)

        Returns:
            Lista de dicts con: bbox, color_type, confidence
        """
        if vehicle_bbox:
            x1, y1, x2, y2 = vehicle_bbox
            roi = image[y1:y2, x1:x2]
            offset_x, offset_y = x1, y1
        else:
            roi = image
            offset_x, offset_y = 0, 0

        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        plates = []

        color_ranges = {
            "amarilla": (CONFIG.YELLOW_PLATE_HSV, "particular"),
            "blanca": (CONFIG.WHITE_PLATE_HSV, "publico"),
            "azul": (CONFIG.BLUE_PLATE_HSV, "diplomatica"),
            "roja": (CONFIG.RED_PLATE_HSV, "carga_publica"),
            "verde": (CONFIG.GREEN_PLATE_HSV, "remolque")
        }

        for color_name, ((lower, upper), plate_type) in color_ranges.items():
            lower_np = np.array(lower)
            upper_np = np.array(upper)
            mask = cv2.inRange(hsv, lower_np, upper_np)

            # Operaciones morfológicas para limpiar
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            for cnt in contours:
                area = cv2.contourArea(cnt)
                if CONFIG.PLATE_MIN_AREA < area < CONFIG.PLATE_MAX_AREA:
                    x, y, w, h = cv2.boundingRect(cnt)
                    aspect_ratio = w / h if h > 0 else 0

                    # Filtrar por relación de aspecto típica de placas (2.0 - 6.0)
                    if 1.5 < aspect_ratio < 8.0:
                        plates.append({
                            "bbox": (x + offset_x, y + offset_y, x + w + offset_x, y + h + offset_y),
                            "color_type": color_name,
                            "plate_type": plate_type,
                            "confidence": min(area / 10000, 1.0),
                            "aspect_ratio": aspect_ratio,
                            "area": area
                        })

        # Ordenar por área (mayor primero) y eliminar duplicados superpuestos
        plates = sorted(plates, key=lambda x: x["area"], reverse=True)
        filtered_plates = []

        for plate in plates:
            is_duplicate = False
            for fp in filtered_plates:
                # Calcular IoU
                x1 = max(plate["bbox"][0], fp["bbox"][0])
                y1 = max(plate["bbox"][1], fp["bbox"][1])
                x2 = min(plate["bbox"][2], fp["bbox"][2])
                y2 = min(plate["bbox"][3], fp["bbox"][3])

                if x2 > x1 and y2 > y1:
                    inter = (x2 - x1) * (y2 - y1)
                    area1 = (plate["bbox"][2] - plate["bbox"][0]) * (plate["bbox"][3] - plate["bbox"][1])
                    area2 = (fp["bbox"][2] - fp["bbox"][0]) * (fp["bbox"][3] - fp["bbox"][1])
                    iou = inter / (area1 + area2 - inter)

                    if iou > 0.3:
                        is_duplicate = True
                        break

            if not is_duplicate:
                filtered_plates.append(plate)

        return filtered_plates


# ──────────────────────────────────────────────────────────────────────────────
# 7. RECONOCIMIENTO ÓPTICO DE CARACTERES (OCR)
# ──────────────────────────────────────────────────────────────────────────────

class PlateOCR:
    """
    Reconocimiento de caracteres de placas usando EasyOCR.

    EasyOCR es un motor OCR basado en deep learning que soporta
    múltiples idiomas y tiene buen rendimiento en texto de placas.

    Referencia: JaidedAI (2020). EasyOCR. GitHub.
    """

    def __init__(self, use_gpu: bool = None):
        """
        Inicializa el lector OCR.

        Args:
            use_gpu: Usar GPU para OCR. None = auto-detectar.
        """
        self.use_gpu = use_gpu if use_gpu is not None else CONFIG.OCR_GPU
        print(f"[INFO] Inicializando EasyOCR (GPU={self.use_gpu})...")
        self.reader = easyocr.Reader(
            list(CONFIG.OCR_LANGUAGES),
            gpu=self.use_gpu,
            verbose=False
        )
        print("[INFO] EasyOCR listo")

    def preprocess_for_ocr(self, plate_image: np.ndarray) -> np.ndarray:
        """
        Preprocesa la imagen de la placa para mejorar OCR.

        Pasos:
        1. Redimensionar a altura fija
        2. Convertir a escala de grises
        3. Aplicar umbralización adaptativa
        4. Dilatar/Erosionar para mejorar caracteres

        Args:
            plate_image: Imagen BGR de la placa

        Returns:
            Imagen preprocesada
        """
        # Redimensionar manteniendo aspecto
        target_height = 100
        h, w = plate_image.shape[:2]
        scale = target_height / h
        new_w = int(w * scale)
        resized = cv2.resize(plate_image, (new_w, target_height))

        # Convertir a gris
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)

        # Umbralización adaptativa
        binary = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, 11, 2
        )

        # Mejorar contraste
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)

        return enhanced

    def read_text(self, plate_image: np.ndarray) -> List[Dict]:
        """
        Lee texto de la imagen de la placa.

        Args:
            plate_image: Imagen BGR de la placa

        Returns:
            Lista de dicts con: text, confidence, bbox
        """
        preprocessed = self.preprocess_for_ocr(plate_image)

        # EasyOCR espera RGB
        rgb_image = cv2.cvtColor(preprocessed, cv2.COLOR_GRAY2RGB)

        results = self.reader.readtext(
            rgb_image,
            detail=1,
            paragraph=False,
            contrast_ths=0.1,
            adjust_contrast=0.5,
            filter_ths=0.5,
            text_threshold=0.4,
            low_text=0.3,
            link_threshold=0.3
        )

        detections = []
        for (bbox, text, conf) in results:
            # Limpiar texto: solo letras mayúsculas, números y guiones
            clean_text = re.sub(r'[^A-Z0-9\-]', '', text.upper())
            if len(clean_text) >= 3:  # Mínimo 3 caracteres
                detections.append({
                    "text": clean_text,
                    "confidence": float(conf),
                    "bbox": bbox
                })

        return detections

    def merge_detections(self, detections: List[Dict]) -> str:
        """
        Combina múltiples detecciones de OCR en un solo texto de placa.

        Estrategia:
        1. Ordenar por posición horizontal
        2. Concatenar textos
        3. Aplicar post-procesamiento

        Args:
            detections: Lista de detecciones OCR

        Returns:
            Texto combinado de la placa
        """
        if not detections:
            return ""

        # Ordenar por posición x promedio del bbox
        sorted_dets = sorted(detections, key=lambda d: np.mean([p[0] for p in d["bbox"]]))

        texts = [d["text"] for d in sorted_dets]
        merged = "".join(texts)

        # Post-procesamiento
        merged = merged.replace(" ", "")

        # Insertar guión si no existe y parece ser formato estándar
        if "-" not in merged and len(merged) >= 5:
            # Intentar separar letras y números
            match = re.match(r'^([A-Z]+)(\d+)$', merged)
            if match:
                merged = f"{match.group(1)}-{match.group(2)}"

        return merged


# ──────────────────────────────────────────────────────────────────────────────
# 8. PIPELINE COMPLETO DE RECONOCIMIENTO
# ──────────────────────────────────────────────────────────────────────────────

class ColombianPlateRecognizer:
    """
    Pipeline completo de reconocimiento de placas colombianas.

    Flujo de trabajo:
    1. Detección de vehículos (YOLO)
    2. Detección de placa por color (HSV)
    3. Clasificación Carro/Moto (Random Forest)
    4. OCR de caracteres (EasyOCR)
    5. Validación de formato
    6. Post-procesamiento y resultado final
    """

    def __init__(self, yolo_model: str = None, use_gpu: bool = True):
        """
        Inicializa el sistema completo.

        Args:
            yolo_model: Ruta al modelo YOLO
            use_gpu: Usar GPU para OCR
        """
        print("=" * 70)
        print("SISTEMA DE RECONOCIMIENTO DE PLACAS COLOMBIANAS")
        print("=" * 70)

        self.detector = PlateDetector(yolo_model)
        self.ocr = PlateOCR(use_gpu=use_gpu)
        self.classifier = VehicleTypeClassifier()
        self.validator = PlateValidator()
        self.feature_extractor = FeatureExtractor()

        print("[INFO] Sistema inicializado correctamente")
        print("=" * 70)

    def process_image(self, image_path: str, visualize: bool = True) -> Dict:
        """
        Procesa una imagen completa para reconocer placas.

        Args:
            image_path: Ruta a la imagen
            visualize: Mostrar resultados visualmente

        Returns:
            Dict con resultados completos
        """
        # Cargar imagen
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"No se pudo cargar la imagen: {image_path}")

        results = {
            "image_path": image_path,
            "vehicles_detected": [],
            "plates_detected": [],
            "final_plates": []
        }

        # Paso 1: Detectar vehículos
        print(f"\n[PROCESANDO] {image_path}")
        vehicles = self.detector.detect_vehicles(image)
        print(f"[DETECCIÓN] {len(vehicles)} vehículo(s) detectado(s)")

        # Si no hay vehículos, intentar detectar placas directamente
        if not vehicles:
            plates = self.detector.detect_plate_by_color(image)
            for plate in plates:
                plate_result = self._process_plate(image, plate, None)
                results["plates_detected"].append(plate_result)
        else:
            for vehicle in vehicles:
                v_result = {
                    "vehicle_type": vehicle["class"],
                    "vehicle_confidence": vehicle["confidence"],
                    "vehicle_bbox": vehicle["bbox"],
                    "plates": []
                }

                # Paso 2: Detectar placa dentro del vehículo
                plates = self.detector.detect_plate_by_color(image, vehicle["bbox"])
                print(f"  -> {vehicle['class']}: {len(plates)} placa(s) encontrada(s)")

                for plate in plates:
                    plate_result = self._process_plate(image, plate, vehicle)
                    v_result["plates"].append(plate_result)
                    results["plates_detected"].append(plate_result)

                results["vehicles_detected"].append(v_result)

        # Consolidar resultados finales
        results["final_plates"] = self._consolidate_results(results["plates_detected"])

        # Visualizar
        if visualize:
            self._visualize_results(image, results)

        return results

    def _process_plate(self, image: np.ndarray, plate: Dict, vehicle: Optional[Dict]) -> Dict:
        """
        Procesa una placa individual.
        """
        x1, y1, x2, y2 = plate["bbox"]
        plate_img = image[y1:y2, x1:x2]

        if plate_img.size == 0:
            return {"error": "Región de placa vacía"}

        # Extraer características y clasificar
        features = self.feature_extractor.extract(plate_img)
        vehicle_type_pred, vehicle_conf = self.classifier.predict(features)

        # OCR
        ocr_results = self.ocr.read_text(plate_img)
        raw_text = self.ocr.merge_detections(ocr_results)

        # Validar
        validation = self.validator.validate(raw_text)

        # Si el vehículo fue detectado por YOLO, usar esa clasificación
        if vehicle and vehicle["class"] in ["carro", "moto"]:
            final_vehicle_type = vehicle["class"]
            vehicle_type_source = "yolo"
        else:
            final_vehicle_type = vehicle_type_pred
            vehicle_type_source = "random_forest"

        return {
            "bbox": plate["bbox"],
            "color_type": plate["color_type"],
            "plate_type": plate["plate_type"],
            "raw_text": raw_text,
            "validation": validation,
            "vehicle_type_predicted": final_vehicle_type,
            "vehicle_type_source": vehicle_type_source,
            "vehicle_type_confidence": vehicle_conf,
            "ocr_detections": ocr_results,
            "features": features.tolist()
        }

    def _consolidate_results(self, plates: List[Dict]) -> List[Dict]:
        """
        Consolida resultados eliminando duplicados y seleccionando
        la mejor detección por placa.
        """
        if not plates:
            return []

        # Agrupar por texto similar
        groups = {}
        for plate in plates:
            text = plate.get("raw_text", "")
            if not text:
                continue

            # Usar primeras 3 letras como clave de agrupación
            key = re.sub(r'[^A-Z]', '', text[:3])
            if len(key) < 2:
                key = text[:3]

            if key not in groups:
                groups[key] = []
            groups[key].append(plate)

        final = []
        for key, group in groups.items():
            # Seleccionar el de mayor confianza OCR
            best = max(group, key=lambda p: max(
                [d["confidence"] for d in p.get("ocr_detections", [])] or [0]
            ))
            final.append(best)

        return final

    def _visualize_results(self, image: np.ndarray, results: Dict):
        """
        Visualiza los resultados sobre la imagen.
        """
        vis_image = image.copy()

        # Colores por tipo
        colors = {
            "carro": (0, 255, 0),
            "moto": (0, 165, 255),
            "bus": (255, 0, 0),
            "camion": (128, 0, 128),
            "desconocido": (128, 128, 128)
        }

        # Dibujar vehículos
        for v in results.get("vehicles_detected", []):
            x1, y1, x2, y2 = v["vehicle_bbox"]
            color = colors.get(v["vehicle_type"], (128, 128, 128))
            cv2.rectangle(vis_image, (x1, y1), (x2, y2), color, 2)
            label = f"{v['vehicle_type']}: {v['vehicle_confidence']:.2f}"
            cv2.putText(vis_image, label, (x1, y1 - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        # Dibujar placas
        for p in results.get("plates_detected", []):
            if "bbox" not in p:
                continue
            x1, y1, x2, y2 = p["bbox"]

            # Color según validación
            val = p.get("validation", {})
            if val.get("valido"):
                color = (0, 255, 0)
            else:
                color = (0, 0, 255)

            cv2.rectangle(vis_image, (x1, y1), (x2, y2), color, 2)

            text = p.get("raw_text", "N/A")
            vtype = p.get("vehicle_type_predicted", "?")
            ptype = val.get("tipo", "?")

            label = f"{text} | {vtype} | {ptype}"
            cv2.putText(vis_image, label, (x1, y1 - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        # Convertir BGR a RGB para matplotlib
        vis_rgb = cv2.cvtColor(vis_image, cv2.COLOR_BGR2RGB)

        plt.figure(figsize=(14, 10))
        plt.imshow(vis_rgb)
        plt.axis('off')
        plt.title("Reconocimiento de Placas Colombianas")
        plt.tight_layout()
        plt.savefig("resultado_placas.png", dpi=150, bbox_inches='tight')
        plt.show()

        print("[INFO] Visualización guardada en: resultado_placas.png")

    def print_results(self, results: Dict):
        """
        Imprime resultados de forma legible.
        """
        print("\n" + "=" * 70)
        print("RESULTADOS DEL RECONOCIMIENTO")
        print("=" * 70)

        print(f"\nImagen: {results['image_path']}")
        print(f"Vehículos detectados: {len(results['vehicles_detected'])}")
        print(f"Placas detectadas: {len(results['plates_detected'])}")

        for i, plate in enumerate(results["final_plates"], 1):
            print(f"\n--- PLACA #{i} ---")
            val = plate.get("validation", {})
            print(f"  Texto detectado: {plate.get('raw_text', 'N/A')}")
            print(f"  Formato válido: {'SÍ' if val.get('valido') else 'NO'}")
            print(f"  Tipo de placa: {val.get('descripcion', 'Desconocido')}")
            print(f"  Formato estándar: {val.get('formato_estandar', 'N/A')}")
            print(f"  Tipo de vehículo: {plate.get('vehicle_type_predicted', 'N/A')}")
            print(f"  Fuente clasificación: {plate.get('vehicle_type_source', 'N/A')}")
            print(f"  Color detectado: {plate.get('color_type', 'N/A')}")

        print("\n" + "=" * 70)


# ──────────────────────────────────────────────────────────────────────────────
# 9. ENTRENAMIENTO DEL CLASIFICADOR (DATOS SINTÉTICOS DE EJEMPLO)
# ──────────────────────────────────────────────────────────────────────────────

def generate_synthetic_training_data(n_samples: int = 500) -> Tuple[np.ndarray, np.ndarray]:
    """
    Genera datos sintéticos para entrenar el clasificador Carro/Moto.

    En un escenario real, deberías usar imágenes reales de placas
    etiquetadas manualmente.

    Características:
    - Carros: relación de aspecto alta (2.5-4.0), área grande, más contornos
    - Motos: relación de aspecto media (1.5-2.5), área menor, menos contornos
    """
    np.random.seed(42)

    n_carros = n_samples // 2
    n_motos = n_samples // 2

    # Carros
    carro_features = np.column_stack([
        np.random.normal(3.2, 0.5, n_carros),      # aspect_ratio
        np.random.normal(12, 1, n_carros),          # log(area)
        np.random.normal(0.25, 0.05, n_carros),     # text_density
        np.random.normal(0.6, 0.1, n_carros),       # yellow_ratio
        np.random.normal(0.1, 0.05, n_carros),      # white_ratio
        np.random.normal(12, 3, n_carros),          # num_contours
        np.random.normal(60, 10, n_carros),         # std_intensity
        np.random.normal(0.01, 0.005, n_carros)     # hu_moment
    ])

    # Motos
    moto_features = np.column_stack([
        np.random.normal(2.0, 0.4, n_motos),        # aspect_ratio
        np.random.normal(10, 1.2, n_motos),         # log(area)
        np.random.normal(0.30, 0.06, n_motos),      # text_density
        np.random.normal(0.55, 0.1, n_motos),       # yellow_ratio
        np.random.normal(0.15, 0.05, n_motos),      # white_ratio
        np.random.normal(8, 2, n_motos),            # num_contours
        np.random.normal(55, 12, n_motos),          # std_intensity
        np.random.normal(0.008, 0.004, n_motos)     # hu_moment
    ])

    X = np.vstack([carro_features, moto_features])
    y = np.array([0] * n_carros + [1] * n_motos)  # 0=carro, 1=moto

    return X, y


# ──────────────────────────────────────────────────────────────────────────────
# 10. FUNCIÓN PRINCIPAL
# ──────────────────────────────────────────────────────────────────────────────

def main():
    """
    Función principal de demostración.
    """
    # 1. Entrenar clasificador con datos sintéticos
    print("[ENTRENAMIENTO] Generando datos y entrenando clasificador...")
    X, y = generate_synthetic_training_data(n_samples=500)

    recognizer = ColombianPlateRecognizer(
        yolo_model="yolov8n.pt",
        use_gpu=False  # Cambiar a True si tienes GPU
    )

    metrics = recognizer.classifier.train(X, y)
    print(f"[ENTRENAMIENTO] Accuracy: {metrics['accuracy']:.3f}")
    print(f"[ENTRENAMIENTO] Reporte de clasificación:")
    print(metrics['report'])
    print(f"[ENTRENAMIENTO] Importancia de características:")
    for feat, imp in metrics['feature_importance'].items():
        print(f"  - {feat}: {imp:.3f}")

    # 2. Procesar imagen de ejemplo
    # NOTA: Reemplaza con la ruta a tu imagen
    test_image = "placa_ejemplo.jpg"

    if os.path.exists(test_image):
        results = recognizer.process_image(test_image, visualize=True)
        recognizer.print_results(results)

        # Guardar resultados en JSON
        with open("resultados.json", "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False, default=str)
        print("[INFO] Resultados guardados en: resultados.json")
    else:
        print(f"\n[ADVERTENCIA] No se encontró {test_image}")
        print("Para probar el sistema:")
        print("  1. Coloca una imagen de una placa colombiana en el directorio")
        print("  2. Renómbrala como 'placa_ejemplo.jpg'")
        print("  3. Ejecuta nuevamente este script")
        print("\nEl sistema está listo para usar con cualquier imagen.")


if __name__ == "__main__":
    main()