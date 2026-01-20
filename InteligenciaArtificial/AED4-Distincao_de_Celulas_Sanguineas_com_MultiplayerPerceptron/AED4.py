import os
import numpy as np
import cv2
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, roc_curve, auc
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models

# =============================
# 1. CARREGAMENTO DAS IMAGENS
# =============================

DATASET_PATH = "cell_images"   # Ajuste se estiver em outro local

classes = ["Uninfected", "Parasitized"]

X = []
y = []

for label, cls in enumerate(classes):
    folder = os.path.join(DATASET_PATH, cls)
    for img_name in os.listdir(folder):
        img_path = os.path.join(folder, img_name)

        img = cv2.imread(img_path)

        if img is None:
            continue

        # Redimensionar
        img = cv2.resize(img, (64, 64))

        # Converter para cinza (opcional)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # Normalização
        img = img / 255.0

        # Flatten para MLP (64x64 = 4096)
        X.append(img.flatten())
        y.append(label)

X = np.array(X)
y = np.array(y)

print("Total de imagens carregadas:", len(X))

# =============================
# 2. TREINO / TESTE
# =============================

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# =============================
# 3. MODELO MLP
# =============================

model = models.Sequential([
    layers.Input(shape=(4096,)),
    layers.Dense(256, activation='relu'),
    layers.Dense(128, activation='relu'),
    layers.Dense(64, activation='relu'),
    layers.Dense(1, activation='sigmoid')
])

model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])

model.summary()

# =============================
# 4. TREINAMENTO
# =============================

history = model.fit(
    X_train, y_train,
    validation_split=0.2,
    epochs=10,
    batch_size=32
)

# =============================
# 5. AVALIAÇÃO
# =============================

loss, accuracy = model.evaluate(X_test, y_test)
print("\nAcurácia no teste:", accuracy)

# =============================
# 6. MATRIZ DE CONFUSÃO
# =============================

y_pred = (model.predict(X_test) > 0.5).astype("int32")

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(5,4))
plt.imshow(cm, cmap="Blues")
plt.title("Matriz de Confusão")
plt.xlabel("Predito")
plt.ylabel("Verdadeiro")
plt.colorbar()
plt.show()

# =============================
# 7. CURVA ROC E AUC
# =============================

y_pred_prob = model.predict(X_test).ravel()

fpr, tpr, _ = roc_curve(y_test, y_pred_prob)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(6,5))
plt.plot(fpr, tpr)
plt.plot([0,1], [0,1], linestyle="--")
plt.title(f"Curva ROC (AUC = {roc_auc:.4f})")
plt.xlabel("Falso Positivo")
plt.ylabel("Verdadeiro Positivo")
plt.show()

# =============================
# 8. CURVA DE PERDA
# =============================

plt.figure(figsize=(6,5))
plt.plot(history.history["loss"], label="Treino")
plt.plot(history.history["val_loss"], label="Validação")
plt.title("Curva de Perda (Loss)")
plt.xlabel("Épocas")
plt.ylabel("Loss")
plt.legend()
plt.show()
