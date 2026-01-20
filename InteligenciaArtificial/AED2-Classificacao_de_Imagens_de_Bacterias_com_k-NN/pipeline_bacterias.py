import os
from pathlib import Path
import numpy as np
import cv2
from tqdm import tqdm
from skimage.feature import local_binary_pattern, graycomatrix, graycoprops
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import GroupShuffleSplit, GroupKFold, GridSearchCV
from sklearn.metrics import f1_score, classification_report, confusion_matrix, roc_curve, auc, ConfusionMatrixDisplay, make_scorer
import matplotlib.pyplot as plt
import joblib
import pandas as pd

#  Parâmetros 
IMAGE_SIZE = 128
LBP_P = 8
LBP_R = 1
GLCM_LEVELS = 32
GLCM_DISTANCES = [1, 2]
GLCM_ANGLES = [0, np.pi/4, np.pi/2, 3*np.pi/4]
CLAHE_CLIP = 2.0
CLAHE_TILE = (8, 8)
RANDOM_STATE = 42

#  Funções utilitárias 
def letterbox_to_square(img, size=IMAGE_SIZE):
    """Pad a imagem para quadrado (cor de fundo preto) e redimensiona para size x size."""
    h, w = img.shape[:2]
    dim = max(h, w)
    top = (dim - h) // 2
    bottom = dim - h - top
    left = (dim - w) // 2
    right = dim - w - left
    padded = cv2.copyMakeBorder(img, top, bottom, left, right,
                                borderType=cv2.BORDER_CONSTANT, value=[0, 0, 0])
    resized = cv2.resize(padded, (size, size), interpolation=cv2.INTER_AREA)
    return resized

def preprocess_image_bgr(bgr_img):
    """Recebe BGR (cv2.imread) -> retorna imagem CLAHE em uint8 (0-255) e em float [0,1]."""
    square = letterbox_to_square(bgr_img, size=IMAGE_SIZE)
    gray = cv2.cvtColor(square, cv2.COLOR_BGR2GRAY)  # uint8
    clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP, tileGridSize=CLAHE_TILE)
    img_clahe = clahe.apply(gray)  # uint8 0-255
    img_float = img_clahe.astype(np.float32) / 255.0
    return img_clahe, img_float

def extract_lbp_features(img_clahe):
    """LBP uniforme (P=8,R=1) -> histograma com P+2 bins normalizado."""
    lbp = local_binary_pattern(img_clahe, LBP_P, LBP_R, method='uniform')
    # bins: 0..P+1 (P+2 bins)
    bins = np.arange(0, LBP_P+3)  # edges: 0..P+2
    hist, _ = np.histogram(lbp.ravel(), bins=bins, density=True)
    return hist  # soma = 1 (normalizado)

def extract_glcm_features(img_clahe):
    """Quantiza para 32 níveis e calcula graycoprops (média sobre dist×ang): contrast, homogeneity, energy, correlation."""
    # quantize 0..GLCM_LEVELS-1
    quant = (img_clahe.astype(np.float32) / 255.0 * (GLCM_LEVELS - 1)).round().astype(np.uint8)
    glcm = graycomatrix(quant, distances=GLCM_DISTANCES, angles=GLCM_ANGLES,
                        levels=GLCM_LEVELS, symmetric=True, normed=True)
    props = ['contrast', 'homogeneity', 'energy', 'correlation']
    feats = []
    for p in props:
        m = graycoprops(glcm, p)  # shape (len(dist), len(angle))
        feats.append(np.mean(m))   # média sobre dist×ang
    return np.array(feats)

def global_stats(img_float):
    """Média, desvio e mediana da imagem pós-CLAHE (imagem float [0,1])."""
    return np.array([np.mean(img_float), np.std(img_float), np.median(img_float)])

def extract_features_from_bgr(bgr_img):
    """Pipeline completo: preprocess -> LBP -> GLCM -> estatísticas -> concatena."""
    img_clahe, img_float = preprocess_image_bgr(bgr_img)
    lbp_hist = extract_lbp_features(img_clahe)
    glcm_feats = extract_glcm_features(img_clahe)
    stats = global_stats(img_float)
    return np.concatenate([lbp_hist, glcm_feats, stats])  # vetor final

#  Construir dataset (features, labels, groups) 
def build_dataset(data_dir):
    data_dir = Path(data_dir)
    classes = {'Parasitized': 1, 'Uninfected': 0}
    features = []
    labels = []
    groups = []
    paths = []
    for cls_name, label in classes.items():
        folder = data_dir / cls_name
        if not folder.exists():
            print(f"[aviso] pasta {folder} não encontrada, pulando.")
            continue
        for img_path in tqdm(list(folder.glob('*')), desc=f"lendo {cls_name}"):
            if img_path.suffix.lower() not in ['.jpg', '.jpeg', '.png', '.bmp']:
                continue
            img = cv2.imread(str(img_path))
            if img is None:
                print("não conseguiu ler", img_path)
                continue
            feats = extract_features_from_bgr(img)
            features.append(feats)
            labels.append(label)
            # extrair group: prefixo antes de '_IMG' conforme enunciado
            stem = img_path.stem
            grp = stem.split('_IMG')[0] if '_IMG' in stem else stem
            groups.append(grp)
            paths.append(str(img_path))
    X = np.vstack(features)
    y = np.array(labels)
    groups = np.array(groups)
    return X, y, groups, paths

#  Treino / Validação por grupos 
def train_and_evaluate(data_dir, model_out="knn_pipeline.joblib"):
    print("Construindo dataset...")
    X, y, groups, paths = build_dataset(data_dir)
    print("Dataset shape:", X.shape, y.shape)

    # Holdout por grupos (20% teste)
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_STATE)
    train_idx, test_idx = next(gss.split(X, y, groups))
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    groups_train = groups[train_idx]  # para passar ao GridSearch

    # Pipeline e grid
    pipe = Pipeline([('scaler', StandardScaler()), ('knn', KNeighborsClassifier())])
    param_grid = {
        'knn__n_neighbors': [1,3,5,7,9],
        'knn__weights': ['uniform', 'distance'],
        'knn__metric': ['euclidean', 'manhattan']
    }
    scorer = make_scorer(f1_score, average='macro')
    cv = GroupKFold(n_splits=5)
    grid = GridSearchCV(pipe, param_grid, cv=cv, scoring=scorer, n_jobs=-1, verbose=2, return_train_score=True)

    print("Rodando GridSearchCV (com GroupKFold)...")
    grid.fit(X_train, y_train, groups=groups_train)  # crucial passar groups aqui

    print("melhores parâmetros:", grid.best_params_)
    print("melhor score cv (F1_macro):", grid.best_score_)

    # Avaliação no conjunto de teste (segurança: usar o estimador re-treinado com hyperparâmetros ótimos)
    best = grid.best_estimator_
    y_pred = best.predict(X_test)
    print("F1_macro (teste):", f1_score(y_test, y_pred, average='macro'))
    print(classification_report(y_test, y_pred, target_names=['Uninfected', 'Parasitized']))

    # Matriz de confusão
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(cm, display_labels=['Uninfected', 'Parasitized'])
    disp.plot()
    plt.title("Matriz de Confusão (teste)")
    plt.show()

    # ROC e AUC (binário) - verificar se predict_proba disponível
    if hasattr(best, "predict_proba"):
        y_proba = best.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        roc_auc = auc(fpr, tpr)
        plt.figure()
        plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.4f}")
        plt.plot([0,1], [0,1], '--')
        plt.xlabel("FPR")
        plt.ylabel("TPR")
        plt.title("Curva ROC (teste)")
        plt.legend()
        plt.show()
    else:
        print("Modelo não tem predict_proba (improvável para KNN).")

    # Curva de validação (score vs k) a partir dos resultados do GridSearch
    results = pd.DataFrame(grid.cv_results_)
    # agrupar por n_neighbors e tirar média
    results['n_neighbors'] = results['param_knn__n_neighbors'].astype(int)
    mean_by_k = results.groupby('n_neighbors')['mean_test_score'].mean().reset_index()
    plt.figure()
    plt.plot(mean_by_k['n_neighbors'], mean_by_k['mean_test_score'], marker='o')
    plt.xlabel("k (n_neighbors)")
    plt.ylabel("F1_macro (CV média)")
    plt.title("Validação: F1_macro vs k")
    plt.show()

    # salvar modelo final
    joblib.dump(grid, model_out)
    print("Modelo (GridSearchCV) salvo em:", model_out)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="./imagens_celulas", help="pasta com Parasitized/ e Uninfected/")
    parser.add_argument("--out", type=str, default="knn_pipeline.joblib")
    args = parser.parse_args()
    train_and_evaluate(args.data_dir, args.out)
