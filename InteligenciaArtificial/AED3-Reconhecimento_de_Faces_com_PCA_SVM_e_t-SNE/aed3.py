import os
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.manifold import TSNE

IMG_HEIGHT = 112
IMG_WIDTH = 92
IMG_SHAPE = (IMG_HEIGHT, IMG_WIDTH)
N_COMPONENTS = 50
DATA_PATH = './att_faces'

def carregar_dados(data_path):
    X = []
    y = []
    
    print("Carregando e processando imagens...")
    
    for i in range(1, 41):
        subject_dir = os.path.join(data_path, f's{i}')
        
        for j in range(1, 11):
            img_path = os.path.join(subject_dir, f'{j}.pgm')
            
            try:
                img = Image.open(img_path).convert('L')
                
                img = img.resize((IMG_WIDTH, IMG_HEIGHT))
                
                img_data = np.array(img).flatten()
                
                X.append(img_data)
                y.append(i)
                
            except FileNotFoundError:
                print(f"Erro: Arquivo não encontrado {img_path}")
                return None, None

    print(f"Total de {len(X)} imagens carregadas.")
    return np.array(X), np.array(y)

def plotar_tsne(X_pca, y):
    print("Calculando projeção t-SNE... (isso pode levar um momento)")
    tsne = TSNE(n_components=2, perplexity=30, max_iter=1000, random_state=42)
    X_tsne = tsne.fit_transform(X_pca)
    
    plt.figure(figsize=(12, 10))
    scatter = plt.scatter(X_tsne[:, 0], X_tsne[:, 1], c=y, cmap='jet', alpha=0.7)
    plt.title('Projeção t-SNE dos Vetores PCA (Coloridos por Classe)')
    plt.xlabel('Componente t-SNE 1')
    plt.ylabel('Componente t-SNE 2')
    
    handles, labels = scatter.legend_elements(prop='colors')
    legend_labels = [f'Suj. {i}' for i in np.unique(y)]
    if len(legend_labels) > 20:
         step = len(legend_labels) // 20
         plt.legend(handles[::step], legend_labels[::step], bbox_to_anchor=(1.05, 1), loc='upper left')
    else:
         plt.legend(handles, legend_labels, bbox_to_anchor=(1.05, 1), loc='upper left')

    plt.tight_layout()
    plt.savefig('tsne_projection.png')
    print("Gráfico t-SNE salvo como 'tsne_projection.png'")
    plt.show()

def plotar_matriz_confusao(X_pca, y, class_names):
    print("Calculando Matriz de Confusão com 5-fold CV...")
    svm_cv = SVC(kernel='rbf', C=1.0, gamma='scale', random_state=42)
    
    y_pred = cross_val_predict(svm_cv, X_pca, y, cv=5)
    
    cm = confusion_matrix(y, y_pred, labels=class_names)
    
    fig, ax = plt.subplots(figsize=(12, 12))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    disp.plot(ax=ax, cmap='Blues', xticks_rotation='vertical')
    
    ax.set_title('Matriz de Confusão (Validação Cruzada 5-fold)')
    ax.tick_params(axis='x', labelsize=8)
    ax.tick_params(axis='y', labelsize=8)
    
    plt.tight_layout()
    plt.savefig('confusion_matrix_cv5.png')
    print("Matriz de Confusão salva como 'confusion_matrix_cv5.png'")
    plt.show()

def classificar_imagem(caminho_img_teste, pca, model, X_base, y_base):
    try:
        img_teste = Image.open(caminho_img_teste).convert('L').resize((IMG_WIDTH, IMG_HEIGHT))
        img_teste_data = np.array(img_teste).flatten().reshape(1, -1)
        
        img_teste_pca = pca.transform(img_teste_data)
        
        classe_prevista = model.predict(img_teste_pca)[0]
        
        probabilidades = model.predict_proba(img_teste_pca)[0]
        
        classes_top5_indices = np.argsort(probabilidades)[::-1][:5]
        classes_top5 = model.classes_[classes_top5_indices]
        confiancas_top5 = probabilidades[classes_top5_indices]
        
        print(f"\n--- Classificação da Imagem: {caminho_img_teste} ---")
        print(f"Classe Prevista: Sujeito {classe_prevista}")

        print("\nTop-5 Classes Mais Prováveis:")
        for i in range(5):
            print(f"  {i+1}. Sujeito {classes_top5[i]} (Confiança: {confiancas_top5[i]:.2%})")
            
        plt.figure(figsize=(12, 8))
        ax1 = plt.subplot(3, 5, 3)
        ax1.imshow(img_teste, cmap='gray')
        ax1.set_title(f"Imagem de Teste\nPrevisto: Suj. {classe_prevista}", fontsize=12)
        ax1.axis('off')
        
        print(f"Buscando as 9 imagens do Sujeito {classe_prevista} na base...")
        
        indices_classe_prevista = np.where(y_base == classe_prevista)[0]
        
        imagens_classe_prevista = []
        for idx in indices_classe_prevista:
            if not np.array_equal(X_base[idx], img_teste_data[0]):
                imagens_classe_prevista.append(X_base[idx])
            if len(imagens_classe_prevista) == 9:
                break
        
        plt.suptitle(f"Imagens da Classe Prevista (Sujeito {classe_prevista})", fontsize=16, y=1.05)
        for i, img_data in enumerate(imagens_classe_prevista):
            ax = plt.subplot(3, 5, 6 + i) 
            ax.imshow(img_data.reshape(IMG_SHAPE), cmap='gray')
            ax.axis('off')
            
        plt.tight_layout()
        nome_arquivo_saida = f'classificacao_sujeito_{classe_prevista}.png'
        plt.savefig(nome_arquivo_saida)
        print(f"Saída da classificação dinâmica salva como '{nome_arquivo_saida}'")
        plt.show()

    except FileNotFoundError:
        print(f"Erro: Imagem de teste não encontrada em {caminho_img_teste}")
    except Exception as e:
        print(f"Erro ao classificar imagem: {e}")


def main():
    X, y = carregar_dados(DATA_PATH)
    if X is None:
        print("Falha ao carregar dados. Verifique o caminho (DATA_PATH) e a estrutura das pastas.")
        return
        
    n_samples, n_features = X.shape
    n_classes = len(np.unique(y))
    class_names = np.unique(y)
    
    print(f"\nDados carregados: {n_samples} amostras, {n_features} features, {n_classes} classes.")

    print(f"Aplicando PCA para reduzir para {N_COMPONENTS} componentes...")
    pca = PCA(n_components=N_COMPONENTS, svd_solver='randomized', whiten=True, random_state=42)
    X_pca = pca.fit_transform(X)
    
    print(f"Dimensão original: {n_features}")
    print(f"Dimensão reduzida: {X_pca.shape[1]}")
    
    print("Treinando modelo SVM (kernel RBF) com todos os dados...")
    svm_model = SVC(kernel='rbf', C=1.0, gamma='scale', probability=True, random_state=42)
    svm_model.fit(X_pca, y)
    print("Modelo treinado.")
    
    plotar_matriz_confusao(X_pca, y, class_names)
    
    plotar_tsne(X_pca, y)

    caminho_teste_exemplo = os.path.join(DATA_PATH, 's5', '1.pgm') 
    classificar_imagem(caminho_teste_exemplo, pca, svm_model, X, y)

    caminho_teste_exemplo_2 = os.path.join(DATA_PATH, 's12', '9.pgm') 
    classificar_imagem(caminho_teste_exemplo_2, pca, svm_model, X, y)

if __name__ == "__main__":
    main()