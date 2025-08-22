import os
import cv2
import numpy as np
import tensorflow as tf
from keras_facenet import FaceNet
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from mtcnn.mtcnn import MTCNN
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import pickle

# Configuração para evitar problemas com a GPU no TensorFlow
try:
    gpus = tf.config.experimental.list_physical_devices('GPU')
    if gpus:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
except Exception as e:
    print(f"Erro ao configurar a GPU: {e}")

# --- PARTE 1: CARREGAMENTO DE DADOS E TREINAMENTO DO CLASSIFICADOR ---
# Vamos carregar imagens reais para treinar o classificador.
# Você precisa de uma pasta 'dataset' com subpastas para cada pessoa (ex: 'dataset/Leonard', 'dataset/Sheldon').
# Cada subpasta deve conter imagens dessa pessoa.

print("--- Carregando imagens do dataset para treinamento ---")

dataset_path = 'dataset'
if not os.path.exists(dataset_path):
    print(f"Erro: A pasta '{dataset_path}' não foi encontrada.")
    print("Por favor, crie a pasta 'dataset' e adicione subpastas com as imagens de cada pessoa.")
    exit()

# Inicializa o modelo FaceNet que a biblioteca 'keras_facenet' gerencia
# O modelo será baixado automaticamente na primeira vez que for executado
facenet_model = FaceNet()

def load_images_and_extract_features_with_augmentation(dataset_path, model):
    """
    Carrega imagens do disco, aplica aumento de dados e extrai os embeddings
    faciais usando o modelo FaceNet.
    """
    X_features = []
    y_labels = []

    # Configurar o gerador de aumento de dados para incluir brilho e outros ajustes
    datagen = ImageDataGenerator(
        rotation_range=25,  # Aumento da rotação
        width_shift_range=0.25, # Aumento do deslocamento horizontal
        height_shift_range=0.25, # Aumento do deslocamento vertical
        shear_range=0.25, # Aumento do cisalhamento
        zoom_range=[0.7, 1.3], # Aumento do zoom
        horizontal_flip=True,
        brightness_range=[0.6, 1.4],  # Novo: Ajuste de brilho
        fill_mode='nearest'
    )
    
    # Itera sobre cada subpasta (cada pessoa) no dataset
    for class_name in os.listdir(dataset_path):
        class_path = os.path.join(dataset_path, class_name)
        if not os.path.isdir(class_path):
            continue
        
        print(f"Processando e aumentando dados para: {class_name}")
        
        # Encontra todas as imagens para a pessoa
        image_files = [os.path.join(class_path, f) for f in os.listdir(class_path) if f.endswith(('.jpg', '.jpeg', '.png'))]
        
        for image_path in image_files:
            img = cv2.imread(image_path)
            if img is None:
                continue

            # Redimensionar para o tamanho esperado pelo FaceNet
            img = cv2.resize(img, (160, 160))
            img = np.expand_dims(img, axis=0)
            
            # A função de extração da biblioteca já cuida do pré-processamento
            embeddings = model.embeddings(img)

            # Extrair embeddings da imagem original
            X_features.append(embeddings.flatten())
            y_labels.append(class_name)

            # Gerar 20 imagens aumentadas para cada imagem original
            i = 0
            for batch in datagen.flow(img, batch_size=1):
                augmented_embeddings = model.embeddings(batch)
                X_features.append(augmented_embeddings.flatten())
                y_labels.append(class_name)
                i += 1
                if i >= 20: # Gera 20 imagens aumentadas
                    break
            
    return np.array(X_features), np.array(y_labels)

# Extrair as características do dataset, agora com aumento de dados
X_data, y_labels = load_images_and_extract_features_with_augmentation(dataset_path, facenet_model)

# Codificar os rótulos de string para inteiros
le = LabelEncoder()
y_encoded = le.fit_transform(y_labels)

# Dividir os dados em treinamento e validação para avaliar a precisão
X_train, X_val, y_train, y_val = train_test_split(X_data, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded)

# Treinar o classificador RandomForest com ajuste de hiperparâmetros
print("\n--- Ajustando hiperparâmetros do classificador RandomForest ---")
param_grid = {
    'n_estimators': [50, 100],
    'max_depth': [None, 10],
    'min_samples_split': [2, 5]
}

classifier = RandomForestClassifier(random_state=42)
grid_search = GridSearchCV(classifier, param_grid, cv=3, n_jobs=-1, verbose=1)
grid_search.fit(X_train, y_train)

# Usar o melhor modelo encontrado pelo GridSearchCV
best_classifier = grid_search.best_estimator_

# Avaliar o modelo no conjunto de validação
y_pred = best_classifier.predict(X_val)
accuracy = accuracy_score(y_val, y_pred)
print(f"\n--- Precisão do modelo no conjunto de validação: {accuracy:.2f} ---")

print("--- Treinamento do classificador concluído. ---")
# Salvar o LabelEncoder e o melhor classificador treinado
with open('classifier.pkl', 'wb') as f:
    pickle.dump(best_classifier, f)
with open('label_encoder.pkl', 'wb') as f:
    pickle.dump(le, f)

print("Classificador e LabelEncoder salvos como 'classifier.pkl' e 'label_encoder.pkl'.")

# --- PARTE 2: SISTEMA DE RECONHECIMENTO FACIAL ---
print("\n--- Carregando modelos e classificadores para reconhecimento facial ---")

# Carregar o modelo de detecção de faces MTCNN
face_detector = MTCNN()

# Carregar o classificador e o LabelEncoder treinados
try:
    with open('classifier.pkl', 'rb') as f:
        face_classifier = pickle.load(f)
    with open('label_encoder.pkl', 'rb') as f:
        le = pickle.load(f)
    # Carregar o modelo FaceNet para uso
    face_feature_extractor = FaceNet()
except (FileNotFoundError, OSError):
    print("Erro: Arquivos de modelo não encontrados. Por favor, execute a Parte 1 do script primeiro.")
    exit()

# Função para prever a classe de uma face
def predict_face(face_image):
    """
    Recebe uma imagem de face e retorna a classe prevista.
    """
    # Redimensionar para o tamanho esperado pelo FaceNet
    face_image = cv2.resize(face_image, (160, 160))
    
    # Pré-processar e extrair os embeddings
    face_image = np.expand_dims(face_image, axis=0)
    embeddings = face_feature_extractor.embeddings(face_image)
    
    # Fazer a previsão com o classificador RandomForest
    predictions = face_classifier.predict_proba(embeddings.reshape(1, -1))[0]
    predicted_class_index = np.argmax(predictions)
    
    # Obter o nome e a probabilidade
    predicted_class_name = le.inverse_transform([predicted_class_index])[0]
    confidence = predictions[predicted_class_index]
    
    # Adicionar o recurso de depuração
    print("\n--- Resultados de previsão detalhados ---")
    for i, prob in enumerate(predictions):
        class_name = le.inverse_transform([i])[0]
        print(f"Probabilidade para {class_name}: {prob:.4f}")

    # Limiar de confiança para classificar como "desconhecido"
    CONFIDENCE_THRESHOLD = 0.3 # Reduzido para permitir previsões menos confiantes
    
    if confidence < CONFIDENCE_THRESHOLD:
        # Se a confiança for baixa, use "desconhecido" mas mostre a melhor adivinhação
        final_name = f"Desconhecido ({predicted_class_name})"
    else:
        final_name = predicted_class_name
    
    return final_name, confidence

# Função principal para processar a imagem
def recognize_faces_in_image(image_path):
    """
    Carrega uma imagem, detecta faces, as classifica e exibe o resultado.
    """
    print(f"Processando imagem: {image_path}")
    
    # Ler a imagem com OpenCV
    image = cv2.imread(image_path)
    if image is None:
        print(f"Erro: Não foi possível carregar a imagem em {image_path}")
        return
        
    # Converter a imagem para RGB, que é o formato esperado pelo MTCNN
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # Detectar faces na imagem
    faces = face_detector.detect_faces(image_rgb)
    
    print(f"\nEncontradas {len(faces)} faces.")
    
    # Loop através de cada face detectada
    for face in faces:
        x, y, width, height = face['box']
        
        try:
            face_roi = image[y:y+height, x:x+width]
            predicted_name, confidence = predict_face(face_roi)
        except Exception as e:
            print(f"Erro ao classificar a face: {e}")
            predicted_name = "desconhecido"
            confidence = 0.0

        # Desenhar a caixa delimitadora e o texto na imagem original
        font_scale = min(width, height) / 100.0
        thickness = int(font_scale * 2)

        cv2.rectangle(image, (x, y), (x + width, y + height), (0, 255, 0), thickness)
        text = f"{predicted_name}: {confidence:.2f}"
        cv2.putText(image, text, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 255, 0), thickness)

    # Criar um nome de arquivo para a imagem de saída
    output_filename = os.path.splitext(image_path)[0] + "_output.jpg"
    
    # Salvar a imagem resultante
    cv2.imwrite(output_filename, image)
    print(f"\nResultado salvo em: {output_filename}")

# --- Execução Principal ---
if __name__ == '__main__':
    # Define o caminho para a imagem de teste
    test_image_path = 'transferir.jpg'
    
    # Verifica se os arquivos de modelo já existem, se sim, pula o treinamento
    if os.path.exists('classifier.pkl') and os.path.exists('label_encoder.pkl'):
        print("\nModelos treinados encontrados. Executando reconhecimento facial.")
    else:
        print("\nModelos não encontrados. Treinando o classificador...")
        
    if os.path.exists(test_image_path):
        recognize_faces_in_image(test_image_path)
    else:
        print(f"Erro: O arquivo de teste '{test_image_path}' não foi encontrado.")
        print("Por favor, coloque a imagem na mesma pasta do script ou altere o caminho no código.")