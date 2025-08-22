# Integrantes de equipo 
# Barajas Salas Gloria Abigail
# Juárez Sánchez José Alberto
# Robles García Diego


import os
import re
from collections import Counter
import numpy as np
import pickle
from nltk.corpus import stopwords
import nltk
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import Adam
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, 
    precision_score, 
    recall_score, 
    f1_score, 
    confusion_matrix, 
    classification_report
)

# Asegurarse de tener los stopwords descargados
nltk.download('stopwords')

def limpiar_texto(texto):
    texto = re.sub(r'[^\w\s]', '', texto)
    texto = ' '.join([word for word in texto.split() if word.isalpha()])
    stop_words = set(stopwords.words('english'))
    words = [word for word in texto.split() if word not in stop_words and len(word) > 2]
    return ' '.join(words)

def procesar_documentos(directorio):
    """
    Procesa todos los documentos en un directorio
    """
    documentos = []
    for nombre_archivo in os.listdir(directorio):
        if nombre_archivo.endswith('.txt'):
            ruta_archivo = os.path.join(directorio, nombre_archivo)
            with open(ruta_archivo, 'r', encoding='utf-8') as archivo:
                texto = archivo.read()
                texto_limpio = limpiar_texto(texto)
                documentos.append(texto_limpio)
    return documentos

def evaluar_modelo(modelo, X_test, y_test, threshold=0.5):
    """
    Evalúa el modelo y calcula métricas de rendimiento
    """
    y_pred_proba = modelo.predict(X_test).flatten()
    y_pred = (y_pred_proba > threshold).astype(int)
    
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    
    print("\n--- Métricas de Evaluación ---")
    print(f"Precisión: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"Exactitud: {accuracy:.4f}")
    print(f"F1-Score: {f1:.4f}")
    
    cm = confusion_matrix(y_test, y_pred)
    print("\nMatriz de Confusión:")
    print(cm)
    
    print("\nReporte de Clasificación:")
    print(classification_report(y_test, y_pred, 
                                target_names=['Negativo', 'Positivo']))
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1
    }

def main():
    print("Procesando documentos...")
    documentos_pos = procesar_documentos('pos')
    documentos_neg = procesar_documentos('neg')
    
    print("Creando vocabulario...")
    vocab = Counter()
    for doc in documentos_pos + documentos_neg:
        vocab.update(doc.split())
    
    print(f'Tamaño del vocabulario original: {len(vocab)}')
    
    vocab_reducido = {palabra: freq for palabra, freq in vocab.items() if freq > 1}
    print(f'Tamaño del vocabulario reducido: {len(vocab_reducido)}')
    
    with open('vocabulario.txt', 'w', encoding='utf-8') as f:
        for palabra, freq in vocab_reducido.items():
            f.write(f'{palabra}\t{freq}\n')
    
    todos_documentos = documentos_pos + documentos_neg
    etiquetas = np.array([1]*len(documentos_pos) + [0]*len(documentos_neg))
    
    X_train, X_test, y_train, y_test = train_test_split(
        todos_documentos, etiquetas, test_size=0.2, random_state=42
    )
    
    print("Preparando datos para el modelo...")
    tokenizer = Tokenizer(num_words=len(vocab_reducido))
    tokenizer.fit_on_texts(X_train)
    
    X_train_matrix = tokenizer.texts_to_matrix(X_train, mode='tfidf')
    X_test_matrix = tokenizer.texts_to_matrix(X_test, mode='tfidf')
    
    print("Creando y entrenando el modelo...")
    model = Sequential([
        Dense(128, activation='relu', input_shape=(len(vocab_reducido),)),
        Dropout(0.5),
        Dense(64, activation='relu'),
        Dropout(0.3),
        Dense(1, activation='sigmoid')
    ])
    
    model.compile(optimizer=Adam(learning_rate=0.001),
                  loss='binary_crossentropy',
                  metrics=['accuracy'])
    
    history = model.fit(
        X_train_matrix, y_train,
        epochs=10,
        batch_size=32,
        validation_split=0.1,
        verbose=1
    )
    
    print("Evaluando el modelo...")
    metricas = evaluar_modelo(model, X_test_matrix, y_test)
    
    print("Guardando modelo y tokenizer...")
    model.save('modelo_sentimientos.h5')
    with open('tokenizer.pickle', 'wb') as handle:
        pickle.dump(tokenizer, handle, protocol=pickle.HIGHEST_PROTOCOL)
    
    print("¡Modelo y tokenizer guardados!")

if __name__ == "__main__":
    main()
