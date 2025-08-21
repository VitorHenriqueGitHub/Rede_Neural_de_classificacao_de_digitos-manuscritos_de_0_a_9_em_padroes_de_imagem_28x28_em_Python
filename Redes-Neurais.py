import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten
from tensorflow.keras.datasets import mnist
from tensorflow.keras.utils import to_categorical

# Carregando o dataset MNIST
(x_treino, y_treino), (x_teste, y_teste) = mnist.load_data()

# Normalizando os dados
x_treino = x_treino / 255.0
x_teste = x_teste / 255.0

# Convertendo as classes para one-hot encoding
y_treino = to_categorical(y_treino, 10)
y_teste = to_categorical(y_teste, 10)

# Construindo o modelo
modelo = Sequential([
    Flatten(input_shape=(28, 28)),  # Achata a entrada 28x28 para um vetor 1D
    Dense(128, activation='relu'),  # Camada oculta com 128 neurônios
    Dense(10, activation='softmax')  # Camada de saída para 10 classes
])

# Compilando o modelo
modelo.compile(optimizer='adam', 
               loss='categorical_crossentropy', 
               metrics=['accuracy'])

# Treinando o modelo
modelo.fit(x_treino, y_treino, epochs=5, batch_size=32, validation_data=(x_teste, y_teste))

# Avaliando o modelo
perda, acuracia = modelo.evaluate(x_teste, y_teste)
print(f"Acurácia no conjunto de teste: {acuracia * 100:.2f}%")