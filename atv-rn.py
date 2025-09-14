import numpy as np
import matplotlib.pyplot as plt

# Garante que os resultados aleatórios sejam os mesmos a cada execução
np.random.seed(42)

# --- PARTE 1: DEFINIÇÃO DO PROBLEMA E DADOS ---
X_raw = np.array([
    [0.5, 0.5],   # Dentro
    [0.8, 0.8],   # Fora
    [-0.4, 0.3],  # Dentro
    [-1.0, -1.0], # Fora
    [0.1, -0.2],  # Dentro
    [-0.9, 0.8],  # Fora
    [0.0, 0.0],   # Dentro
    [1.1, 1.2]    # Fora
])

# Rótulos corretos (0 para Fora, 1 para Dentro)
y = np.array([1, 0, 1, 0, 1, 0, 1, 0])

# Conversão para one-hot encoding
y_one_hot = np.zeros((y.size, 2))
y_one_hot[np.arange(y.size), y] = 1

# Adição da coluna de bias à entrada
X_bias = np.hstack([np.ones((X_raw.shape[0], 1)), X_raw])


# --- PARTE 2: ARQUITETURA DA REDE MLP (2-4-2) ---
class MLP:
    def __init__(self, input_size=2, hidden_size=4, output_size=2):
        # Pesos agora são inicializados aleatoriamente para o aprendizado
        self.W1 = np.random.uniform(low=-1, high=1, size=(input_size + 1, hidden_size))
        self.W2 = np.random.uniform(low=-1, high=1, size=(hidden_size + 1, output_size))

    def _sigmoid(self, x):
        return 1 / (1 + np.exp(-x))

    def _sigmoid_derivative(self, x):
        return x * (1 - x)

    def forward(self, X):
        # Camada Oculta
        z1 = np.dot(X, self.W1)
        a1 = self._sigmoid(z1)
        a1_bias = np.hstack([np.ones((a1.shape[0], 1)), a1])
        # Camada de Saída
        z2 = np.dot(a1_bias, self.W2)
        a2 = self._sigmoid(z2)
        return a2, a1, a1_bias

    # --- PARTE 4: TREINAMENTO DA REDE ---
    def train(self, X, y, eta=0.1, epochs=5000):
        """
        Executa o treinamento da rede usando backpropagation.
        """
        error_history = []
        print("--- INÍCIO DO TREINAMENTO ---")
        for epoch in range(epochs):
            y_pred, a1, a1_bias = self.forward(X)

            # Cálculo do Erro
            error = y - y_pred
            mse = np.mean(np.square(error))
            error_history.append(mse)

            # Backpropagation
            delta_output = error * self._sigmoid_derivative(y_pred)
            grad_W2 = np.dot(a1_bias.T, delta_output)

            delta_hidden = np.dot(delta_output, self.W2.T)[:, 1:] * self._sigmoid_derivative(a1)
            grad_W1 = np.dot(X.T, delta_hidden)

            # Atualização dos pesos
            self.W2 += eta * grad_W2
            self.W1 += eta * grad_W1

            if (epoch + 1) % 1000 == 0:
                print(f"Época {epoch + 1}/{epochs}, Erro (MSE): {mse:.6f}")

        print("--- FIM DO TREINAMENTO ---")
        return error_history

    def predict(self, X):
        """
        Faz previsões com a rede treinada.
        """
        probabilities, _, _ = self.forward(X)
        # Retorna a classe com a maior probabilidade (0 ou 1)
        return np.argmax(probabilities, axis=1)

# --- PARTE 5: AVALIAÇÃO DO MODELO ---
def avaliar_modelo(y_true, y_pred):
    """
    Calcula e exibe a matriz de confusão e as métricas de desempenho.
    """
    print("\n\n--- AVALIAÇÃO DE PERFORMANCE DO MODELO ---")
    print(f"\nRespostas Corretas:    {y_true}")
    print(f"Previsões do Modelo:   {y_pred}")

    # Componentes da Matriz de Confusão
    TP = np.sum((y_true == 1) & (y_pred == 1))
    TN = np.sum((y_true == 0) & (y_pred == 0))
    FP = np.sum((y_true == 0) & (y_pred == 1))
    FN = np.sum((y_true == 1) & (y_pred == 0))

    # Matriz de Confusão
    print("\n--- Matriz de Confusão ---")
    print(f"\t\tPrevisto DENTRO (1) \t Previsto FORA (0)")
    print(f"Real DENTRO (1)\t\t{TP} (TP)\t\t\t {FN} (FN)")
    print(f"Real FORA (0)\t\t{FP} (FP)\t\t\t {TN} (TN)")

    # Métricas
    epsilon = 1e-8
    accuracy = (TP + TN) / (len(y_true) + epsilon)
    precision = TP / (TP + FP + epsilon)
    recall = TP / (TP + FN + epsilon)
    f1_score = 2 * (precision * recall) / (precision + recall + epsilon)

    print("\n--- Métricas de Performance ---")
    print(f"Acurácia: {accuracy:.4f} (Taxa de acertos geral)")
    print(f"Precisão: {precision:.4f} (Dos que previu como 'Dentro', quantos acertou)")
    print(f"Recall:   {recall:.4f} (Dos que eram realmente 'Dentro', quantos encontrou)")
    print(f"F1-Score: {f1_score:.4f} (Média harmônica entre precisão e recall)")

# --- GERAÇÃO DE GRÁFICOS ---
def plot_results(X, y, error_history):
    """
    Gera gráficos para visualizar os dados e a curva de aprendizado.
    """
    plt.figure(figsize=(16, 7))

    # Gráfico 1: Dados e Fronteira de Decisão
    plt.subplot(1, 2, 1)
    pontos_dentro = X[y == 1]
    pontos_fora = X[y == 0]
    plt.scatter(pontos_dentro[:, 0], pontos_dentro[:, 1], c='red', label='Dentro (Classe 1)', edgecolor='k', s=100)
    plt.scatter(pontos_fora[:, 0], pontos_fora[:, 1], c='blue', label='Fora (Classe 0)', edgecolor='k', s=100)
    circle = plt.Circle((0, 0), 1, color='green', fill=False, linestyle='--', linewidth=2, label='Fronteira Ideal')
    plt.gca().add_artist(circle)
    plt.title('Visualização do Problema de Classificação', fontsize=16)
    plt.xlabel('Coordenada X')
    plt.ylabel('Coordenada Y')
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.legend()
    plt.axis('equal')

    # Gráfico 2: Curva de Aprendizado (Erro vs. Épocas)
    plt.subplot(1, 2, 2)
    plt.plot(error_history, color='purple')
    plt.title('Curva de Aprendizado', fontsize=16)
    plt.xlabel('Época')
    plt.ylabel('Erro Quadrático Médio (MSE)')
    plt.grid(True)

    plt.tight_layout()
    plt.savefig('resultado_treinamento.png')
    print("\nGráfico 'resultado_treinamento.png' foi salvo com sucesso.")
    plt.show()

# --- EXECUÇÃO PRINCIPAL ---
if __name__ == "__main__":
    # 1. Instanciar a rede
    mlp = MLP(input_size=2, hidden_size=4, output_size=2)

    # 2. Treinar a rede (Parte 4)
    errors = mlp.train(X_bias, y_one_hot, eta=0.1, epochs=5000)

    # 3. Fazer previsões com o modelo treinado
    predictions = mlp.predict(X_bias)

    # 4. Avaliar o modelo (Parte 5)
    avaliar_modelo(y, predictions)

    # 5. Plotar os resultados
    plot_results(X_raw, y, errors)