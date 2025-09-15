import numpy as np
import matplotlib.pyplot as plt

# Garante que os resultados aleatórios sejam os mesmos a cada execução
np.random.seed(42)

# --- PARTE 1: GERAÇÃO DE DADOS ---
def generate_data(num_samples=200):
    """Gera um conjunto de dados maior para o problema do círculo."""
    X = np.random.uniform(low=-1.5, high=1.5, size=(num_samples, 2))
    # A condição para estar dentro é x^2 + y^2 < 1
    # np.linalg.norm(X, axis=1) calcula a distância Euclidiana (sqrt(x^2 + y^2))
    y = (np.linalg.norm(X, axis=1) < 1).astype(int) # 1 se dentro, 0 se fora
    return X, y

# Gerando um conjunto de treinamento maior
X_raw, y = generate_data(num_samples=200)

# Conversão para one-hot encoding
y_one_hot = np.zeros((y.size, 2))
# Se y=1 (Dentro), y_one_hot = [0, 1]
# Se y=0 (Fora),  y_one_hot = [1, 0]
y_one_hot[np.arange(y.size), 1 - y] = 1 # Invertemos a lógica para corresponder (0->[1,0], 1->[0,1])

# Adição da coluna de bias à entrada
X_bias = np.hstack([np.ones((X_raw.shape[0], 1)), X_raw])


# --- PARTE 2: ARQUITETURA DA REDE MLP (2-4-2) ---
class MLP:
    def __init__(self, input_size=2, hidden_size=4, output_size=2):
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
        error_history = []
        print("--- INÍCIO DO TREINAMENTO PADRÃO ---")
        for epoch in range(epochs):
            y_pred, a1, a1_bias = self.forward(X)
            error = y - y_pred
            mse = np.mean(np.square(error))
            error_history.append(mse)

            delta_output = error * self._sigmoid_derivative(y_pred)
            grad_W2 = np.dot(a1_bias.T, delta_output)
            delta_hidden = np.dot(delta_output, self.W2.T)[:, 1:] * self._sigmoid_derivative(a1)
            grad_W1 = np.dot(X.T, delta_hidden)

            self.W2 += eta * grad_W2
            self.W1 += eta * grad_W1

            if (epoch + 1) % 1000 == 0:
                print(f"Época {epoch + 1}/{epochs}, Erro (MSE): {mse:.6f}")
        print("--- FIM DO TREINAMENTO ---")
        return error_history

    def train_with_debug(self, X, y, eta=0.1, epochs=5000, debug_epoch=0, debug_pattern_idx=0):
        """
        Executa o treinamento e imprime os detalhes do backpropagation para um padrão específico
        em uma época específica.
        """
        error_history = []
        print("--- INÍCIO DO TREINAMENTO COM DEBUG ---")
        for epoch in range(epochs):
            y_pred, a1, a1_bias = self.forward(X)
            error = y - y_pred
            mse = np.mean(np.square(error))
            error_history.append(mse)

            # =================== DEBUG PARA UM PADRÃO ===================
            if epoch == debug_epoch:
                print("\n" + "="*50)
                print(f"DEBUGGING BACKPROPAGATION NA ÉPOCA {debug_epoch} PARA O PADRÃO {debug_pattern_idx}")
                print("="*50 + "\n")

                # Valores específicos para o padrão de debug
                p_x = X[debug_pattern_idx]
                p_y_true = y[debug_pattern_idx]
                p_y_pred = y_pred[debug_pattern_idx]
                p_a1 = a1[debug_pattern_idx]
                p_a1_bias = a1_bias[debug_pattern_idx]
                p_error = error[debug_pattern_idx]

                print("--- 1. Forward Pass (Valores para este padrão) ---")
                print(f"Entrada (X):\n{np.round(p_x, 4)}")
                print(f"Pesos W1 (Entrada -> Oculta):\n{np.round(self.W1, 4)}")
                print(f"Ativação da Camada Oculta (a1):\n{np.round(p_a1, 4)}")
                print(f"Ativação da Camada Oculta com Bias (a1_bias):\n{np.round(p_a1_bias, 4)}")
                print(f"Pesos W2 (Oculta -> Saída):\n{np.round(self.W2, 4)}")
                print(f"Saída da Rede (y_pred):\n{np.round(p_y_pred, 4)}")
                print(f"Rótulo Correto (y_true):\n{p_y_true}")

                print("\n--- 2. Cálculo do Erro ---")
                print(f"Erro (y_true - y_pred):\n{np.round(p_error, 4)}")

                # Backpropagation (Cálculos de todo o batch, mas vamos imprimir os detalhes)
                delta_output_full = error * self._sigmoid_derivative(y_pred)
                p_delta_output = delta_output_full[debug_pattern_idx]

                print("\n--- 3. Backpropagation (Camada de Saída) ---")
                print(f"Derivada da Sigmoide na Saída (y_pred * (1-y_pred)):\n{np.round(self._sigmoid_derivative(p_y_pred), 4)}")
                print(f"Delta da Camada de Saída (erro * derivada):\n{np.round(p_delta_output, 4)}")

                grad_W2 = np.dot(a1_bias.T, delta_output_full)
                print(f"\nGradiente para W2 (a1_bias.T @ delta_output_full):\n{np.round(grad_W2, 4)}")

                delta_hidden_full = np.dot(delta_output_full, self.W2.T)[:, 1:] * self._sigmoid_derivative(a1)
                p_delta_hidden = delta_hidden_full[debug_pattern_idx]

                print("\n--- 4. Backpropagation (Camada Oculta) ---")
                print(f"Erro propagado para a camada oculta (delta_output @ W2.T):\n{np.round(np.dot(p_delta_output, self.W2.T)[1:], 4)}")
                print(f"Derivada da Sigmoide na Camada Oculta (a1 * (1-a1)):\n{np.round(self._sigmoid_derivative(p_a1), 4)}")
                print(f"Delta da Camada Oculta (erro_propagado * derivada):\n{np.round(p_delta_hidden, 4)}")

                grad_W1 = np.dot(X.T, delta_hidden_full)
                print(f"\nGradiente para W1 (X.T @ delta_hidden_full):\n{np.round(grad_W1, 4)}")

                print("\n--- 5. Atualização dos Pesos ---")
                print(f"Taxa de Aprendizado (eta): {eta}")
                print("\nPesos W2 ANTES da atualização:\n", np.round(self.W2, 4))
                self.W2 += eta * grad_W2
                print("Pesos W2 DEPOIS da atualização:\n", np.round(self.W2, 4))

                print("\nPesos W1 ANTES da atualização:\n", np.round(self.W1, 4))
                self.W1 += eta * grad_W1
                print("Pesos W1 DEPOIS da atualização:\n", np.round(self.W1, 4))
                print("\n" + "="*50)
                print("FIM DO DEBUG. CONTINUANDO O TREINAMENTO...")
                print("="*50 + "\n")

            # Atualização dos pesos (para o modo debug, os pesos já foram atualizados)
            if epoch != debug_epoch:
                delta_output = error * self._sigmoid_derivative(y_pred)
                grad_W2 = np.dot(a1_bias.T, delta_output)
                delta_hidden = np.dot(delta_output, self.W2.T)[:, 1:] * self._sigmoid_derivative(a1)
                grad_W1 = np.dot(X.T, delta_hidden)
                self.W2 += eta * grad_W2
                self.W1 += eta * grad_W1

            if (epoch + 1) % 1000 == 0:
                print(f"Época {epoch + 1}/{epochs}, Erro (MSE): {mse:.6f}")
        print("--- FIM DO TREINAMENTO ---")
        return error_history


    def predict(self, X):
        probabilities, _, _ = self.forward(X)
        # Retorna a classe com a maior probabilidade (0 ou 1)
        # Note: A saída é [prob_fora, prob_dentro], então argmax funciona corretamente
        return np.argmax(probabilities, axis=1)

# --- PARTE 5: AVALIAÇÃO DO MODELO ---
def avaliar_modelo(y_true, y_pred):
    """
    Calcula e exibe a matriz de confusão e as métricas de desempenho.
    """
    print("\n\n--- AVALIAÇÃO DE PERFORMANCE DO MODELO ---")
    print(f"\nRespostas Corretas:   {y_true[:20]}...") # Mostra apenas as 20 primeiras
    print(f"Previsões do Modelo:  {y_pred[:20]}...")

    TP = np.sum((y_true == 1) & (y_pred == 1))
    TN = np.sum((y_true == 0) & (y_pred == 0))
    FP = np.sum((y_true == 0) & (y_pred == 1))
    FN = np.sum((y_true == 1) & (y_pred == 0))

    print("\n--- Matriz de Confusão ---")
    print(f"\t\tPrevisto DENTRO (1) \t Previsto FORA (0)")
    print(f"Real DENTRO (1)\t\t{TP} (TP)\t\t\t {FN} (FN)")
    print(f"Real FORA (0)\t\t{FP} (FP)\t\t {TN} (TN)")

    epsilon = 1e-8
    accuracy = (TP + TN) / (len(y_true) + epsilon)
    precision = TP / (TP + FP + epsilon)
    recall = TP / (TP + FN + epsilon)
    f1_score = 2 * (precision * recall) / (precision + recall + epsilon)

    print("\n--- Métricas de Performance ---")
    print(f"Acurácia: {accuracy:.4f}")
    print(f"Precisão: {precision:.4f}")
    print(f"Recall:   {recall:.4f}")
    print(f"F1-Score: {f1_score:.4f}")

# --- GERAÇÃO DE GRÁFICOS ---
def plot_results(X, y, error_history, model):
    """
    Gera gráficos para visualizar os dados, a fronteira de decisão e a curva de aprendizado.
    """
    plt.figure(figsize=(16, 7))

    # Gráfico 1: Dados e Fronteira de Decisão
    plt.subplot(1, 2, 1)
    # Plot dos pontos de dados
    plt.scatter(X[y == 1][:, 0], X[y == 1][:, 1], c='red', label='Dentro (Classe 1)', edgecolor='k')
    plt.scatter(X[y == 0][:, 0], X[y == 0][:, 1], c='blue', label='Fora (Classe 0)', edgecolor='k')

    # Gerando a fronteira de decisão
    x_min, x_max = X[:, 0].min() - 0.1, X[:, 0].max() + 0.1
    y_min, y_max = X[:, 1].min() - 0.1, X[:, 1].max() + 0.1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.01),
                         np.arange(y_min, y_max, 0.01))

    # Prepara os pontos da grade para a previsão
    grid_points = np.c_[xx.ravel(), yy.ravel()]
    grid_points_bias = np.hstack([np.ones((grid_points.shape[0], 1)), grid_points])

    Z = model.predict(grid_points_bias)
    Z = Z.reshape(xx.shape)

    plt.contourf(xx, yy, Z, alpha=0.3, cmap=plt.cm.coolwarm)
    plt.title('Fronteira de Decisão Aprendida pela Rede', fontsize=16)
    plt.xlabel('Coordenada X')
    plt.ylabel('Coordenada Y')
    plt.legend()
    plt.grid(True, linestyle=':', alpha=0.6)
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
    mlp = MLP(input_size=2, hidden_size=4, output_size=2)

    # Use a função train_with_debug para ver o processo detalhado
    errors = mlp.train_with_debug(X_bias, y_one_hot, eta=0.1, epochs=5000, debug_epoch=0, debug_pattern_idx=0)

    predictions = mlp.predict(X_bias)
    avaliar_modelo(y, predictions)
    plot_results(X_raw, y, errors, mlp)