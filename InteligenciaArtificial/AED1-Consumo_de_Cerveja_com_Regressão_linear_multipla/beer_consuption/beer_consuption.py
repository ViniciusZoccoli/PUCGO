import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from statsmodels.stats.outliers_influence import variance_inflation_factor

# --- Etapa 1: Carregamento dos Dados ---
try:
    df = pd.read_csv('beer_consuption.csv', decimal='.')
    print("Arquivo 'beer_consuption.csv' lido com sucesso!")
except FileNotFoundError:
    print("Erro: Arquivo 'beer_consuption.csv' não encontrado.")
    exit()

# --- Etapa 2: Tratamento e Organização das Variáveis ---
df_tratado = df.copy()
df_tratado['Data'] = pd.to_datetime(df_tratado['Data'], format='%d/%m/%Y')
novos_nomes = {
    'Temperatura Media (C)': 'temp_media',
    'Temperatura Minima (C)': 'temp_min',
    'Temperatura Maxima (C)': 'temp_max',
    'Precipitacao (mm)': 'precipitacao_mm',
    'Final de Semana': 'final_de_semana',
    'Consumo de cerveja (litros)': 'consumo_litros'
}
df_tratado.rename(columns=novos_nomes, inplace=True)
df_tratado.set_index('Data', inplace=True)

# --- Etapa 3: Seleção de Variáveis ---
y = df_tratado['consumo_litros']
X = df_tratado.drop('consumo_litros', axis=1)
variaveis_independentes_selecionadas = ['temp_media', 'precipitacao_mm', 'final_de_semana']
X = X[variaveis_independentes_selecionadas]

# --- Etapa 4: Análise Exploratória (Estatísticas Descritivas) ---
print("\n--- GERANDO ESTATÍSTICAS DESCRITIVAS ---")
estatisticas_descritivas = df_tratado.describe()
estatisticas_descritivas.index.name = 'Estatistica'
estatisticas_descritivas.to_csv('describe.csv', sep=';', decimal=',')
print("Arquivo 'describe.csv' salvo com sucesso.")

# --- Etapa 5: Análise Exploratória (Gráficos) ---
print("\n--- GERANDO GRÁFICOS DE ANÁLISE EXPLORATÓRIA ---")
sns.set_style("whitegrid")

# Gráfico de Dispersão 1: Temperatura Média vs. Consumo
plt.figure(figsize=(12, 7))
sns.regplot(data=df_tratado, x='temp_media', y='consumo_litros',
            scatter_kws={'alpha': 0.5, 'color': 'royalblue'},
            line_kws={'color': 'darkred', 'linewidth': 2})
plt.title('Relação entre Temperatura Média e Consumo de Cerveja', fontsize=16)
plt.xlabel('Temperatura Média (°C)', fontsize=12)
plt.ylabel('Consumo de Cerveja (litros)', fontsize=12)
plt.savefig('dispersao_temp_consumo.png')
plt.show()

# Gráfico de Dispersão 2: Precipitação vs. Consumo
plt.figure(figsize=(12, 7))
sns.regplot(data=df_tratado, x='precipitacao_mm', y='consumo_litros',
            scatter_kws={'alpha': 0.5, 'color': 'seagreen'},
            line_kws={'color': 'darkorange', 'linewidth': 2})
plt.title('Relação entre Precipitação e Consumo de Cerveja', fontsize=16)
plt.xlabel('Precipitação (mm)', fontsize=12)
plt.ylabel('Consumo de Cerveja (litros)', fontsize=12)
plt.savefig('dispersao_precip_consumo.png')
plt.show()

# Gráfico Boxplot: Consumo por Final de Semana
plt.figure(figsize=(10, 6))
sns.boxplot(data=df_tratado, x='final_de_semana', y='consumo_litros', palette='coolwarm')
plt.title('Consumo de Cerveja: Dias de Semana vs. Finais de Semana', fontsize=16)
plt.xlabel('É Final de Semana?', fontsize=12)
plt.ylabel('Consumo de Cerveja (litros)', fontsize=12)
plt.xticks(ticks=[0, 1], labels=['Não (Dia de Semana)', 'Sim (Final de Semana)'])
plt.savefig('boxplot_fds_consumo.png')
plt.show()

# --- Etapa 6: Diagnóstico de Multicolinearidade (VIF) ---
print("\n--- CALCULANDO O VIF ---")
X_vif = sm.add_constant(X)
vif_data = pd.DataFrame()
vif_data["variavel"] = X_vif.columns
vif_data["VIF"] = [variance_inflation_factor(X_vif.values, i) for i in range(X_vif.shape[1])]
vif_data.to_csv('vif.csv', index=False, sep=';', decimal=',')
print("Arquivo 'vif.csv' salvo com sucesso.")

# --- Etapa 7: Divisão dos Dados em Treino e Teste ---
print("\n--- DIVIDINDO DADOS EM TREINO E TESTE ---")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)
print(f"Tamanho do conjunto de treino: {X_train.shape[0]} amostras")
print(f"Tamanho do conjunto de teste:  {X_test.shape[0]} amostras")

# --- Etapa 8: Treinamento do Modelo de Regressão Linear ---
print("\n--- TREINANDO O MODELO ---")
modelo = LinearRegression()
modelo.fit(X_train, y_train)
print("Modelo treinado com sucesso!")

# --- Etapa 9: Avaliação do Modelo ---
print("\n--- AVALIANDO O MODELO ---")
y_pred = modelo.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)
print(f"RMSE: {rmse:.2f}")
print(f"R²:   {r2:.2f}")
metricas = pd.DataFrame({'Metrica': ['RMSE', 'R2'], 'Valor': [rmse, r2]})
metricas.to_csv('metrics.csv', index=False, sep=';', decimal=',')
print("Arquivo 'metrics.csv' salvo com sucesso.")

# --- Etapa 10: Diagnóstico dos Resíduos ---
print("\n--- GERANDO GRÁFICOS DE DIAGNÓSTICO DE RESÍDUOS ---")
residuos = y_test - y_pred
# Gráfico 1: Resíduos vs. Valores Previstos
plt.figure(figsize=(10, 6))
sns.scatterplot(x=y_pred, y=residuos, alpha=0.7, color='darkcyan')
plt.axhline(y=0, color='r', linestyle='--')
plt.title('Gráfico de Resíduos vs. Valores Previstos', fontsize=16)
plt.xlabel('Valores Previstos', fontsize=12)
plt.ylabel('Resíduos (Erros)', fontsize=12)
plt.savefig('residuos_vs_previstos.png')
plt.show()
# Gráfico 2: QQ-Plot dos resíduos
plt.figure(figsize=(10, 6))
sm.qqplot(residuos, line='s')
plt.title('QQ-Plot dos Resíduos', fontsize=16)
plt.savefig('qqplot_residuos.png')
plt.show()

# --- Etapa 11: Relatório Estatístico Detalhado ---
print("\n--- GERANDO SUMÁRIO ESTATÍSTICO COMPLETO ---")
X_train_sm = sm.add_constant(X_train)
modelo_sm = sm.OLS(y_train, X_train_sm).fit()
print(modelo_sm.summary())
with open('ols_summary.txt', 'w') as f:
    f.write(str(modelo_sm.summary()))
print("\nArquivo 'ols_summary.txt' salvo com sucesso.")

# --- Etapa 12: Produtos Finais (salvando os coeficientes) ---
print("\n--- SALVANDO COEFICIENTES DO MODELO ---")
coeficientes = modelo_sm.params.reset_index()
coeficientes.columns = ['Variavel', 'Coeficiente']
coeficientes.to_csv('coeficientes.csv', index=False, sep=';', decimal=',')
print("Arquivo 'coeficientes.csv' salvo com sucesso.")