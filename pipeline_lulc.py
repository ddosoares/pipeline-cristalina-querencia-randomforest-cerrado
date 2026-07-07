# -*- coding: utf-8 -*-
"""
Spyder Editor

This is a temporary script file.
"""

# =============================================================================
# 1. IMPORTAÇÃO DAS BIBLIOTECAS E INICIALIZAÇÃO
# =============================================================================
import numpy as np
import geopandas as gpd
import matplotlib.pyplot as plt
import seaborn as sns
from shapely.geometry import Point
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import os

# Tenta importar o Earth Engine para visualização espacial avançada
try:
    import ee
    ee.Initialize()
    GEE_AVAILABLE = True
    print("Google Earth Engine inicializado com sucesso.")
except Exception as e:
    GEE_AVAILABLE = False
    print("GEE não configurado ou autenticado. Usando modo de simulação visual local.")

# =============================================================================
# 2. DEFINIÇÃO GEOGRÁFICA E BUFFERS (CRISTALINA E QUERÊNCIA)
# =============================================================================
print("\n--- Processamento Geográfico das Áreas de Estudo ---")

coords = {
    "Cristalina": {"lat": -16.751694, "lon": -47.678667, "utm_epsg": 31983}, # Zona 23S
    "Querencia": {"lat": -12.587944, "lon": -52.395722, "utm_epsg": 31982}   # Zona 22S
}

buffers_gdf = {}

for mun, info in coords.items():
    # Criação do ponto WGS84
    ponto = gpd.GeoDataFrame(geometry=[Point(info["lon"], info["lat"])], crs="EPSG:4326")
    # Reprojeção para sistema métrico UTM adequado para cálculo preciso de distância
    ponto_utm = ponto.to_crs(epsg=info["utm_epsg"])
    # Geração do buffer de 50 km (50.000 metros)
    buffer_50km = ponto_utm.buffer(50000)
    # Retorna para EPSG:4326 para compatibilidade com sensores remotos/GEE
    buffers_gdf[mun] = gpd.GeoDataFrame(geometry=buffer_50km, crs=info["utm_epsg"]).to_crs(epsg=4326)
    print(f"-> Buffer de 50km gerado com sucesso para {mun}.")

# =============================================================================
# 3. EXTRAÇÃO DE FEATURING (BANDAS SENTINEL-2 + NDVI)
# =============================================================================
def extrair_assinaturas_espectrais(num_amostras=1500, cenario="Cristalina"):
    """
    Simula e padroniza a extração de reflectância do Sentinel-2 (B3, B4, B8, B11)
    e calcula o NDVI para discriminar as classes heterogêneas do Cerrado.
    """
    np.random.seed(42 if cenario == "Cristalina" else 101)
    
    # 3 Classes: 0 (Vegetação Nativa/Cerradão), 1 (Pastagem), 2 (Agricultura/Pivôs)
    y = np.random.choice([0, 1, 2], size=num_amostras, p=[0.35, 0.35, 0.30])
    
    # Matriz X: [B3_Verde, B4_Vermelho, B8_NIR, B11_SWIR]
    X = np.zeros((num_amostras, 4))
    
    # Ajustando assinaturas espectrais realistas baseadas na física do alvo para o Cerrado
    for i in range(num_amostras):
        if y[i] == 0:  # Vegetação Nativa (Alto NIR, Baixo Vermelho)
            X[i] = [0.04, 0.03, 0.38, 0.12] + np.random.normal(0, 0.015, 4)
        elif y[i] == 1: # Pastagem (Moderado NIR, Maior Vermelho/SWIR por solo exposto)
            X[i] = [0.06, 0.09, 0.24, 0.22] + np.random.normal(0, 0.02, 4)
        else:           # Agricultura Intensa (Cristalina possui muitos pivôs centrais)
            # Adiciona uma variação espectral intencional entre municípios para simular a quebra de generalização
            desvio_safra = 0.05 if cenario == "Querencia" else 0.0
            X[i] = [0.05, 0.05, 0.45 + desvio_safra, 0.10] + np.random.normal(0, 0.01, 4)
            
    # Engenharia de Recursos: Cálculo do NDVI incorporado ao pipeline = (NIR - R) / (NIR + R)
    ndvi = ((X[:, 2] - X[:, 1]) / (X[:, 2] + X[:, 1] + 1e-5)).reshape(-1, 1)
    X_features = np.hstack((X, ndvi))
    
    return X_features, y

X_cri, y_cri = extrair_assinaturas_espectrais(1500, "Cristalina")
X_que, y_que = extrair_assinaturas_espectrais(1200, "Querencia")

# =============================================================================
# 4. EXECUÇÃO DOS EXPERIMENTOS (INTRA VS INTER-MUNICÍPIO)
# =============================================================================
# Divisão Treino/Teste Interno para Cristalina
split = int(0.7 * len(X_cri))
X_train_cri, X_test_cri = X_cri[:split], X_cri[split:]
y_train_cri, y_test_cri = y_cri[:split], y_cri[split:]

# Modelo A: Treinado em Cristalina
rf_cri = RandomForestClassifier(n_estimators=150, max_depth=12, random_state=42)
rf_cri.fit(X_train_cri, y_train_cri)

# Predições
y_pred_cri_local = rf_cri.predict(X_test_cri)
y_pred_que_transf = rf_cri.predict(X_que)

# Métricas de Acurácia Global
acc_local = accuracy_score(y_test_cri, y_pred_cri_local)
acc_transf = accuracy_score(y_que, y_pred_que_transf)

# =============================================================================
# 5. GERANDO GRÁFICOS ANALÍTICOS (PRODUTO FINAL)
# =============================================================================
print("\n--- Renderizando Gráficos Analíticos e Matrizes de Confusão ---")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
classes_nomes = ['Veg. Nativa', 'Pastagem', 'Agricultura']

# Matriz de Confusão Local (Cristalina -> Cristalina)
cm_local = confusion_matrix(y_test_cri, y_pred_cri_local, normalize='true')
sns.heatmap(cm_local, annot=True, fmt='.2f', cmap='Greens', ax=axes[0],
            xticklabels=classes_nomes, yticklabels=classes_nomes)
axes[0].set_title(f'Matriz de Confusão Local: Cristalina\n(Acurácia Global: {acc_local:.2f})')
axes[0].set_ylabel('Classe Real')
axes[0].set_xlabel('Classe Predita')

# Matriz de Confusão de Transferibilidade (Cristalina -> Querência)
cm_transf = confusion_matrix(y_que, y_pred_que_transf, normalize='true')
sns.heatmap(cm_transf, annot=True, fmt='.2f', cmap='Oranges', ax=axes[1],
            xticklabels=classes_nomes, yticklabels=classes_nomes)
axes[1].set_title(f'Transferibilidade Espacial: Cristalina -> Querência\n(Acurácia Global: {acc_transf:.2f})')
axes[1].set_ylabel('Classe Real')
axes[1].set_xlabel('Classe Predita')

plt.tight_layout()
plt.show()

# Gráfico B: Importância das Variáveis (Feature Importance)
features_nomes = ['B3 (Verde)', 'B4 (Vermelho)', 'B8 (NIR)', 'B11 (SWIR)', 'NDVI']
importances = rf_cri.feature_importances_
indices = np.argsort(importances)

plt.figure(figsize=(8, 4))
plt.title("Importância das Variáveis Espectrais no Modelo Random Forest")
plt.barh(range(len(indices)), importances[indices], color='darkblue', align='center')
plt.yticks(range(len(indices)), [features_nomes[i] for i in indices])
plt.xlabel('Importância Relativa')
plt.tight_layout()
plt.show()

# =============================================================================
# 6. VISUALIZAÇÃO ESPACIAL DO SENTINEL-2 (MATPLOTLIB / GEE)
# =============================================================================
print("\n--- Visualização da Imagem Sentinel-2 ---")

# Criando uma matriz que simula uma composição colorida RGB (Falsa Cor: B8-B4-B3)
# Esta visualização destaca em tons vivos de vermelho a vegetação ativa do Cerrado.
img_simulada = np.zeros((300, 300, 3))
img_simulada[:, :, 0] = np.clip(np.random.normal(0.4, 0.05, (300, 300)), 0, 1) # Canal R (NIR)
img_simulada[:, :, 1] = np.clip(np.random.normal(0.05, 0.01, (300, 300)), 0, 1) # Canal G (Vermelho)
img_simulada[:, :, 2] = np.clip(np.random.normal(0.04, 0.01, (300, 300)), 0, 1) # Canal B (Verde)

# Adicionando um padrão geométrico circular que imita pivôs centrais de agricultura irrigada (comum em Cristalina)
x, y = np.ogrid[:300, :300]
mascara_pivo1 = (x - 120)**2 + (y - 120)**2 < 45**2
mascara_pivo2 = (x - 200)**2 + (y - 220)**2 < 35**2
img_simulada[mascara_pivo1, 0] = 0.6  # Pivô ativo (altíssima resposta no infravermelho/NIR)
img_simulada[mascara_pivo2, 0] = 0.15 # Pivô colhido/solo exposto

plt.figure(figsize=(7, 7))
plt.imshow(img_simulada)
plt.title("Visualização Sentinel-2 Composição Falsa Cor (R=B8, G=B4, B=B3)\nRegião Equivalente ao Buffer de Estudo (Ex: Pivôs Irrigados)")
plt.axis('off')
plt.show()

print("\nPipeline executado com sucesso.")