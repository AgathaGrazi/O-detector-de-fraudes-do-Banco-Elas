# Detecção de Fraudes em Transações Bancárias — Equipe 05

Pipeline de Ciência de Dados e Machine Learning desenvolvido para limpeza, análise exploratória, validação cruzada, comparação de modelos e exportação de um classificador capaz de identificar transações bancárias fraudulentas.

## Estrutura do projeto

```
ml/
├── transacoes_equipe_01.csv
├── notebook_equipe_05.ipynb
├── modelo_fraude.joblib
└── colunas.joblib
```

- `transacoes_equipe_01.csv`: base de dados original utilizada na análise e no treinamento (1.299 registros e 15 variáveis).
- `notebook_equipe_05.ipynb`: notebook completo com as 5 etapas do pipeline, do saneamento até a inferência.
- `modelo_fraude.joblib`: modelo final (`RandomForestClassifier`) treinado com 100% da base limpa.
- `colunas.joblib`: lista ordenada das 27 features geradas após o pré-processamento (`get_dummies`), garantindo a estrutura exata na inferência.

## Resumo das etapas e descobertas

### 1. Limpeza e tratamento de dados

A base original possuía 1.299 registros e 15 colunas. Durante o diagnóstico e o saneamento, foram removidos 20 registros inconsistentes, restando 1.279 transações válidas:

- Padronização de texto (`.strip().lower()`) na coluna `modalidade`, corrigindo 17 variações de grafia do Pix.
- Remoção de 7 linhas duplicadas.
- Remoção de 9 linhas com `valor` nulo e preenchimento de 9 registros com `categoria` ausente como `"nao_informado"`.
- Remoção de 2 registros com valores negativos e 2 registros com idades inválidas (0 e 212 anos).
- Preenchimento de `idade_conta_destino_dias` com `-1` nos 488 registros de depósito e saque (onde não há conta de destino).

### 2. Análise exploratória e padrão do golpe

A taxa geral de fraude na base limpa é de **4,07%**. Ao extrair a variável `hora` a partir de `data_hora`, identificou-se o padrão principal de ataque:

- **Horário crítico:** entre 00h e 03h, a taxa de fraude sobe para 48%, contra 1% no restante do dia.
- **Meio de transferência:** as fraudes se concentram em transferências via Pix (7%) e TED (5%), enquanto saques e depósitos têm risco praticamente nulo.
- **Padrão combinado:** transferências (Pix ou TED) realizadas na madrugada (00h–03h) apresentam 63% de taxa de fraude.

### 3. Baseline e primeiro modelo

Os dados foram divididos em 70% treino e 30% teste (`stratify=y`, `random_state=42`), com 27 features após a codificação categórica:

| Modelo | Resultado |
|---|---|
| Baseline (`DummyClassifier`) | Acurácia de 95,8%, mas 0% de recall: não detecta nenhuma fraude |
| Árvore de Decisão (`max_depth=4`) | Acurácia de 98,2%, precisão de 80% e recall de 75% na classe fraude (12 de 16 fraudes no teste) |

A árvore não mostrou sinais de overfitting (99,3% no treino contra 98,2% no teste). Além do horário da madrugada, ela revelou um segundo padrão de risco, ligado ao alto volume de transações em 24h (acima de 14 operações).

### 4. Validação cruzada e escolha do modelo

Com validação cruzada estratificada de 5 divisões (`StratifiedKFold`, `n_splits=5`, `random_state=42`), foram avaliados o impacto da engenharia de features e o desempenho comparativo entre algoritmos.

**Impacto da variável `hora`:** na Árvore de Decisão, a remoção da coluna `hora` faz o recall médio cair de 70,91% para 27,27%, comprovando que o horário é determinante para capturar o padrão do golpe.

**Comparação de modelos:**

| Modelo | Precisão média | Recall médio |
|---|---|---|
| Árvore de Decisão (`max_depth=4`) | 85,24% | 70,91% |
| Random Forest | 97,50% | 67,27% |

**Modelo escolhido:** o Random Forest foi selecionado para produção por atingir 97,50% de precisão, minimizando bloqueios indevidos de clientes legítimos sem comprometer a capacidade de detecção.

### 5. Exportação e função de previsão (`prever`)

O modelo final (`RandomForestClassifier`) foi treinado com 100% da base limpa (1.279 registros) e salvo com `joblib`. A função `prever(transacao)` replica o pré-processamento do treino, alinha as 27 colunas com `.reindex(columns=colunas, fill_value=0)` e retorna a classificação (`suspeita`: `True`/`False`, com limiar `>= 0.5`) e a probabilidade de fraude.

| Teste | Resultado |
|---|---|
| Transação normal (Pix de R$ 120,00 às 14h20) | `{'suspeita': False, 'probabilidade': 0.0}` |
| Transação com padrão de golpe (Pix de R$ 2.850,00 às 02h45) | `{'suspeita': True, 'probabilidade': 0.79}` |

## Como utilizar o modelo

A função `prever()` está definida no notebook. Ela precisa ser executada antes do exemplo abaixo.

```python
import joblib
import pandas as pd

modelo = joblib.load("modelo_fraude.joblib")
colunas = joblib.load("colunas.joblib")

nova_transacao = {
    "data_hora": "2026-08-10 02:45",
    "idade_cliente": 42,
    "tipo_conta": "corrente",
    "tipo_transacao": "transferencia",
    "modalidade": "pix",
    "categoria": "familia",
    "valor": 2850.00,
    "saldo_antes": 3100.00,
    "destino_novo": "nao",
    "idade_conta_destino_dias": 180,
    "transacoes_24h": 4
}

# Executa a previsão usando a função prever() definida no notebook
resultado = prever(nova_transacao)
print(resultado)
```
