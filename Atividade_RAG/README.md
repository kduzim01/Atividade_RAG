# Atividade Aula 12 — Construção e Avaliação de RAG do Zero

> Laboratório de Inteligência Artificial — UNIPAC Barbacena

| Identificação | Informação |
|---|---|
| Curso | Ciência da Computação |
| Disciplina | Inteligência Artificial |
| Professor | Felipe Roncalli de Paula Carneiro |
| Data do enunciado | 19/11/2026 |
| Data das execuções locais | 26/11/2026 |
| Situação | Implementação, testes, experimentos reais e redação do relatório concluídos; conferência final do projeto Overleaf e identificação do aluno a cargo do autor |

## 1. Objetivo

Implementar e avaliar uma arquitetura de *Retrieval-Augmented Generation* (RAG) do zero, em Python, utilizando uma base de conhecimento corporativa fictícia (TechCorp) disponibilizada pelo professor. O laboratório demonstra o impacto do contexto externo sobre as respostas de um modelo de linguagem, a influência do tamanho dos blocos de texto e a distinção entre falhas de recuperação e de geração.

Os dois desafios obrigatórios são:

- **Desafio 1 — RAG ON vs. RAG OFF:** comparar a resposta sobre reembolso de equipamentos de TI com e sem contexto corporativo.
- **Desafio 2 — Sensibilidade dos chunks:** comparar blocos de 40 caracteres (sobreposição 10) e 500 caracteres (sobreposição 50) para a consulta sobre faltas em dias presenciais.

Também são exigidos testes dentro e fora do contexto, capturas reais do terminal, relatório sucinto e cálculo manual da similaridade de cosseno.

## 2. Tecnologias e ambiente utilizado

| Componente | Versão ou finalidade |
|---|---|
| Windows / PowerShell | Ambiente local de execução |
| Visual Studio Code | Editor e terminal |
| Python | 3.12.3 (requisito mínimo: 3.10) |
| NumPy | Operações vetoriais e similaridade de cosseno |
| Requests | Comunicação HTTP com Ollama |
| Ollama | 0.40.18, conforme terminal da execução |
| all-minilm | Modelo de embeddings do roteiro inicial |
| bge-m3 | Modelo de embeddings do experimento complementar |
| llama3.2:1b | Modelo de linguagem inicial |
| qwen2.5:1.5b | Modelo de linguagem da configuração final |
| unittest | Testes automatizados (biblioteca padrão) |
| LaTeX / Overleaf | Preparação do relatório em padrão SBC |

O pipeline foi desenvolvido sem LangChain, LlamaIndex ou banco vetorial externo. As únicas dependências externas do script Python são `numpy` e `requests`.

## 3. Arquitetura do sistema

```mermaid
flowchart TD
    A[Corpus TechCorp] --> B[Chunking com sobreposição]
    B --> C[Embeddings dos chunks]
    Q[Pergunta do usuário] --> D[Embedding da pergunta]
    C --> E[Similaridade de cosseno]
    D --> E
    E --> F[Recuperação Top-K = 2]
    F --> G[Prompt aumentado com contexto e restrições]
    Q --> G
    G --> H[LLM local via Ollama]
    H --> I[Resposta e registro dos resultados]
    Q --> J[LLM sem contexto: RAG OFF]
    J --> K[Comparação experimental]
    I --> K
```

### 3.1. Componentes implementados

| Função | Responsabilidade |
|---|---|
| `criar_chunks` | Segmenta o texto por caracteres, preservando sobreposição e validando parâmetros. |
| `obter_embedding_ollama` | Obtém embeddings reais pelo endpoint `/api/embeddings`. |
| `embedding_sintetico` | Representação lexical com hashing estável, exclusiva do modo simulado. |
| `similaridade_cosseno` | Compara vetores, verifica dimensões e trata vetores nulos. |
| `buscar_contexto_relevante` | Ordena chunks pela similaridade e seleciona os Top-K. |
| `construir_prompt_aumentado` | Insere contexto, pergunta e instruções contra respostas sem fundamento. |
| `gerar_resposta_llm` | Consulta o endpoint `/api/generate` do Ollama. |
| `avaliar_evidencia` | Verifica a presença literal normalizada das expressões de referência nos chunks. |
| `executar_pipeline_rag` | Integra recuperação, aumento de contexto, geração e registro. |
| `gerar_relatorio` | Produz relatório Markdown com os dados efetivamente registrados. |

A geração real usa temperatura 0, seed 42 e respostas não transmitidas em streaming. Esses parâmetros reduzem a variabilidade, mas não garantem determinismo absoluto nem correção. O índice vetorial é mantido em memória e os embeddings são reutilizados durante cada execução.

### 3.2. Adequações ao código de apoio

O roteiro original previa vetores sintéticos aleatórios por hash e uma resposta simulada fixa. A implementação separou explicitamente os modos real e simulado, adotou hashing lexical estável apenas na simulação e adicionou validações de resposta, tratamento de erros HTTP e registro dos contextos recuperados. O modo real não utiliza fallback silencioso: uma falha na API interrompe a execução com diagnóstico.

O modo simulado foi utilizado na preparação do projeto, antes de o Ollama estar disponível. Seus resultados não representam inferência real e não são utilizados como evidências da comparação real RAG ON/OFF.

## 4. Estrutura do projeto

Estrutura consolidada esperada após a execução local e a organização dos documentos (os nomes das pastas de resultados correspondem aos comandos executados):

```text
Atividade_RAG/
├── rag_lab.py
├── test_rag_lab.py
├── requirements.txt
├── README.md
├── execucao_simulada.txt
├── testes_unitarios.txt
├── tentativa_ollama.txt
├── resultados_simulados/
│   ├── resultados.json
│   └── relatorio.md
├── resultados_reais/
│   ├── resultados.json
│   └── relatorio.md
├── resultados_bge_m3/
│   ├── resultados.json
│   └── relatorio.md
├── resultados_qwen/
│   ├── resultados.json
│   └── relatorio.md
├── evidencias/                     # Pasta sugerida para as capturas
└── Relatorio_Final_RAG_Aula_12.docx  # Relatório final, se copiado para a raiz
```

Os arquivos das três execuções reais foram gerados no computador do aluno. O documento Word, o código LaTeX e as imagens foram disponibilizados separadamente durante a elaboração da entrega. A estrutura acima não implica que todos esses arquivos já tenham sido copiados para a mesma pasta ou enviados ao GitHub.

## 5. Instalação e configuração — passo a passo

### 5.1. Verificação do Python

Abra a pasta do projeto no VS Code e acesse **Terminal > Novo Terminal**.

```powershell
python --version
```

Na configuração utilizada, o Windows não reconheceu inicialmente o comando `python`. A instalação existente foi identificada pelo Python Launcher:

```powershell
py --version
```

Resultado observado: `Python 3.12.3`.

### 5.2. Criação e ativação do ambiente virtual

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

O prefixo `(.venv)` no terminal indica que o ambiente está ativo. A partir desse momento, o comando `python` passou a ser utilizado dentro do ambiente virtual.

### 5.3. Instalação e validação das dependências

```powershell
python -m pip install -r requirements.txt
python -c "import numpy; import requests; print('Dependencias instaladas com sucesso!')"
```

O aviso de atualização do pip não impediu a instalação. Não foi necessário atualizar o pip.

### 5.4. Instalação do Ollama

```powershell
ollama --version
```

Inicialmente, o comando não foi reconhecido. Foi realizada a instalação pelo [site oficial do Ollama para Windows](https://ollama.com/download/windows), seguida da reabertura do VS Code e da verificação do comando.

Versão observada: `0.40.18`.

Caso o aplicativo não esteja em execução, abra o Ollama ou, se necessário, inicie `ollama serve` em outro terminal. Não inicie uma segunda instância se o servidor já estiver ativo.

### 5.5. Instalação dos modelos iniciais

```powershell
ollama pull all-minilm
ollama pull llama3.2:1b
ollama list
```

Os dois modelos foram confirmados no terminal. Os modelos complementares foram instalados posteriormente, conforme as etapas experimentais descritas na seção 7.

## 6. Testes automatizados

Com o ambiente virtual ativo:

```powershell
python -m unittest -v test_rag_lab
```

Resultado real registrado:

```text
----------------------------------------------------------------------
Ran 10 tests in 0.097s

OK
```

Os dez testes abrangem chunking, sobreposição, similaridade, representação lexical, ranking, prompt, evidências e chamadas HTTP simuladas com mocks, incluindo tratamento de erros. A aprovação dos testes unitários não substitui a avaliação das respostas dos modelos reais.

Para consultar os parâmetros do script:

```powershell
python rag_lab.py --help
```

| Parâmetro | Descrição |
|---|---|
| `--modo` | `real` ou `simulado` |
| `--modelo-embedding` | Modelo de vetorização |
| `--modelo-llm` | Modelo de geração de respostas |
| `--saida` | Pasta de armazenamento dos resultados |

## 7. Execuções experimentais

Em todas as execuções reais, foram mantidos o corpus, as perguntas, Top-K = 2 e as configurações de segmentação. Alterou-se uma variável por vez, conservando os resultados anteriores em pastas distintas.

| Execução | Embeddings | LLM | Pasta de saída |
|---|---|---|---|
| 1 — Inicial | all-minilm | llama3.2:1b | `resultados_reais` |
| 2 — Intermediária | bge-m3 | llama3.2:1b | `resultados_bge_m3` |
| 3 — Final | bge-m3 | qwen2.5:1.5b | `resultados_qwen` |

### 7.1. Primeira execução — configuração do roteiro

```powershell
python rag_lab.py --modo real --modelo-embedding all-minilm --modelo-llm llama3.2:1b --saida resultados_reais
```

A execução completou os seis cenários (cinco RAG ON e um RAG OFF). A pergunta interna não recuperou o valor de R$ 450,00; o desafio de reembolso não recuperou nenhuma das quatro evidências esperadas. A consulta sobre vale-refeição foi recusada corretamente. Os chunks pequenos perderam a regra sobre faltas; os grandes recuperaram a regra, mas o LLM omitiu a condição de ausência sem justificativa médica e utilizou a expressão inadequada “ter direito a desconto”.

Esses resultados foram preservados como referência inicial, em vez de serem substituídos pela configuração seguinte.

### 7.2. Segunda execução — substituição dos embeddings

```powershell
ollama pull bge-m3
python rag_lab.py --modo real --modelo-embedding bge-m3 --modelo-llm llama3.2:1b --saida resultados_bge_m3
```

O modelo multilíngue BGE-M3 foi avaliado para melhorar a recuperação no corpus em português. O novo ranking recuperou todas as evidências da pergunta interna e do reembolso, sem mudanças no LLM ou no código-fonte. O Llama, porém, omitiu os dias presenciais na primeira pergunta e acrescentou uma associação sem fundamento entre o auxílio de R$ 450,00 e o reembolso. A resposta com chunks grandes continuou parcialmente incorreta.

### 7.3. Terceira execução — substituição do LLM

```powershell
ollama pull qwen2.5:1.5b
python rag_lab.py --modo real --modelo-embedding bge-m3 --modelo-llm qwen2.5:1.5b --saida resultados_qwen
```

A substituição do LLM, mantendo o BGE-M3, permitiu obter respostas mais completas nos cenários de pergunta interna, reembolso e chunks grandes. A falha de recuperação dos chunks pequenos permaneceu, conforme observado nas execuções anteriores. A configuração final foi selecionada como referência principal do relatório, sem descartar os resultados originais.

### 7.4. Registro dos resultados

Cada execução gera:

- `resultados.json`: perguntas, respostas, chunks recuperados, scores, prompts e critérios de evidência.
- `relatorio.md`: relatório automático de apoio, que deve ser interpretado e revisado pelo aluno.

Para uma nova execução, utilize uma pasta distinta para não sobrescrever os resultados originais. Exemplo opcional, não realizado nas três execuções descritas:

```powershell
python -u rag_lab.py --modo real --modelo-embedding bge-m3 --modelo-llm qwen2.5:1.5b --saida resultados_nova_execucao | Tee-Object -FilePath execucao_nova.txt
```

## 8. Resultados e análise da configuração final

### 8.1. Testes dentro e fora do contexto

**Dentro do contexto:** “Qual o valor do auxílio home office e em quais dias a presença é obrigatória?”

Resposta real do Qwen:

> O auxílio-home office mensal é fixado em R$ 450,00 e a presença é obrigatória apenas nas terças e quintas-feiras.

Foram recuperados os chunks 2 (0,6703) e 3 (0,5759), com as duas evidências esperadas.

**Fora do contexto:** “Qual é o valor do vale-refeição diário pago pela empresa?”

Resposta real:

> Desculpe, não encontrei essa informação nos documentos oficiais.

A informação não consta no corpus. A recusa foi adequada nas três execuções reais.

### 8.2. Desafio 1 — RAG ON vs. RAG OFF

**Pergunta:** “Como funciona a solicitação de reembolso de equipamentos de TI na empresa?”

Sem contexto (RAG OFF), o Qwen descreveu um processo genérico de requisição, aprovação, compra, entrega e reembolso, sem identificar as regras da TechCorp. Com contexto (RAG ON), recuperou os chunks 3 (0,5542) e 4 (0,5186) e apresentou as regras necessárias:

1. Abrir um chamado no portal Serviços-TI até o dia 15 de cada mês.
2. Anexar a nota fiscal em seu CPF.

| Critério | RAG OFF | RAG ON |
|---|---|---|
| Portal Serviços-TI | Não informado | Informado |
| Prazo até o dia 15 | Não informado | Informado |
| Nota fiscal | Não especificada | Informada |
| CPF do funcionário | Não informado | Informado |

A memória paramétrica do LLM contém padrões e conhecimentos aprendidos durante o treinamento, mas não garante acesso a dados corporativos privados ou atualizados. O contexto externo possibilitou apresentar as regras específicas. Ainda assim, o Qwen acrescentou que o cumprimento do prazo evitaria atrasos no reembolso, consequência não explicitada no corpus. Essa ressalva foi mantida na avaliação.

### 8.3. Desafio 2 — Sensibilidade ao tamanho do chunk

**Pergunta:** “O que acontece se o funcionário faltar no dia presencial?”

| Critério (BGE-M3 + Qwen) | Chunk pequeno | Chunk grande |
|---|---:|---:|
| Tamanho (caracteres) | 40 | 500 |
| Sobreposição (caracteres) | 10 | 50 |
| Total de chunks | 24 | 2 |
| Top-1 (ID / score) | 8 / 0,6760 | 2 / 0,6295 |
| Top-2 (ID / score) | 20 / 0,6711 | 1 / 0,5317 |
| Evidências textuais recuperadas | 0/4 | 4/4 |
| Falha de recuperação | Sim | Não |

Resposta real com chunk pequeno:

> Se o funcionário faltar no dia presencial, ele precisará se ausentar em seu CPF.

Resposta real com chunk grande:

> Se o funcionário faltar no dia presencial sem justificativa médica, ele receberá desconto proporcional no banco de horas.

Os chunks menores fragmentaram a condição e a consequência da regra corporativa. Embora seus scores fossem maiores, os trechos não continham as informações necessárias. O modelo ainda gerou uma resposta sem fundamento, em vez de recusar.

Os chunks maiores preservaram a regra, mas podem diluir a similaridade ao reunir assuntos distintos. Nesta base pequena, a configuração de 500 caracteres gerou somente dois chunks; portanto, Top-K = 2 disponibilizou todo o corpus ao LLM. Não se pode concluir que chunks de 500 caracteres sejam sempre superiores em documentos maiores.

## 9. Comparação das três execuções

Quantidade de expressões de referência encontradas nos chunks recuperados:

| Configuração | Pergunta interna | Reembolso | 40/10 | 500/50 | Total |
|---|---:|---:|---:|---:|---:|
| all-minilm + Llama | 1/2 | 0/4 | 0/4 | 4/4 | 5/14 |
| BGE-M3 + Llama | 2/2 | 4/4 | 0/4 | 4/4 | 10/14 |
| BGE-M3 + Qwen | 2/2 | 4/4 | 0/4 | 4/4 | 10/14 |

Os totais representam presença literal de expressões de referência, não acurácia geral dos modelos. A consulta fora do contexto não integra essa contagem, pois não possui evidências de referência no corpus. Expressões cortadas entre chunks podem não ser reconhecidas pelo critério literal; por isso, a leitura manual é importante.

- **Retrieval Failure:** o mecanismo de busca não recupera a informação necessária. Exemplo: chunks pequenos no desafio de faltas.
- **Generation Failure:** o modelo não interpreta corretamente evidências suficientes ou produz informações sem respaldo. Exemplos: Llama omitindo os dias presenciais após a recuperação completa e interpretando incorretamente o desconto no banco de horas.

A troca para BGE-M3 melhorou a recuperação nos cenários testados; a troca para Qwen melhorou a síntese. Trata-se de um estudo com um único corpus e um conjunto reduzido de perguntas, não de uma avaliação geral dos modelos.

## 10. Cálculo manual da similaridade de cosseno

Dados os vetores `u = [1, 2]` e `v = [2, 1]`:

1. Produto escalar: `u · v = (1 × 2) + (2 × 1) = 4`.
2. Norma de u: `||u|| = √(1² + 2²) = √5`.
3. Norma de v: `||v|| = √(2² + 1²) = √5`.
4. Similaridade: `cos(θ) = 4 / (√5 × √5) = 4/5 = 0,8`.

Resultado obtido pelo script: `0.7999999999999998`, equivalente a 0,8 considerando a aproximação de ponto flutuante.

## 11. Capturas de tela e relatório acadêmico

As capturas foram feitas no terminal do VS Code com a ferramenta de captura do Windows (`Windows + Shift + S`). Foram registradas duas imagens da primeira execução, três da segunda e duas da configuração final.

Para a versão SBC, as imagens foram organizadas com os seguintes nomes:

| Imagem | Evidência |
|---|---|
| `fig1.png` | Qwen: testes dentro/fora do contexto e RAG OFF |
| `fig2.png` | Qwen: RAG ON, chunks pequeno/grande e cálculo |
| `fig3.png` | all-minilm + Llama: testes de contexto e RAG OFF |
| `fig4.png` | all-minilm + Llama: RAG ON, chunks e cálculo |
| `fig5.png` | BGE-M3 + Llama: testes de contexto e RAG OFF |
| `fig6.png` | BGE-M3 + Llama: RAG ON e chunk pequeno |
| `fig7.png` | BGE-M3 + Llama: chunk pequeno (trecho repetido), chunk grande e cálculo |

Os sete arquivos foram disponibilizados em `Imagens_RAG_Overleaf.zip`. O relatório Word foi disponibilizado como `Relatorio_Final_RAG_Aula_12.docx`. Algumas linhas das capturas estão parcialmente cortadas nas extremidades; os registros textuais originais complementam as imagens.

### 11.1. Versão SBC (Overleaf)

A adaptação para LaTeX incluiu título, autoria, identificação institucional, Abstract, Resumo, metodologia, análise dos desafios, comparação experimental, cálculo, conclusão, declaração de uso de IA, referências e apêndices com as evidências.

Para compilar a versão SBC, organize os arquivos no projeto Overleaf:

```text
Atividade_RAG_SBC/
├── main.tex
├── sbc-template.bib
├── sbc-template.sty
├── sbc.bst
├── caption2.sty
├── fig1.png
├── fig2.png
├── fig3.png
├── fig4.png
├── fig5.png
├── fig6.png
└── fig7.png
```

1. Substitua o conteúdo de `main.tex` e `sbc-template.bib` pelos códigos preparados para a atividade.
2. Preserve os arquivos de estilo originais do template SBC.
3. Envie as sete imagens já nomeadas para a mesma pasta do `main.tex`.
4. Preencha o nome completo do aluno.
5. Clique em **Recompile** e confira as referências, tabelas, equações e imagens.

A redação e a organização dos arquivos foram concluídas. A compilação final no Overleaf não foi confirmada neste histórico; deve ser conferida antes da entrega. Se uma imagem estiver ausente, o código preparado exibe um marcador de imagem pendente, que não deve permanecer na versão final.

## 12. Modo simulado (opcional)

Para executar sem Ollama, apenas como demonstração técnica:

```powershell
python rag_lab.py --modo simulado --saida resultados_simulados_teste
```

Esse modo emprega vetores lexicais sintéticos e extração de texto. Não realiza inferência com LLM e não produz uma resposta real para RAG OFF. Não confundir os resultados simulados com os resultados experimentais reais registrados neste README.

## 13. Checklist de conformidade

- [x] Análise dos dois PDFs fornecidos pelo professor.
- [x] Implementação do RAG em Python do zero, sem frameworks de alto nível.
- [x] Uso de NumPy, Requests e Ollama.
- [x] Configuração do ambiente virtual e dos modelos.
- [x] Aprovação dos dez testes unitários.
- [x] Execução das perguntas dentro e fora do contexto.
- [x] Desafio 1: comparação textual RAG ON/OFF e discussão da memória paramétrica.
- [x] Desafio 2: comparação dos chunks 40/10 e 500/50, com discussão das falhas e do trade-off.
- [x] Registro das três execuções reais e das sete capturas de tela.
- [x] Cálculo manual da similaridade de cosseno.
- [x] Elaboração do relatório final e adaptação do conteúdo para SBC.
- [x] Declaração de uso de inteligência artificial.

## 14. Conclusão

O laboratório demonstrou na prática que a recuperação de informações externas pode melhorar a precisão de respostas sobre dados privados e específicos. Os experimentos também evidenciaram que a qualidade do RAG depende do equilíbrio entre segmentação, recuperação e geração. A combinação BGE-M3 + Qwen apresentou os resultados mais satisfatórios entre as configurações avaliadas, mas não eliminou todas as respostas sem fundamento. A falha de recuperação com chunks pequenos foi preservada como resultado experimental do Desafio 2.

## 15. Referências e transparência

- UNIPAC. *Atividade de Laboratório Prático: Construção e Avaliação de RAG (Retrieval-Augmented Generation) do Zero*. Material de apoio da disciplina de Inteligência Artificial, 2026, 6 páginas.
- UNIPAC. *Atividade Aula 12*. Disciplina de Inteligência Artificial, professor Felipe Roncalli de Paula Carneiro, 19/11/2026, 1 página.
- Ollama — [site oficial](https://ollama.com/), utilizado para instalação e execução local dos modelos.

**Utilização de IA generativa:** o ChatGPT foi utilizado no apoio à implementação do código, à configuração do ambiente, à análise dos resultados, à organização da documentação e à redação do relatório. Os testes e as três execuções reais, bem como as capturas de tela correspondentes, foram realizados pelo aluno em seu ambiente local. As respostas experimentais foram preservadas, inclusive quando incorretas. A revisão e validação autoral final cabem ao aluno.
