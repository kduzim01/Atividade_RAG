# Construção e avaliação de RAG do zero

UNIPAC Barbacena | Ciência da Computação | Inteligência Artificial
Professor: Felipe Roncalli de Paula Carneiro  
Aluno: __________________________________  
Atividade Aula 12 — 19/11/2026

## 1. Ambiente e execução

Modo: **SIMULADO**. Python, NumPy e Requests; Top-K = 2; chunk padrão = 180/40.
Embeddings: hash lexical SHA-256 (384 dimensões); geração: simulação extrativa, sem LLM.

![Captura real do terminal — inserir arquivo após executar](captura_terminal.png)

A captura de tela deve ser feita no terminal durante a execução. O arquivo resultados.json registra os trechos completos e os prompts.

**RELATÓRIO PRELIMINAR:** Ollama não foi executado neste modo. A busca usa vetores lexicais sintéticos e a geração é uma extração simulada. Não representa inferência real nem comprova a comparação RAG OFF/ON com um LLM.

## 2. Testes dentro e fora do contexto

**Teste dentro do contexto** — Qual o valor do auxílio home office e em quais dias a presença é obrigatória?

Resposta obtida: [SIMULAÇÃO EXTRATIVA; NÃO É LLM] are podem trabalhar em regime presencial flexível,
sendo obrigatória a presença física no escritório apenas às terças e quintas-feiras.
O auxílio-home office mensal foi fixado no v | xílio-home office mensal foi fixado no valor de R$ 450,00 para custeio de internet e energia elétrica.
Para solicitar reembolso de equipamentos como monitores e cadeiras ergonômica

Chunks e scores: 2 (0.4729); 3 (0.2601).

**Teste fora do contexto** — Qual é o valor do vale-refeição diário pago pela empresa?

Resposta obtida: [SIMULAÇÃO EXTRATIVA; NÃO É LLM] Desculpe, não encontrei essa informação nos documentos oficiais.

Chunks e scores: 1 (0.1890); 3 (0.0867).

Resposta de referência: R$ 450,00 mensais, presença às terças e quintas-feiras; para vale-refeição, a recusa prevista no roteiro. Compare a saída observada com essa referência; não confunda recusa simulada com desempenho do LLM.

## 3. Desafio 1 — RAG ON vs. RAG OFF

Como funciona a solicitação de reembolso de equipamentos de TI na empresa?

**RAG OFF:** NÃO EXECUTADO: modo simulado não dispõe de LLM.

**RAG ON:** [SIMULAÇÃO EXTRATIVA; NÃO É LLM] xílio-home office mensal foi fixado no valor de R$ 450,00 para custeio de internet e energia elétrica.
Para solicitar reembolso de equipamentos como monitores e cadeiras ergonômica

A resposta esperada inclui abertura de chamado no portal Serviços-TI até o dia 15 de cada mês, com nota fiscal no CPF. A memória paramétrica contém informações aprendidas no treinamento, mas não garante acesso à política privada e atualizada da TechCorp. O RAG fornece evidência externa no momento da consulta; a precisão ainda depende da recuperação e da síntese.

Evidências recuperadas: Serviços-TI: não; dia 15: não; nota fiscal: não; CPF: não.

## 4. Desafio 2 — Sensibilidade ao tamanho do chunk

O que acontece se o funcionário faltar no dia presencial?

| Configuração | Total | Chunks (score) | Evidência literal completa |
|---|---:|---|---|
| 40/10 | 24 | 6 (0.2236); 7 (0.2236) | Não |
| 500/50 | 2 | 1 (0.1793); 2 (0.1491) | Sim |

**40/10 — resposta obtida:** [SIMULAÇÃO EXTRATIVA; NÃO É LLM] Desculpe, não encontrei essa informação nos documentos oficiais.

Evidências: dias presenciais obrigatórios: não; sem justificativa médica: não; desconto proporcional: não; banco de horas: não.

Trechos recuperados: trabalhar em regime presencial flexível, / flexível,
sendo obrigatória a presença

**500/50 — resposta obtida:** [SIMULAÇÃO EXTRATIVA; NÃO É LLM] A política de trabalho remoto da empresa TechCorp foi atualizada em outubro de 2026.
Os colaboradores do departamento de Engenharia de Software podem trabalhar em regime presencial flexível,
sendo obrigatória a presença física no escritório apenas às terças e quintas-feiras.
O auxílio-home office mensal foi fixado no valor de R$ 450,00 para custeio de internet e energia elétrica.
Para solicitar reembolso de equipamentos como monitores e cadeiras ergonômicas, o funcionário deve abrir um chamado n | ergonômicas, o funcionário deve abrir um chamado no portal 'Serviços-TI' até o dia 15 de cada mês, anexando a nota fiscal em seu CPF.
Ausências em dias presenciais obrigatórios sem justificativa médica resultam em desconto proporcional no banco de horas.

Evidências: dias presenciais obrigatórios: sim; sem justificativa médica: sim; desconto proporcional: sim; banco de horas: sim.

Trechos recuperados: A política de trabalho remoto da empresa TechCorp foi atualizada em outubro de 2026.
Os colaboradores do departamento de Engenharia de Software podem trabalhar em regime presencial flexível,
sendo obrigatória a presença física no escritório apenas às terças e quintas-feiras.
O auxílio-home office mensal foi fixado no valor de R$ 450,00 para custeio de internet e energia elétrica.
Para solicitar reembolso de equipamentos como monitores e cadeiras ergonômicas, o funcionário deve abrir um chamado n / ergonômicas, o funcionário deve abrir um chamado no portal 'Serviços-TI' até o dia 15 de cada mês, anexando a nota fiscal em seu CPF.
Ausências em dias presenciais obrigatórios sem justificativa médica resultam em desconto proporcional no banco de horas.

Evidência incompleta pelo critério literal em: 40 caracteres. A resposta de referência é desconto proporcional no banco de horas quando há ausência em dia presencial obrigatório sem justificativa médica. A fragmentação de chunks pequenos pode separar condição e consequência. Chunks grandes preservam contexto, mas podem diluir a relevância vetorial com temas adicionais. Evidência incompleta indica possível falha de recuperação; confirme pela leitura dos trechos, pois o critério literal não reconhece expressões partidas. Se a evidência estiver completa e o modelo responder incorretamente, há falha de geração. Não se presume que um tamanho falhe sempre.

## 5. Cálculo manual de similaridade

u = [1, 2]; v = [2, 1].

1. Produto escalar: 1 × 2 + 2 × 1 = 4.
2. Norma de u: √(1² + 2²) = √5.
3. Norma de v: √(2² + 1²) = √5.
4. Similaridade de cosseno: 4 / (√5 × √5) = 4/5 = **0,8**.

O resultado mostra alinhamento positivo entre os vetores, sem que sejam idênticos.

## 6. Conclusão e fontes

O laboratório demonstra a organização do pipeline RAG e os efeitos potenciais da recuperação de contexto. A comparação deve ser interpretada de acordo com os trechos e respostas efetivamente registrados. A validação do modelo real e a captura de tela permanecem pendentes.

Fontes: Material Apoio Atividade RAG.pdf, p. 1–6; Atividade Aula 12.pdf, p. 1. Materiais fornecidos pelo professor.

Transparência: IA generativa utilizada como apoio à implementação, organização e revisão do relatório; os registros são obtidos pela execução do script. O aluno deve revisar os resultados e as interpretações antes da entrega.
