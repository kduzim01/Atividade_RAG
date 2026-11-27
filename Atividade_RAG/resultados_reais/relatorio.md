# Construção e avaliação de RAG do zero

UNIPAC Barbacena | Ciência da Computação | Inteligência Artificial
Professor: Felipe Roncalli de Paula Carneiro  
Aluno: __________________________________  
Atividade Aula 12 — 19/11/2026

## 1. Ambiente e execução

Modo: **REAL**. Python, NumPy e Requests; Top-K = 2; chunk padrão = 180/40.
Embeddings: all-minilm; geração: llama3.2:1b.

![Captura real do terminal — inserir arquivo após executar](captura_terminal.png)

A captura de tela deve ser feita no terminal durante a execução. O arquivo resultados.json registra os trechos completos e os prompts.

## 2. Testes dentro e fora do contexto

**Teste dentro do contexto** — Qual o valor do auxílio home office e em quais dias a presença é obrigatória?

Resposta obtida: Desculpe, não encontrei essa informação nos documentos oficiais.

Chunks e scores: 2 (0.6377); 5 (0.5356).

**Teste fora do contexto** — Qual é o valor do vale-refeição diário pago pela empresa?

Resposta obtida: Desculpe, não encontrei essa informação nos documentos oficiais.

Chunks e scores: 1 (0.4942); 2 (0.4856).

Resposta de referência: R$ 450,00 mensais, presença às terças e quintas-feiras; para vale-refeição, a recusa prevista no roteiro. Compare a saída observada com essa referência; não confunda recusa simulada com desempenho do LLM.

## 3. Desafio 1 — RAG ON vs. RAG OFF

Como funciona a solicitação de reembolso de equipamentos de TI na empresa?

**RAG OFF:** A solicitação de reembolso de equipamentos de TI na empresa geralmente envolve um processo simples e transparente. Aqui está um resumo do que geralmente acontece:

1. **Requisição**: O cliente solicita o reembolso de um equipamento de TI, como um computador, laptop, tablet ou outros dispositivos.
2. **Análise**: A empresa analisa a solicitação para determinar se o equipamento é considerado um ativo de negócios e se é possível reembolsá-lo.
3. **Verificação**: A empresa verifica se o equipamento está em boas condições e se foi utilizado para fins comerciais.
4. **Cálculo do valor**: Se o equipamento for considerado um ativo de negócios, a empresa calcula o valor do reembolso, considerando o valor do equipamento, as despesas de manutenção e reparo, e outros custos associados.
5. **Reembolso**: Se o valor do reembolso for calculado e aceito, a empresa processa o reembolso ao cliente.
6. **Documentação**: A empresa pode solicitar documentos, como recibos, facturas e relatórios de uso, para comprovar a validade da solicitação.

É importante notar que a empresa pode ter políticas e procedimentos específicos para lidar com solicitações de reembolso de equipamentos de TI, e que o processo pode variar dependendo da empresa e do tipo de equipamento solicitado.

**RAG ON:** A política de reembolso de equipamentos de TI na empresa TechCorp parece ser uma questão de política interna e não de reembolso de equipamentos. A informação sobre a política de trabalho remoto e a flexibilidade no uso de equipamentos em regime presencial flexível não menciona a possibilidade de reembolso de equipamentos. Além disso, não há informações sobre um programa de reembolso de equipamentos. Portanto, não encontrei essa informação nos documentos oficiais.

A resposta esperada inclui abertura de chamado no portal Serviços-TI até o dia 15 de cada mês, com nota fiscal no CPF. A memória paramétrica contém informações aprendidas no treinamento, mas não garante acesso à política privada e atualizada da TechCorp. O RAG fornece evidência externa no momento da consulta; a precisão ainda depende da recuperação e da síntese.

Evidências recuperadas: Serviços-TI: não; dia 15: não; nota fiscal: não; CPF: não.

## 4. Desafio 2 — Sensibilidade ao tamanho do chunk

O que acontece se o funcionário faltar no dia presencial?

| Configuração | Total | Chunks (score) | Evidência literal completa |
|---|---:|---|---|
| 40/10 | 24 | 7 (0.6366); 8 (0.6175) | Não |
| 500/50 | 2 | 2 (0.5216); 1 (0.3854) | Sim |

**40/10 — resposta obtida:** Se o funcionário faltar no dia presencial, a empresa pode adotar várias estratégias para minimizar os impactos negativos, como:

- Revisar as políticas de presença física e reforçar a importância de sua presença no local de trabalho;
- Estabelecer um cronograma de reuniões e compromissos para garantir que o funcionário esteja alinhado com as necessidades da equipe e do cliente;
- Proporcionar recursos adicionais, como equipamentos ou tecnologia, para que o funcionário possa realizar suas atividades de forma eficiente;
- Monitorar a situação e ajustar as políticas e estratégias conforme necessário para garantir que a empresa esteja atendendo às necessidades dos funcionários e do negócio.

Evidências: dias presenciais obrigatórios: não; sem justificativa médica: não; desconto proporcional: não; banco de horas: não.

Trechos recuperados: flexível,
sendo obrigatória a presença / presença física no escritório apenas às

**500/50 — resposta obtida:** Se o funcionário faltar no dia presencial, ele pode ser considerado ausente e, consequentemente, ter direito a desconto proporcional no banco de horas.

Evidências: dias presenciais obrigatórios: sim; sem justificativa médica: sim; desconto proporcional: sim; banco de horas: sim.

Trechos recuperados: ergonômicas, o funcionário deve abrir um chamado no portal 'Serviços-TI' até o dia 15 de cada mês, anexando a nota fiscal em seu CPF.
Ausências em dias presenciais obrigatórios sem justificativa médica resultam em desconto proporcional no banco de horas. / A política de trabalho remoto da empresa TechCorp foi atualizada em outubro de 2026.
Os colaboradores do departamento de Engenharia de Software podem trabalhar em regime presencial flexível,
sendo obrigatória a presença física no escritório apenas às terças e quintas-feiras.
O auxílio-home office mensal foi fixado no valor de R$ 450,00 para custeio de internet e energia elétrica.
Para solicitar reembolso de equipamentos como monitores e cadeiras ergonômicas, o funcionário deve abrir um chamado n

Evidência incompleta pelo critério literal em: 40 caracteres. A resposta de referência é desconto proporcional no banco de horas quando há ausência em dia presencial obrigatório sem justificativa médica. A fragmentação de chunks pequenos pode separar condição e consequência. Chunks grandes preservam contexto, mas podem diluir a relevância vetorial com temas adicionais. Evidência incompleta indica possível falha de recuperação; confirme pela leitura dos trechos, pois o critério literal não reconhece expressões partidas. Se a evidência estiver completa e o modelo responder incorretamente, há falha de geração. Não se presume que um tamanho falhe sempre.

## 5. Cálculo manual de similaridade

u = [1, 2]; v = [2, 1].

1. Produto escalar: 1 × 2 + 2 × 1 = 4.
2. Norma de u: √(1² + 2²) = √5.
3. Norma de v: √(2² + 1²) = √5.
4. Similaridade de cosseno: 4 / (√5 × √5) = 4/5 = **0,8**.

O resultado mostra alinhamento positivo entre os vetores, sem que sejam idênticos.

## 6. Conclusão e fontes

O laboratório demonstra a organização do pipeline RAG e os efeitos potenciais da recuperação de contexto. A comparação deve ser interpretada de acordo com os trechos e respostas efetivamente registrados. Revisar as respostas acima e inserir a captura real antes da entrega.

Fontes: Material Apoio Atividade RAG.pdf, p. 1–6; Atividade Aula 12.pdf, p. 1. Materiais fornecidos pelo professor.

Transparência: IA generativa utilizada como apoio à implementação, organização e revisão do relatório; os registros são obtidos pela execução do script. O aluno deve revisar os resultados e as interpretações antes da entrega.
