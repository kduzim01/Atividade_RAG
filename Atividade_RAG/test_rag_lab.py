import unittest
from unittest.mock import patch, Mock
import numpy as np
import requests
import rag_lab as rag


class TestRAG(unittest.TestCase):
    def test_chunking_overlap(self):
        self.assertEqual(rag.criar_chunks('abcdefghij', 5, 2), ['abcde','defgh','ghij','j'])
        self.assertEqual(rag.criar_chunks('', 5, 2), [])
        for t,o in [(0,0),(4,4),(4,-1)]:
            with self.assertRaises(ValueError): rag.criar_chunks('abc',t,o)

    def test_cosseno(self):
        self.assertAlmostEqual(rag.similaridade_cosseno(np.array([1.,2.]),np.array([2.,1.])), .8)
        self.assertEqual(rag.similaridade_cosseno(np.zeros(2),np.ones(2)), 0)
        self.assertAlmostEqual(rag.similaridade_cosseno(np.array([1.,0.]),np.array([-1.,0.])), -1)
        with self.assertRaises(ValueError): rag.similaridade_cosseno(np.ones(2),np.ones(3))

    def test_embedding_lexical(self):
        a = rag.embedding_sintetico('reembolso equipamento')
        b = rag.embedding_sintetico('reembolso equipamento')
        np.testing.assert_array_equal(a,b)
        self.assertAlmostEqual(float(np.linalg.norm(a)),1.,places=6)
        self.assertEqual(a.shape,(384,))

    def test_ranking(self):
        top = rag.buscar_contexto_relevante('reembolso equipamento',['banana maçã','reembolso equipamento','cadeira'],1,embedding=rag.embedding_sintetico)
        self.assertEqual(top[0][0],2)
        self.assertAlmostEqual(top[0][2],1.)

    def test_prompt(self):
        p = rag.construir_prompt_aumentado('pergunta',['contexto A','contexto B'])
        for texto in [rag.RECUSA,'pergunta','contexto A','contexto B','exclusivamente']:
            self.assertIn(texto,p)

    def test_evidencia(self):
        self.assertEqual(rag.avaliar_evidencia(['dia 15','CPF'],['dia 15','CPF','nota fiscal']),{'dia 15':True,'CPF':True,'nota fiscal':False})

    @patch('rag_lab.requests.post')
    def test_embedding_http_mock(self, post):
        post.return_value = Mock()
        post.return_value.json.return_value = {'embedding':[1,2]}
        np.testing.assert_array_equal(rag.obter_embedding_ollama('texto'),np.array([1,2]))
        self.assertEqual(post.call_args.kwargs['json']['prompt'],'texto')

    @patch('rag_lab.requests.post')
    def test_geracao_http_mock(self, post):
        post.return_value = Mock()
        post.return_value.json.return_value = {'response':'resposta de teste'}
        self.assertEqual(rag.gerar_resposta_llm('prompt'),'resposta de teste')
        self.assertEqual(post.call_args.kwargs['json']['options']['temperature'],0.)

    @patch('rag_lab.requests.post')
    def test_erro_http_mock(self, post):
        post.side_effect = requests.ConnectionError('servidor indisponível')
        with self.assertRaises(RuntimeError): rag.obter_embedding_ollama('texto')
        with self.assertRaises(RuntimeError): rag.gerar_resposta_llm('texto')

    @patch('rag_lab.requests.post')
    def test_erro_status_http_mock(self, post):
        post.return_value = Mock()
        post.return_value.raise_for_status.side_effect = requests.HTTPError('404')
        with self.assertRaises(RuntimeError): rag.gerar_resposta_llm('texto')


if __name__ == '__main__':
    unittest.main(verbosity=2)
