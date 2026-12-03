# -*- coding: utf-8 -*-
"""Questão 5 - Reflexão ortogonal em um plano de R^n via SVD."""

import numpy as np


def imagem_espelhada(v, a, b):
    """Retorna a imagem de v refletida no plano gerado por a e b.

    Os argumentos são vetores coluna de dimensão n. Vetores 1D também
    são aceitos. O resultado é sempre um vetor coluna de forma (n, 1).
    Os vetores a e b devem ser linearmente independentes.
    """
    # O enunciado considera vetores reais.
    if any(np.iscomplexobj(x) for x in (v, a, b)):
        raise ValueError('Os vetores devem ser reais.')

    v, a, b = (np.asarray(x, dtype=float) for x in (v, a, b))
    v, a, b = (x.reshape(-1, 1) if x.ndim == 1 else x
               for x in (v, a, b))

    if any(x.ndim != 2 or x.shape[1] != 1 for x in (v, a, b)):
        raise ValueError('Os argumentos devem ser vetores coluna.')
    if v.shape != a.shape or v.shape != b.shape:
        raise ValueError('Os três vetores devem ter a mesma dimensão.')

    if v.shape[0] < 2:
        raise ValueError('A dimensão n deve ser maior ou igual a 2.')
    if not all(np.all(np.isfinite(x)) for x in (v, a, b)):
        raise ValueError('Os vetores devem conter apenas valores finitos.')

    # Reescalona cada gerador pelo maior módulo de suas componentes.
    # Multiplicar um gerador por um escalar não nulo preserva o plano.
    escala_a = np.max(np.abs(a))
    escala_b = np.max(np.abs(b))
    if escala_a == 0 or escala_b == 0:
        raise ValueError('Os vetores geradores não podem ser nulos.')

    # Matriz cujas colunas geram o plano do espelho.
    A = np.hstack((a / escala_a, b / escala_b))

    # SVD reduzida: A = U @ diag(s) @ Vt.
    # Se A tem posto 2, as duas colunas de U formam uma base
    # ortonormal do plano, logo P = U @ U.T é o projetor ortogonal.
    U, s, _ = np.linalg.svd(A, full_matrices=False)
    tolerancia = max(A.shape) * np.finfo(float).eps * s[0]

    if s[1] <= tolerancia:
        raise ValueError('Os geradores são LD ou numericamente indistinguíveis.')

    # Em R^2, o plano coincide com todo o espaço: a reflexão é a identidade.
    if v.shape[0] == 2:
        return v.copy()

    # Projeção direta sem formar P (n x n) nem resolver por coeficientes.
    # R(v) = p - (v - p), com p = U @ (U.T @ v).
    # Caso haja overflow intermediário, explora a linearidade de R
    # reescalonando v antes do cálculo e restaurando sua magnitude.
    try:
        with np.errstate(over='raise', invalid='raise'):
            p = U @ (U.T @ v)
            return p - (v - p)
    except FloatingPointError:
        escala_v = np.max(np.abs(v))
        with np.errstate(over='raise', invalid='raise'):
            w = v / escala_v
            p = U @ (U.T @ w)
            return (p - (w - p)) * escala_v


def ler_vetor(nome, n):
    """Lê n componentes reais e retorna um vetor coluna."""
    while True:
        try:
            valores = [float(x) for x in input(
                f'{nome} ({n} componentes): ').split()]
            if len(valores) != n or not np.all(np.isfinite(valores)):
                raise ValueError
            return np.array(valores).reshape(n, 1)
        except ValueError:
            print(f'Informe exatamente {n} números reais finitos, separados por espaços.')


def exibir_reflexao(v, a, b):
    """Exibe os três vetores de entrada e a imagem espelhada."""
    with np.printoptions(precision=12):
        print('\n' + '=' * 48)
        print('ENTRADAS')
        print('=' * 48)
        print(f'Dimensão dos vetores: n = {v.shape[0]}')
        print('\nv - Vetor a ser espelhado:')
        print(v)
        print('\na - Primeiro gerador do plano:')
        print(a)
        print('\nb - Segundo gerador do plano:')
        print(b)
        print('\n' + '=' * 48)
        print('SAÍDA')
        print('=' * 48)
        resultado = imagem_espelhada(v, a, b)
        print("v' - Imagem espelhada de v no plano gerado por a e b:")
        print(resultado)
        print('=' * 48)


def main():
    """Permite visualizar um exemplo ou informar os próprios vetores."""
    while True:
        print('\n=== Questão 5 - Imagem espelhada ===')
        print('1 - Executar exemplo')
        print('2 - Informar os vetores')
        print('0 - Sair')
        opcao = input('Escolha uma opção: ').strip()

        if opcao == '0':
            break
        elif opcao == '1':
            # Exemplo: reflexão no plano xy, com geradores não ortogonais.
            v = np.array([[2.], [3.], [4.]])
            a = np.array([[1.], [1.], [0.]])
            b = np.array([[0.], [1.], [0.]])
            exibir_reflexao(v, a, b)
        elif opcao == '2':
            try:
                n = int(input('Dimensão dos vetores (n >= 2): '))
                if n < 2:
                    raise ValueError('A dimensão n deve ser maior ou igual a 2.')
                print('Digite as componentes separadas por espaços. Use ponto decimal.')
                v = ler_vetor('Vetor v', n)
                a = ler_vetor('Gerador a', n)
                b = ler_vetor('Gerador b', n)
                exibir_reflexao(v, a, b)
            except (ValueError, FloatingPointError, np.linalg.LinAlgError) as erro:
                print(f'Erro: {erro}')
        else:
            print('Opção inválida. Escolha 1, 2 ou 0.')


if __name__ == '__main__':
    try:
        main()
    except (EOFError, KeyboardInterrupt):
        print('\nExecução encerrada.')
