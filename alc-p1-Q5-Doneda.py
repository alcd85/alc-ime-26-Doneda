"""Resolucao de Ax=b por decomposicao LU sem pivoteamento.

"""

import numpy as np


def escolher_dados():
    """Escolhe entre os dados de exemplo e os dados informados pelo usuario."""
    # Na opcao 1, A e b ja sao instanciados como arrays do NumPy.
    A_exemplo = np.array([
        [2.0, 1.0, -1.0],
        [-3.0, -1.0, 2.0],
        [-2.0, 1.0, 2.0]
    ])
    b_exemplo = np.array([8.0, -11.0, -3.0])

    print("Escolha a origem dos dados:")
    print("1 - Usar a matriz A e o vetor b de exemplo")
    print("2 - Informar uma nova matriz A e um novo vetor b")

    while True:
        escolha = input("Digite 1 ou 2: ").strip()
        if escolha == "1":
            return A_exemplo, b_exemplo
        if escolha == "2":
            return ler_matriz_e_vetor()
        print("Opcao invalida. Digite 1 ou 2.")


def ler_matriz_e_vetor():
    """Le pelo teclado uma matriz quadrada A e o vetor b correspondente."""
    # Esta funcao somente instancia A e b a partir dos valores digitados.
    while True:
        try:
            n = int(input("Informe a ordem n da matriz quadrada A: "))
            if n > 0:
                break
            print("n deve ser um inteiro positivo.")
        except ValueError:
            print("Digite um numero inteiro valido para n.")

    print("Digite cada linha de A com n numeros separados por espacos.")
    linhas = []
    for i in range(n):
        while True:
            try:
                linha = [float(valor) for valor in input(
                    "Linha {}: ".format(i + 1)
                ).split()]
                if len(linha) != n:
                    print("Essa linha deve conter exatamente {} numeros."
                          .format(n))
                    continue
                linhas.append(linha)
                break
            except ValueError:
                print("Use somente numeros separados por espacos.")

    while True:
        try:
            valores_b = [float(valor) for valor in input(
                "Digite o vetor b com {} numeros separados por espacos: "
                .format(n)
            ).split()]
            if len(valores_b) == n:
                break
            print("b deve conter exatamente {} numeros.".format(n))
        except ValueError:
            print("Use somente numeros separados por espacos.")

    return np.array(linhas, dtype=float), np.array(valores_b, dtype=float)


def resolve_lu(A, b):
    """Resolve Ax=b por decomposicao LU de Doolittle, sem pivoteamento.

    A matriz A nao e alterada. O algoritmo constroi explicitamente L e U,
    resolve Ly=b por substituicao progressiva e Ux=y por substituicao
    regressiva.

    Retorna
    -------
    L, U, x : ndarray
        Matriz triangular inferior com diagonal unitaria, matriz triangular
        superior e vetor solucao, respectivamente.
    """
    # n e a ordem do sistema: b tem n elementos e A e n por n.
    n = len(b)

    # L comeca como a identidade: diagonal igual a 1.
    L = np.eye(n)
    # U comeca zerada e sera preenchida durante a fatoracao.
    U = np.zeros((n, n))

    # FATORACAO LU: percorremos as etapas da eliminacao por k.
    for k in range(n):
        # ================================================================
        # INICIO DO CALCULO DA LINHA k DE U
        # ================================================================
        # U[k,j] e obtido retirando de A[k,j] as contribuicoes ja
        # explicadas pelos elementos anteriores de L e U.
        for j in range(k, n):
            soma = 0.0
            for m in range(k):
                soma += L[k, m] * U[m, j]
            U[k, j] = A[k, j] - soma

        # Sem pivoteamento, um pivo nulo impede a continuacao.
        if U[k, k] == 0.0:
            raise Exception(
                "Pivo nulo encontrado na posicao ({}, {}). "
                "Utilize uma funcao alternativa para resolver o sistema."
                .format(k, k)
            )

        # ================================================================
        # INICIO DO CALCULO DA COLUNA k DE L
        # ================================================================
        # Na eliminacao de Gauss, o multiplicador da linha i pelo pivo da
        # etapa k e armazenado em L[i,k]. A diagonal de L ja vale 1.
        for i in range(k + 1, n):
            soma = 0.0
            for m in range(k):
                soma += L[i, m] * U[m, k]
            # Este quociente e o multiplicador da eliminacao de Gauss.
            L[i, k] = (A[i, k] - soma) / U[k, k]

    # SUBSTITUICAO PROGRESSIVA: resolve L y = b, de cima para baixo.
    y = np.zeros(n)
    for i in range(n):
        soma = 0.0
        for j in range(i):
            soma += L[i, j] * y[j]
        # Como L[i,i] = 1, nao e necessario dividir pela diagonal.
        y[i] = b[i] - soma

    # SUBSTITUICAO REGRESSIVA: resolve U x = y, de baixo para cima.
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        soma = 0.0
        for j in range(i + 1, n):
            soma += U[i, j] * x[j]
        x[i] = (y[i] - soma) / U[i, i]

    # A prova exige exatamente estes tres objetos, nesta ordem.
    return L, U, x


if __name__ == "__main__":
    # Execucao: primeiro escolhe/instancia A e b; depois resolve o sistema.
    A, b = escolher_dados()
    L, U, x = resolve_lu(A, b)

    # A saida contem somente os tres objetos retornados pela funcao.
    print("\nMatriz L:")
    print(L)
    print("\nMatriz U:")
    print(U)
    print("\nVetor solucao x:")
    print(x)
