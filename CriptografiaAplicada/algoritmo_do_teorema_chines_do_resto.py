# 1: Algoritmo do Teorema Chinês do Resto

def teorema_chines_resto(a, n):
# 1.1: Inicializa o resultado
    x = 0

# 1.2: Calcula o produto total dos módulos
    N = 1
    for ni in n:
        N *= ni

# 1.3: Percorre cada congruência
    for i in range(len(a)):
        # 1.4: Calcula Ni = N / ni
        Ni = N // n[i]

# 1.5: Calcula o inverso modular de Ni mod ni
        mi = pow(Ni, -1, n[i])

# 1.6: Soma o termo correspondente
        x += a[i] * Ni * mi

# 1.7: Ajusta o resultado para o módulo N
    return x % N


# 2: Programa principal

# 2.1: Leitura da quantidade de congruências
qtd = int(input("Digite a quantidade de congruências: "))

a = []
n = []

# 2.2: Leitura dos valores ai e ni
for i in range(qtd):
    ai = int(input(f"Digite a{i+1}: "))
    ni = int(input(f"Digite n{i+1}: "))
    a.append(ai)
    n.append(ni)

# 2.3: Cálculo do Teorema Chinês do Resto
resultado = teorema_chines_resto(a, n)

# 2.4: Exibição do resultado
print("Solução do sistema é x ≡", resultado, "(mod", eval('*'.join(map(str, n))), ")")
