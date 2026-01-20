# 1: Algoritmo de Euclides (cálculo do MDC)

def euclides(a, b):
# 1.1: Enquanto b for diferente de zero
    while b != 0:
        # 1.2: Atualiza os valores de a e b
        a, b = b, a % b

# 1.3: Retorna o MDC
    return a


# 2: Algoritmo Estendido de Euclides

def euclides_estendido(a, b):
# 2.1: Caso base
    if b == 0:
        return a, 1, 0

# 2.2: Chamada recursiva
    mdc, x1, y1 = euclides_estendido(b, a % b)

# 2.3: Atualiza os coeficientes
    x = y1
    y = x1 - (a // b) * y1

# 2.4: Retorna MDC e coeficientes
    return mdc, x, y


# 3: Cálculo do inverso multiplicativo modular

def inverso_modular(a, m):
# 3.1: Executa o algoritmo estendido
    mdc, x, _ = euclides_estendido(a, m)

# 3.2: Verifica se o inverso existe
    if mdc != 1:
        return None

# 3.3: Ajusta o valor do inverso para o módulo
    return x % m


# 4: Programa principal

# 4.1: Leitura dos valores de entrada
a = int(input("Digite o valor de a: "))
b = int(input("Digite o valor de b: "))

# 4.2: Cálculo do MDC
resultado_mdc = euclides(a, b)

print("MDC(", a, ",", b, ") =", resultado_mdc)

# 4.3: Leitura do módulo
m = int(input("Digite o módulo para o inverso multiplicativo: "))

# 4.4: Cálculo do inverso multiplicativo modular
inverso = inverso_modular(a, m)

# 4.5: Exibição do resultado
if inverso is None:
    print("O inverso multiplicativo não existe.")
else:
    print("O inverso multiplicativo de", a, "mod", m, "é:", inverso)
