# 1: Algoritmo de exponenciação modular
# Calcula d = a^m mod n de forma eficiente

def exponenciacao_modular(a, m, n):
# 1.1: Inicializa o resultado
    d = 1

# 1.2: Ajusta a base para o módulo
    a = a % n

# 1.3: Enquanto o expoente for maior que zero
    while m > 0:
# 1.4: Se m for ímpar, multiplica no resultado
        if m % 2 == 1:
            d = (d * a) % n

# 1.5: Divide o expoente por 2
        m = m // 2

# 1.6: Eleva a base ao quadrado (mod n)
        a = (a * a) % n

# 1.7: Retorna o resultado final
    return d


# 2: Programa principal

# 2.1: Leitura dos valores de entrada
a = int(input("Digite o valor de a: "))
m = int(input("Digite o valor de m (expoente): "))
n = int(input("Digite o valor de n (módulo): "))

# 2.2: Cálculo da exponenciação modular
resultado = exponenciacao_modular(a, m, n)

# 2.3: Exibição do resultado
print("Resultado de", a, "^", m, "mod", n, "=", resultado)
