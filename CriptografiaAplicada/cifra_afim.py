# 1: Cifra Afim

def cifra_afim(texto, a, b):
# 1.1: Inicializa o texto cifrado
    resultado = ""

# 1.2: Converte o texto para maiúsculo
    texto = texto.upper()

# 1.3: Percorre cada caractere do texto
    for c in texto:
# 1.4: Verifica se é letra
        if 'A' <= c <= 'Z':
# 1.5: Converte letra para número (A = 0)
            x = ord(c) - ord('A')

# 1.6: Aplica a fórmula da cifra afim
            y = (a * x + b) % 26

# 1.7: Converte número para letra
            resultado += chr(y + ord('A'))
        else:
# 1.8: Mantém caracteres não alfabéticos
            resultado += c

# 1.9: Retorna o texto cifrado
    return resultado


# 2: Programa principal

texto = input("Digite o texto: ")
a = int(input("Digite o valor de a: "))
b = int(input("Digite o valor de b: "))

cifrado = cifra_afim(texto, a, b)

print("Texto cifrado:", cifrado)
