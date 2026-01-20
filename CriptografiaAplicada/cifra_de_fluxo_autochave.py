# 1: Cifra de fluxo autochave

def cifra_autochave(texto, chave):
# 1.1: Inicializa o resultado
    resultado = ""

# 1.2: Gera a chave estendida
    chave_extendida = chave + texto
    chave_extendida = chave_extendida.upper()

    texto = texto.upper()

# 1.3: Percorre o texto
    for i in range(len(texto)):
        # 1.4: Converte letras para números
        x = ord(texto[i]) - ord('A')
        k = ord(chave_extendida[i]) - ord('A')

# 1.5: Soma módulo 26
        y = (x + k) % 26

# 1.6: Converte para letra
        resultado += chr(y + ord('A'))

# 1.7: Retorna o texto cifrado
    return resultado


# 2: Programa principal

texto = input("Digite o texto: ")
chave = input("Digite a chave inicial: ")

cifrado = cifra_autochave(texto, chave)

print("Texto cifrado:", cifrado)
