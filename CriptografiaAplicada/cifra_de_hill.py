# 1: Cifra de Hill (matriz 2x2)

def cifra_hill(texto, matriz):
# 1.1: Remove espaços e deixa maiúsculo
    texto = texto.replace(" ", "").upper()

# 1.2: Se o tamanho for ímpar, adiciona X
    if len(texto) % 2 != 0:
        texto += 'X'

    resultado = ""

# 1.3: Processa o texto em blocos de 2
    for i in range(0, len(texto), 2):
        # 1.4: Converte letras em números
        x1 = ord(texto[i]) - ord('A')
        x2 = ord(texto[i+1]) - ord('A')

# 1.5: Multiplica pela matriz
        y1 = (matriz[0][0]*x1 + matriz[0][1]*x2) % 26
        y2 = (matriz[1][0]*x1 + matriz[1][1]*x2) % 26

# 1.6: Converte para letras
        resultado += chr(y1 + ord('A'))
        resultado += chr(y2 + ord('A'))

# 1.7: Retorna o texto cifrado
    return resultado


# 2: Programa principal

texto = input("Digite o texto: ")

# 2.1: Matriz chave 2x2
matriz = [[3, 3],
          [2, 5]]

cifrado = cifra_hill(texto, matriz)

print("Texto cifrado:", cifrado)
