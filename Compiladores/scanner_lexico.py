import re


# 1: Abre arquivo de teste

with open("d:/Codegos/Compiladores/teste.cmp", "r", encoding="utf-8") as arquivo:
    texto = arquivo.read()


# 2: Remove comentários de blovo /* */

texto = re.sub(r"/\*.*?\*/", "", texto, flags=re.DOTALL)


# 3: Remove comentários de linha //

texto = re.sub(r"//.*", "", texto)


# 4: Limpa linhas e espaços

linhas_limpas = []


for linha in texto.splitlines():
# 4.1: Remove espaços do início e do fim
        linha = linha.strip()
# 4.2: Substitui múltiplos espaços por apenas um
        linha = re.sub(r"\s+", " ", linha)
# 4.3: Ignora linhas vazias
        if linha:
            linhas_limpas.append(linha)


# 5: Salva arquivo final

with open("d:/Codegos/Compiladores/testePROCESSADO.cmp", "w", encoding="utf-8") as arquivo:
    for linha in linhas_limpas:
        arquivo.write(linha + "\n")


print("Arquivo processado com sucesso!")


# 6: Definição dos padrões de tokens

TOKENS = [
    ("START", r"\bstart\b"),
    ("END", r"\bend\b"),
    ("VAR", r"\bvar\b"),
    ("READ", r"\bread\b"),
    ("WRITE", r"\bwrite\b"),
    ("IF", r"\bif\b"),
    ("THEN", r"\bthen\b"),

    ("FR", r"\"[^\"]*\""),        # Frase entre aspas
    ("NU", r"\b\d+\b"),           # Número
    ("ID", r"\b[a-zA-Z]+\b"),     # Identificador

    ("OL", r"(<=|>=|==|<|>|=)"),  # Operadores lógicos
    ("OM", r"[\+\-\*/]"),         # Operadores matemáticos

    ("LPAR", r"\("),
    ("RPAR", r"\)"),
    ("COLON", r":"),
    ("SEMICOLON", r";"),
]


# 7: Tabela de símbolos

tabela_simbolos = {}
contador_id = 1


# 8: Função de análise léxica

def analisar_linha(linha):
    global contador_id
    tokens_encontrados = []

    while linha:
        linha = linha.lstrip()
        match = None

        for nome, padrao in TOKENS:
            regex = re.compile(padrao)
            match = regex.match(linha)

            if match:
                lexema = match.group()

                if nome == "ID":
                    if lexema not in tabela_simbolos:
                        tabela_simbolos[lexema] = contador_id
                        contador_id += 1
                    tokens_encontrados.append(f"[id,{tabela_simbolos[lexema]}]")

                elif nome == "NU":
                    tokens_encontrados.append(f"[nu,{lexema}]")

                elif nome == "FR":
                    tokens_encontrados.append(f"[fr,{lexema[1:-1]}]")

                else:
                    tokens_encontrados.append(f"[{lexema}, ]")

                linha = linha[len(lexema):]
                break

        if not match:
            print(f"Erro léxico: símbolo inválido -> {linha[0]}")
            linha = linha[1:]

    return tokens_encontrados


# 9: Processa todas as linhas

resultado = []

for linha in linhas_limpas:
    tokens = analisar_linha(linha)
    resultado.append(" ".join(tokens))


# 10: Salva saída léxica

with open("d:/Codegos/Compiladores/testeLEXICO.txt", "w", encoding="utf-8") as arquivo:
    for linha in resultado:
        arquivo.write(linha + "\n")


print("Análise léxica concluída com sucesso!")
