# Tabela S-Box do AES
# Usada na etapa SubBytes
S_BOX = [
    [0x63,0x7c,0x77,0x7b,0xf2,0x6b,0x6f,0xc5,0x30,0x01,0x67,0x2b,0xfe,0xd7,0xab,0x76],
    ...
]

# SubBytes
# Substituição não linear de cada byte do estado usando a S-Box
def sub_bytes(state):
    for i in range(4):
        for j in range(4):
            byte = state[i][j]
            state[i][j] = S_BOX[byte >> 4][byte & 0x0F]

# ShiftRows
# Deslocamento cíclico das linhas do estado
def shift_rows(state):
    state[1] = state[1][1:] + state[1][:1]
    state[2] = state[2][2:] + state[2][:2]
    state[3] = state[3][3:] + state[3][:3]

# Multiplicação em GF(2^8)
# Usada na etapa MixColumns
def gmul(a, b):
    p = 0
    for _ in range(8):
        if b & 1:
            p ^= a
        hi = a & 0x80
        a = (a << 1) & 0xFF
        if hi:
            a ^= 0x1B
        b >>= 1
    return p

# MixColumns
# Mistura linear das colunas do estado
def mix_columns(state):
    for c in range(4):
        a = state[0][c]
        b = state[1][c]
        c_ = state[2][c]
        d = state[3][c]
        state[0][c] = gmul(a,2) ^ gmul(b,3) ^ c_ ^ d
        state[1][c] = a ^ gmul(b,2) ^ gmul(c_,3) ^ d
        state[2][c] = a ^ b ^ gmul(c_,2) ^ gmul(d,3)
        state[3][c] = gmul(a,3) ^ b ^ c_ ^ gmul(d,2)

# AddRoundKey
# Combina o estado com a subchave da rodada usando XOR
def add_round_key(state, key):
    for i in range(4):
        for j in range(4):
            state[i][j] ^= key[i][j]

# Constantes de rodada (Rcon)
# Usadas na expansão da chave
RCON = [0x01,0x02,0x04,0x08,0x10,0x20,0x40,0x80,0x1B,0x36]

# Expansão da chave (Key Schedule)
# Gera as 11 subchaves a partir da chave inicial
def key_expansion(key):
    ...

# AES Encryption
# Executa 10 rodadas do AES-128
def aes_encrypt(plaintext, key):
    # Montagem do estado (matriz 4x4)
    state = [[plaintext[r + 4*c] for c in range(4)] for r in range(4)]

    # Geração das subchaves
    keys = key_expansion(key)

    # Rodada inicial
    add_round_key(state, keys[0])

    # Rodadas 1 a 9
    for r in range(1, 10):
        sub_bytes(state)
        shift_rows(state)
        mix_columns(state)
        add_round_key(state, keys[r])

    # Rodada final (sem MixColumns)
    sub_bytes(state)
    shift_rows(state)
    add_round_key(state, keys[10])

    # Conversão do estado para saída
    return [state[r][c] for c in range(4) for r in range(4)]

# Exemplo de teste (AES-128)
plaintext = [
    0x32,0x43,0xf6,0xa8,
    0x88,0x5a,0x30,0x8d,
    0x31,0x31,0x98,0xa2,
    0xe0,0x37,0x07,0x34
]

key = [
    0x2b,0x7e,0x15,0x16,
    0x28,0xae,0xd2,0xa6,
    0xab,0xf7,0x15,0x88,
    0x09,0xcf,0x4f,0x3c
]

cipher = aes_encrypt(plaintext, key)
print("Cifrado:", [hex(b) for b in cipher])
