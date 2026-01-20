import hashlib

# Constantes iniciais (Valores de Hash e Constantes de Rodada) definidas pelo padrão SHA-256
H_CONSTS = [
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
    0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19
]

K_CONSTS = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5,
    0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3,
    0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc,
    0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
    0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
    0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3,
    0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5,
    0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
    0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2
]

# --- Funções Auxiliares (Operações bit a bit) ---
def rotr(x, n):
    return ((x >> n) | (x << (32 - n))) & 0xFFFFFFFF

def shr(x, n):
    return (x >> n) & 0xFFFFFFFF

def add32(*args):
    total = 0
    for arg in args:
        total = (total + arg) & 0xFFFFFFFF
    return total

def ch(e, f, g):
    return ((e & f) ^ (~e & g)) & 0xFFFFFFFF

def maj(a, b, c):
    return ((a & b) ^ (a & c) ^ (b & c)) & 0xFFFFFFFF

def sigma0(x):
    return (rotr(x, 2) ^ rotr(x, 13) ^ rotr(x, 22)) & 0xFFFFFFFF

def sigma1(x):
    return (rotr(x, 6) ^ rotr(x, 11) ^ rotr(x, 25)) & 0xFFFFFFFF

def gamma0(x):
    return (rotr(x, 7) ^ rotr(x, 18) ^ shr(x, 3)) & 0xFFFFFFFF

def gamma1(x):
    return (rotr(x, 17) ^ rotr(x, 19) ^ shr(x, 10)) & 0xFFFFFFFF

def sha256_sem_biblioteca(data_str):
    # 1. Preparação dos dados
    data = data_str.encode('utf-8')
    ml_bits = len(data) * 8
    
    # 2. Padding (Preenchimento)
    # Adiciona o bit '1' (0x80), preenche com '0's e adiciona o tamanho original no final
    data += b'\x80'
    while len(data) % 64 != 56:
        data += b'\x00'
    data += ml_bits.to_bytes(8, 'big')

    # 3. Inicialização dos buffers de hash
    h = list(H_CONSTS)

    # 4. Processamento dos blocos de 512 bits (64 bytes)
    for i in range(0, len(data), 64):
        chunk = data[i:i+64]
        
        # 4.1. Message Schedule: Expande o bloco de 16 para 64 palavras
        w = [0] * 64
        for t in range(16):
            w[t] = int.from_bytes(chunk[t*4:t*4+4], 'big')
        
        for t in range(16, 64):
            s0 = gamma0(w[t-15])
            s1 = gamma1(w[t-2])
            w[t] = add32(w[t-16], s0, w[t-7], s1)

        # 4.2. Inicialização das variáveis de trabalho para a rodada atual
        a, b, c, d, e, f, g, hh = h

        # 4.3. Loop de Compressão (64 iterações)
        for t in range(64):
            t1 = add32(hh, sigma1(e), ch(e, f, g), K_CONSTS[t], w[t])
            t2 = add32(sigma0(a), maj(a, b, c))
            
            hh = g
            g = f
            f = e
            e = add32(d, t1)
            d = c
            c = b
            b = a
            a = add32(t1, t2)

        # 4.4. Atualização dos valores de hash acumulados
        h[0] = add32(h[0], a)
        h[1] = add32(h[1], b)
        h[2] = add32(h[2], c)
        h[3] = add32(h[3], d)
        h[4] = add32(h[4], e)
        h[5] = add32(h[5], f)
        h[6] = add32(h[6], g)
        h[7] = add32(h[7], hh)

    # 5. Finalização: Converte os inteiros finais para string hexadecimal
    final_hash = ""
    for val in h:
        final_hash += val.to_bytes(4, 'big').hex()
        
    return final_hash

# --- Testes de Execução ---
texto_original = "O Hub Cerrado é um polo de inovação."
hash_calculado = sha256_sem_biblioteca(texto_original)

print(f"Texto Original: {texto_original}")
print(f"Hash SHA-256: {hash_calculado}")
print("-" * 20)

texto_modificado = "O Hub Cerrado é um polo de inovacao."
hash_modificado = sha256_sem_biblioteca(texto_modificado)

print(f"Texto Modificado: {texto_modificado}")
print(f"Hash SHA-256: {hash_modificado}")