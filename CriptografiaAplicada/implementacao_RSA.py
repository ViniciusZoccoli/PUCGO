import random
from math import gcd


class RSA:

    def __init__(self, p: int, q: int, e: int):
        
        if not self._is_prime(p) or not self._is_prime(q):
            raise ValueError("p e q devem ser números primos")

        if p == q:
            raise ValueError("p e q devem ser diferentes")

        # n = p * q
        self.n = p * q

        # φ(n) = (p-1)(q-1)
        self.phi = (p - 1) * (q - 1)

        # e deve ser coprimo com φ(n)
        if gcd(e, self.phi) != 1:
            raise ValueError("e deve ser coprimo com φ(n)")

        self.e = e

        # d = inverso multiplicativo de e mod φ(n)
        self.d = self._mod_inverse(e, self.phi)

        # Chaves
        self.public_key = (self.e, self.n)
        self.private_key = (self.d, self.n)

    # Funções matemáticas auxiliares

    def _mod_inverse(self, a, m):
        
        t, new_t = 0, 1
        r, new_r = m, a

        while new_r != 0:
            q = r // new_r
            t, new_t = new_t, t - q * new_t
            r, new_r = new_r, r - q * new_r

        if r > 1:
            raise ValueError("a não é invertível")
        if t < 0:
            t += m

        return t

    def _is_prime(self, n):
        
        if n <= 1:
            return False
        if n <= 3:
            return True
        if n % 2 == 0:
            return False

        i = 3
        while i * i <= n:
            if n % i == 0:
                return False
            i += 2
        return True

    # Núcleo do RSA

    def encrypt(self, m: int) -> int:

        if m < 0 or m >= self.n:
            raise ValueError("Mensagem deve satisfazer 0 <= m < n")
        return pow(m, self.e, self.n)

    def decrypt(self, c: int) -> int:
        
        return pow(c, self.d, self.n)


# Exemplo

if __name__ == "__main__":
    # Primos do exemplo
    p = 7
    q = 17

    # Expoente público
    e = 5

    # Instancia o RSA
    rsa = RSA(p, q, e)

    print("Chave pública (e, n):", rsa.public_key)
    print("Chave privada (d, n):", rsa.private_key)

    # Texto plano do exemplo
    message = 19
    print("Mensagem original:", message)

    # Cifrar
    cipher = rsa.encrypt(message)
    print("Texto cifrado:", cipher)

    # Decifrar
    decoded = rsa.decrypt(cipher)
    print("Texto decifrado:", decoded)
