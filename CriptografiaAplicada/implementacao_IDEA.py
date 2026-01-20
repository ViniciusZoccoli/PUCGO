class IDEA:
    MOD_ADD = 0x10000      # 2^16
    MOD_MUL = 0x10001      # 65537

    def __init__(self, key: bytes):
        if len(key) != 16:
            raise ValueError("A chave deve ter 16 bytes (128 bits)")
        self.enc_keys = self._generate_encryption_keys(key)
        self.dec_keys = self._generate_decryption_keys(self.enc_keys)

    # Operações matemáticas

    def _add(self, a, b):
        return (a + b) & 0xFFFF

    def _mul(self, a, b):
        if a == 0:
            a = self.MOD_ADD
        if b == 0:
            b = self.MOD_ADD
        r = (a * b) % self.MOD_MUL
        return 0 if r == self.MOD_ADD else r

    def _inv_add(self, x):
        return (-x) & 0xFFFF

    def _inv_mul(self, x):
        if x == 0:
            return 0
        return pow(x, self.MOD_MUL - 2, self.MOD_MUL)

    # Geração de subchaves

    def _generate_encryption_keys(self, key: bytes):
        key_int = int.from_bytes(key, 'big')
        subkeys = []
        mask = (1 << 128) - 1

        while len(subkeys) < 52:
            for i in range(8):
                if len(subkeys) == 52:
                    break
                subkeys.append((key_int >> (112 - 16 * i)) & 0xFFFF)
            key_int = ((key_int << 25) | (key_int >> (128 - 25))) & mask

        return subkeys

    def _generate_decryption_keys(self, ek):
        dk = [0] * 52

        dk[0] = self._inv_mul(ek[48])
        dk[1] = self._inv_add(ek[49])
        dk[2] = self._inv_add(ek[50])
        dk[3] = self._inv_mul(ek[51])
        dk[4] = ek[46]
        dk[5] = ek[47]

        j = 6
        for i in range(7):
            p = 42 - 6 * i
            dk[j]     = self._inv_mul(ek[p])
            dk[j + 1] = self._inv_add(ek[p + 2])
            dk[j + 2] = self._inv_add(ek[p + 1])
            dk[j + 3] = self._inv_mul(ek[p + 3])
            if i < 6:
                dk[j + 4] = ek[p - 2]
                dk[j + 5] = ek[p - 1]
            j += 6

        return dk

    # Núcleo do algoritmo

    def _crypt(self, block: bytes, keys):
        if len(block) != 8:
            raise ValueError("O bloco deve ter 8 bytes (64 bits)")

        x1 = int.from_bytes(block[0:2], 'big')
        x2 = int.from_bytes(block[2:4], 'big')
        x3 = int.from_bytes(block[4:6], 'big')
        x4 = int.from_bytes(block[6:8], 'big')

        k = 0
        for _ in range(8):
            x1 = self._mul(x1, keys[k]);     k += 1
            x2 = self._add(x2, keys[k]);     k += 1
            x3 = self._add(x3, keys[k]);     k += 1
            x4 = self._mul(x4, keys[k]);     k += 1

            t1 = x1 ^ x3
            t2 = x2 ^ x4

            t1 = self._mul(t1, keys[k]);     k += 1
            t2 = self._mul(self._add(t2, t1), keys[k]); k += 1
            t1 = self._add(t1, t2)

            x1 ^= t2
            x4 ^= t1
            x2, x3 = x3 ^ t2, x2 ^ t1

        y1 = self._mul(x1, keys[k]);     k += 1
        y2 = self._add(x3, keys[k]);     k += 1
        y3 = self._add(x2, keys[k]);     k += 1
        y4 = self._mul(x4, keys[k])

        return (
            y1.to_bytes(2, 'big') +
            y2.to_bytes(2, 'big') +
            y3.to_bytes(2, 'big') +
            y4.to_bytes(2, 'big')
        )

    # API pública

    def encrypt(self, block: bytes) -> bytes:
        return self._crypt(block, self.enc_keys)

    def decrypt(self, block: bytes) -> bytes:
        return self._crypt(block, self.dec_keys)


if __name__ == "__main__":
    key = bytes.fromhex("00010002000300040005000600070008")
    plain = bytes.fromhex("0000000000000000")

    idea = IDEA(key)
    cipher = idea.encrypt(plain)
    decoded = idea.decrypt(cipher)

    print(cipher.hex())
    print(decoded.hex())
