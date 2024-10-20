import random
import string


class Helpers:
    def __init__(self):
        pass

    @staticmethod
    def gen_random_name() -> str:
        return ''.join(random.choice(string.ascii_uppercase + string.digits) for _ in range(6))