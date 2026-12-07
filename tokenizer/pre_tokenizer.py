import re
import regex

def pre_tokenize(text):

    pattern = (r"'s|'t|'re|'ve|'m|'ll|'d"
    r"| ?\p{L}+"
    r"| ?\p{N}+"
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+")

    pieces = regex.findall(pattern,text)
    return pieces

if __name__ == "__main__":

    test_cases = [
        "I'm learning AI in 2026!",
        "Hello, world! How are you?",
        "   Leading and trailing spaces   ",
        "Line one\nLine two\n",
        "Tabs\tand    multiple spaces",
        "Hello 😊 नमस्ते 你好",
        "Don't stop. You're doing well!"
    ]

    for text in test_cases:
        pieces = pre_tokenize(text)
        print("\nOriginal text:",repr(text))
        print("\npre tokens:",[repr(piece) for piece in pieces])

        reconstructed = "".join(pieces)

        print("Reconstruction succesfull:", reconstructed == text)



