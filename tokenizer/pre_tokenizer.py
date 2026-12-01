import re

def pre_tokenize(text):

    pattern = r"\s+|[^\W\d_]+|\d+|[^\w\s]+|_"
    pieces = re.findall(pattern,text,flags=re.UNICODE)
    return pieces

if __name__ == "__main__":

    text = "I am a software enginerr"

    pieces = pre_tokenize(text)

    print("\nOriginal text:",text)
    print("\npre tokens:",pieces)
