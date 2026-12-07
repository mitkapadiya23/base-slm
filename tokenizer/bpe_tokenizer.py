from bpe_trainer import train_bpe,merge_pair
from pathlib import Path
from pre_tokenizer import pre_tokenize
import json
import re

class BPETokenizer:
        def __init__(self, vocabulary, merge_rules,special_tokens=None):
                self.vocabulary = vocabulary
                self.merge_rules = merge_rules

                self.merge_ranks = {
                    (left,right):(rank,new_id) for rank,(left,right,new_id) in enumerate(self.merge_rules)
                }

                if special_tokens is None:
                    new_id = max(vocabulary.keys())+1

                    special_tokens = {
                            "<|bos|>":new_id,
                            "<|eos|>":new_id+1,
                            "<|pad|>":new_id+2
                    }

                self.special_tokens = special_tokens

                self.special_tokens_by_id = {
                        token_id:token for token,token_id in special_tokens.items()
                }

                


        def encode(self,text,allowed_special=None):
            final_tokens = []
            # pieces = pre_tokenize(text)

            if allowed_special is None:
                allowed_special = set()

            unknown_tokens = allowed_special - set(self.special_tokens.keys())

            if unknown_tokens:
                print(unknown_tokens)
                raise ValueError(f"Unknown special tokens: {unknown_tokens}")

            special_pattern = "|".join(
                 re.escape(token) for token in sorted(allowed_special,key=len,reverse=True)
            )

            if special_pattern:
                pieces = re.split(
                    f"{special_pattern}",text
                )
            else:
                pieces = [text]

            for piece in pieces:
                if not piece:
                    continue

                if piece in allowed_special:
                     final_tokens.append(self.special_tokens[piece])
                     continue

                for pre_token in pre_tokenize(piece):
                    tokens = list(pre_token.encode("utf-8"))

                    while len(tokens)>=2:

                        best_rank = None
                        best_pair = None
                        best_new_id = None

                        for i in range(len(tokens)-1):

                            pair = (
                                tokens[i],tokens[i+1]
                            )

                            if pair in self.merge_ranks:

                                (rank,new_id) = self.merge_ranks[pair]

                                if best_rank is None or rank<best_rank:
                                    best_pair = pair
                                    best_rank = rank
                                    best_new_id = new_id

                        if best_pair is None:
                            break
                        
                        tokens = merge_pair(
                                [(tokens,1)],
                                best_pair,
                                best_new_id
                        )[0][0]

                    final_tokens.extend(tokens)
            return final_tokens

        def decode(self,token_ids):
            output_parts = []
            output_bytes = bytearray()

            for token_id in token_ids:

                if(token_id not in self.vocabulary and token_id not in self.special_tokens_by_id):
                    raise ValueError(f"Unknown token id: {token_id}")

                if  token_id in self.special_tokens_by_id:
                    if output_bytes:
                        output_parts.append(output_bytes.decode("utf-8"))
                        output_bytes.clear()
                    output_parts.append(
                        self.special_tokens_by_id[token_id]
                    )
                else:
                    if token_id not in self.vocabulary:
                        raise ValueError(f"Unknown token ID: {token_id}")

                    output_bytes.extend(
                        self.vocabulary[token_id]
                    )
            if output_bytes:
                output_parts.append(output_bytes.decode("utf-8"))

            return "".join(output_parts)

        def save(self,path):
            data = {
                "version":'1.0',
                "type": "byte_level_bpe",

                "vocabulary":{
                    str(token_id):token_bytes.hex() for token_id,token_bytes in self.vocabulary.items()
                },
                "merge_rules": [list(rule) for rule in self.merge_rules],
                "special_tokens":self.special_tokens,
                "config": {
                    "pre_tokenizer": "gpt2_style",
                    "normalization": "none",
                    "encoding": "utf-8"
                }
            }

            path = Path(path)
            path.parent.mkdir(
                parents=True,
                exist_ok=True
            )

            with open(path,"w",encoding="utf-8") as file:
                json.dump(data,file,indent=4)

            print(f"tokenizer save to path: {path}")

        @classmethod
        def load(cls,path):
            with open(path,"r",encoding="utf-8") as file:
                data = json.load(file)

            if data['version'] != '1.0':
                raise ValueError("Unsupported tokenizer version")

            if data['type'] != 'byte_level_bpe':
                raise ValueError("Unsupported tokenizer type")

            special_tokens = {
                token:int(token_id) for token,token_id in data["special_tokens"].items()
            }
            
            vocabulary={
                 int(token_id):bytes.fromhex(token_bytes) for token_id,token_bytes in data["vocabulary"].items()
            }

            merge_rules = [
                 tuple(rule) for rule in data["merge_rules"]
            ]

            print(f"tokenizer loaded from: {path}")
            return cls(vocabulary,merge_rules,special_tokens)



if __name__ == "__main__":

    corpus = {
        "abab":2,
        "abac":1
    }

    vocabulary,merge_rules = train_bpe(corpus,5,1)

    tokenizer = BPETokenizer(vocabulary,merge_rules,None)

    tokenizer_path = Path(__file__).parent / "tokenizer.json"

    tokenizer.save(tokenizer_path)

    trained_tokenizer = BPETokenizer.load(tokenizer_path)

    text = "<|bos|>abab<|eos|>"

    token_ids = trained_tokenizer.encode(text)

    print(f"Original text: {text}")
    print(f"Encoded text: {token_ids}")

    decoded_text = trained_tokenizer.decode(token_ids)

    print(f"Decoded text: {decoded_text}")

    print(f"Round trip text: ",text==decoded_text)

    # for unseen text

    unseen_text = "abc"

    unseen_ids = trained_tokenizer.encode(unseen_text)
    
    print("\nUnseen text:", unseen_text)
    print("Encoded IDs:", unseen_ids)
    print("Decoded text:", trained_tokenizer.decode(unseen_ids))

     # Test Unicode.
    unicode_text = "Hello 😊"

    unicode_ids = trained_tokenizer.encode(unicode_text)

    print("\nUnicode text:", unicode_text)
    print("Encoded IDs:", unicode_ids)
    print("Decoded text:", trained_tokenizer.decode(unicode_ids))
    print(
        "Unicode round-trip:",
        trained_tokenizer.decode(unicode_ids) == unicode_text
    )

     # Test Unicode.
    unicode_text = "I'm learning AI in 2026!"

    unicode_ids = trained_tokenizer.encode(unicode_text)

    print("\nUnicode text:", unicode_text)
    print("Encoded IDs:", unicode_ids)
    print("Decoded text:", trained_tokenizer.decode(unicode_ids))
    print(
        "Unicode round-trip:",
        trained_tokenizer.decode(unicode_ids) == unicode_text
    )

    test_cases = [
        "abab",
        "abc",
        "Hello world",
        "Hello 😊",
        "Hello\nworld",
        "café",
        "<|bos|>abab<|eos|>"
    ]

    print("\n")
    for text in test_cases:
        token_ids = tokenizer.encode(text)
        decoded = tokenizer.decode(token_ids)

        print("Original:", repr(text))
        print("Token IDs:", token_ids)
        print("Decoded:", repr(decoded))
        print("Passed:", text == decoded)
        print("-" * 40)

    # Save the tokenizer
    tokenizer.save("tokenizer.json")

    # Load it into a new instance
    loaded_tokenizer = BPETokenizer.load("tokenizer.json")

    test_text = "Hello 😊 abab <|bos|>"

    before = tokenizer.encode(test_text)
    after = loaded_tokenizer.encode(test_text)

    print("Before:", before)
    print("After: ", after)
    print("Same IDs:", before == after)

    print("Decoded:", loaded_tokenizer.decode(after))

    # 1. Ordinary text containing special-token spelling
    text = "Hello <|bos|>"

    ids = tokenizer.encode(text)
    print("Ordinary:", ids)
    print("Decoded:", tokenizer.decode(ids))

    # 2. Explicitly allowed special token
    ids = tokenizer.encode(
        text,
        allowed_special={"<|bos|>"}
    )

    print("Special:", ids)
    print("Decoded:", tokenizer.decode(ids))

    # 3. Unknown special token should raise ValueError
    try:
        tokenizer.encode(
            "Hello",
            allowed_special={"<|unknown|>"}
        )
    except ValueError as error:
        print("Validation:", error)

    # 4. Unicode exact round-trip
    for text in ["é", "e\u0301", "😊", "café", "cafe"]:
        ids = tokenizer.encode(text)
        decoded = tokenizer.decode(ids)

        print(repr(text), "=>", repr(decoded), text == decoded)
               

    # Normal text
    text = "Hello 😊 café"
    ids = tokenizer.encode(text)

    print("\nRound trip:", tokenizer.decode(ids) == text)

    # Special tokens
    text = "<|bos|>Hello<|eos|>"

    ids = tokenizer.encode(
        text,
        allowed_special={"<|bos|>", "<|eos|>"}
    )

    print("Special round trip:", tokenizer.decode(ids) == text)

    # Invalid token ID
    try:
        tokenizer.decode([999999])
    except ValueError as error:
        print("Invalid ID:", error)

    # Invalid UTF-8 sequence
    try:
        tokenizer.decode([240])
    except UnicodeDecodeError as error:
        print("Invalid UTF-8:", type(error).__name__)

    # Save the tokenizer in the new format.
    tokenizer.save("tokenizer.json")

    # Load it again.
    loaded_tokenizer = BPETokenizer.load("tokenizer.json")

    text = "Hello 😊 café"

    original_ids = tokenizer.encode(text)
    loaded_ids = loaded_tokenizer.encode(text)

    print("Same IDs:", original_ids == loaded_ids)
    print("Same decoded text:", loaded_tokenizer.decode(loaded_ids) == text)

    # Inspect metadata.
    with open("tokenizer.json", "r", encoding="utf-8") as file:
        data = json.load(file)

    print("Version:", data["version"])
    print("Type:", data["type"])
    print("Config:", data["config"])

    try:
        BPETokenizer.load("tokenizer.json")
    except ValueError as error:
        print(error)