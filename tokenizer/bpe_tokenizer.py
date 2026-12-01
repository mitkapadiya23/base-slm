from bpe_trainer import train_bpe,merge_pair
import json
from pathlib import Path
from pre_tokenizer import pre_tokenize

class BPETokenizer:
        def __init__(self, vocabulary, merge_rules):
                self.vocabulary = vocabulary
                self.merge_rules = merge_rules

        def encode(self,text):
            final_tokens = []
            pieces = pre_tokenize(text)

            for piece in pieces:
                tokens = list(piece.encode("utf-8"))

                for left,right,new_id in self.merge_rules:
                    tokens = merge_pair(
                            [(tokens,1)],
                            (left,right),
                            new_id
                    )[0][0]
                    final_tokens.append(tokens)
            return final_tokens

        def decode(self,token_ids):
            output_bytes = bytearray()

            for token_id in token_ids:
                if token_id not in self.vocabulary:
                    raise ValueError(f"Unknown token ID: {token_id}")

                output_bytes.extend(
                    self.vocabulary[token_id]
                )

            return output_bytes.decode("utf-8")

        def save(self,path):
            data = {
                "vocabulary":{
                    str(token_id):token_bytes.hex() for token_id,token_bytes in self.vocabulary.items()
                },
                "merge_rules": self.merge_rules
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

            vocabulary={
                 int(token_id):bytes.fromhex(token_bytes) for token_id,token_bytes in data["vocabulary"].items()
            }

            merge_rules = [
                 tuple(rule) for rule in data["merge_rules"]
            ]

            print(f"tokenizer loaded from: {path}")
            return cls(vocabulary,merge_rules)



if __name__ == "__main__":

    corpus = {
        "abab":2,
        "abac":1
    }

    vocabulary,merge_rules = train_bpe(corpus,num_merges=5)

    tokenizer = BPETokenizer(vocabulary,merge_rules)

    tokenizer_path = Path(__file__).parent / "tokenizer.json"

    tokenizer.save(tokenizer_path)

    trained_tokenizer = BPETokenizer.load(tokenizer_path)

    text = "abab"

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
    unicode_text = "Hello world"

    unicode_ids = tokenizer.encode(unicode_text)

    print("\nUnicode text:", unicode_text)
    print("Encoded IDs:", unicode_ids)
    print("Decoded text:", tokenizer.decode(unicode_ids))
    print(
        "Unicode round-trip:",
        tokenizer.decode(unicode_ids) == unicode_text
    )



               

                