from collections import Counter
from pre_tokenizer import pre_tokenize
# --------------------------------------------------
# 1. Training corpus
# --------------------------------------------------

corpus = {
    "abab":2,
    "abac":1
}    

# --------------------------------------------------
# 2. Count adjacent pairs
# --------------------------------------------------

def count_pairs(sequences):
    pair_counter = Counter()

    for sequence,frequency in sequences:
        for i in range(len(sequence)-1):
            pair = (sequence[i],sequence[i+1])
            pair_counter[pair]+=frequency
    return pair_counter

# pair_counter = count_pairs(sequences)
# best_pair = max(pair_counter,key=pair_counter.get) 

def merge_pair(sequences,pair,new_token_id):
    merged_pairs = []

    for sequence,frequency in sequences:
        new_sequence = []
        i=0

        while(i<(len(sequence))):
            if(i<(len(sequence)-1) and (sequence[i],sequence[i+1])==pair):
                new_sequence.append(new_token_id)
                i+=2
            else:
                new_sequence.append(sequence[i])
                i+=1
        merged_pairs.append((new_sequence,frequency))
    return merged_pairs

# new_token_id = 256
# sequences = merge_pair(sequences,best_pair,new_token_id)
# print(sequences)


def train_bpe(corpus,num_merges,min_frequency=2,target_vocab_size=None):
    sequences = []
    vocabulary = {
        i:bytes([i]) for i in range(256)
    }
    merge_rules = []

    for word,frequency in corpus.items():
        pieces = pre_tokenize(word)
        for piece in pieces:
            byte_ids = list(piece.encode("utf-8"))
            sequences.append((byte_ids,frequency))

    print("corpus:", corpus)
    print("\nSequences:", sequences,"\n")


    for step in range(num_merges):

        if(target_vocab_size is not None and len(vocabulary)>=target_vocab_size):
            print("Target vocabulary size reached")
            break

        pair_counts = count_pairs(sequences)

        if not pair_counts:
            print("No more pairs are available.")
            break

        best_pair,best_frequency = max(pair_counts.items(),key=lambda item:(item[1],-item[0][0],-item[0][1]))

        if best_frequency<min_frequency:
            print("Minimum pair frequency is not reached")
            break

        new_token_id = len(vocabulary)

        sequences = merge_pair(sequences,best_pair,new_token_id)    

        left_byte = vocabulary[best_pair[0]]
        right_byte = vocabulary[best_pair[1]]

        vocabulary[new_token_id] = left_byte + right_byte

        merge_rules.append((best_pair[0],best_pair[1],new_token_id))

        print(f"Merge {step+1} " f"{best_pair} -> {new_token_id} " f"frequency: {pair_counts[best_pair]}" )

    # return vocabulary,merge_rules,sequences
    return vocabulary,merge_rules



if __name__ == "__main__":
    vocabulary,merge_rules,sequences = train_bpe(corpus,num_merges=5)

    print("\nTotal vocabulary size:", len(vocabulary))

    print("\nLearned merge rules:")

    for left,right,new_id in merge_rules:
        token = vocabulary[new_id].decode("utf-8")
        print({left},"+",{right},"->",new_id,repr(token))

    print("\n Final training sequences: ")

    for sequence,frequency in sequences:
        print(sequence,"frequency: ",frequency)