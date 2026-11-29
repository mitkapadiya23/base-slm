from collections import Counter

corpus = {
    "abab":2,
    "abac":1
}

sequences = []

for word,frequency in corpus.items():
    byte_ids = list(word.encode("utf-8"))
    sequences.append((byte_ids,frequency))

print("\nInitial Sequences: ")

for sequence,frequency in sequences:
    print(sequence,"frequency:",frequency) 

def count_pairs(sequences):
    pair_counts = Counter()

    for sequence,frequency in sequences:
        for i in range(len(sequence)-1):
            pair = (sequence[i],sequence[i+1])
            # print("\n pair: ",pair)
            # print("\n pair_counts: ",pair_counts)
            pair_counts[pair]+=frequency
            # print("\n pai r_counts after: ",pair_counts)
    return pair_counts

pair_counts = count_pairs(sequences)
print("\nPair frequences: ")
for pair,count in pair_counts.most_common():
    print(pair,":",count)

best_pair = max(pair_counts,key = pair_counts.get)

print("\nMost frequent pair:", best_pair)

def merge_pair(sequences,pair,new_token_id):
    merged_sequences = []
    for sequence,frequency in sequences:
        new_sequence = []
        i=0
        while(i<len(sequence)):
            if(i<len(sequence)-1 and (sequence[i],sequence[i+1])==pair):
                new_sequence.append(new_token_id)
                i+=2
            else:
                new_sequence.append(sequence[i])
                i+=1
        merged_sequences.append((new_sequence,frequency))
    return merged_sequences

new_token_id = 256

sequences = merge_pair(sequences,best_pair,new_token_id)

print("\nSequences after merging:")

for sequence,frequency in sequences:
    print(sequence,"frequency: ",frequency)
            