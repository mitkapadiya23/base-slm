text = "Hello 😊"

encoded = text.encode("utf-8")

print("Original text: ",text)
print("utf-8 encoded values: ",list(encoded))

decoded = encoded.decode("utf-8")

print("Decoded text: ", decoded)

print("Round trip successfull: ",text==decoded)