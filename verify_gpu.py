
import torch
import numpy as np

print("PyTorch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():

    device = torch.device("cuda")

    # Identify the GPU
    print("\nGPU:", torch.cuda.get_device_name(0))

    properties = torch.cuda.get_device_properties(0)

    print("Total VRAM:", round(properties.total_memory / (1024 ** 3), 2), "GB")

    # Check BF16 support
    print("BF16 supported:", torch.cuda.is_bf16_supported())

    # Create two tensors directly on the GPU
    a = torch.tensor(
        [[1.0, 2.0], [3.0, 4.0]],
        device=device
    )

    b = torch.tensor(
        [[5.0, 6.0], [7.0, 8.0]],
        device=device
    )

    # Perform matrix multiplication
    result = torch.matmul(a, b)

    # Wait for GPU computation to finish
    torch.cuda.synchronize()

    print("\nTensor A:\n", a)
    print("\nTensor B:\n", b)
    print("\nA multiplied by B:\n", result)

    print("\nTensor device:", result.device)

else:
    print("\nERROR: PyTorch cannot access your NVIDIA GPU.")

#numpy

print("\n--- NumPy and PyTorch compatibility ---")

# Create a NumPy array
numpy_array = np.array([1.0, 2.0, 3.0])

# Convert it into a PyTorch tensor
torch_tensor = torch.from_numpy(numpy_array)

print("NumPy version:", np.__version__)
print("Converted tensor:", torch_tensor)

# Test BF16 computation on the GPU
print("\n--- BF16 GPU test ---")

x = torch.randn((512, 512), device="cuda", dtype=torch.bfloat16)
y = torch.randn((512, 512), device="cuda", dtype=torch.bfloat16)

z = torch.matmul(x, y)

torch.cuda.synchronize()

print("Input dtype:", x.dtype)
print("Output dtype:", z.dtype)
print("Output shape:", z.shape)
print("BF16 computation successful:", z.is_cuda)
