import torch
print("PyTorch version:", torch.__version__)
print("CUDA version:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())
print("CUDA architectures:", torch.cuda.get_arch_list())
print("GPU name:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "No GPU")