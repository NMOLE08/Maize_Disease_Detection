import torch

def check_rocm():
    # Check if PyTorch is built with ROCm support
    print(f"PyTorch version: {torch.__version__}")
    print(f"ROCm available: {torch.version.hip is not None}")
    
    # Check if GPU is available via ROCm
    if torch.cuda.is_available():
        print("\nROCm Device Information:")
        print(f"Current Device: {torch.cuda.current_device()}")
        print(f"Device Name: {torch.cuda.get_device_name(0)}")
        print(f"Number of GPUs: {torch.cuda.device_count()}")
        print(f"ROCm Version: {torch.version.hip}")
    else:
        print("\nROCm is not available. Please check your installation.")

if __name__ == "__main__":
    check_rocm()
