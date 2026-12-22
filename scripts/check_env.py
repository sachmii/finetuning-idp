"""Check torch, GPU, flash_attn and bfloat16 math of the environment (Slurm job only)."""
import sys

import torch
import torch.version

def check_torch():
    """Print the torch and CUDA version."""
    print(f"torch: {torch.__version__}, CUDA: {torch.version.cuda}")
    return True

def check_gpu():
    """Check that a GPU is visible and print its name."""
    if not torch.cuda.is_available():
        print("FEHLER: keine GPU sichtbar")
        return False
    
    name = torch.cuda.get_device_name(0)
    capability = torch.cuda.get_device_capability(0)
    print(f"OK: GPU {name}, Rechenfähigkeit {capability}")
    return True

def check_fash_attn():
    """Check that flash_attn can be imported."""
    try:
        import flash_attn
    except ImportError as error:
        print(f"FEHLER: flash_attn nicht importierbar: {error}")
        return False
    
    print(f"OK: flash_attn {flash_attn.__version__}")
    return True

def check_bf16_matmul():
    """Check that a bfloat16 matrix multiplication runs on the GPU."""
    if not torch.cuda.is_available():
        print("UEBERSPRUNGEN: bf16-Rechnung braucht eine GPU")
        return False
    a = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16)
    (a @ b).sum().item()
    torch.cuda.synchronize()
    print("OK: bf16-Matrixmultiplikation")
    return True

def main():
    """Run all checks and return 0 if all passed, else 1."""
    checks = [check_torch, check_gpu, check_fash_attn, check_bf16_matmul]
    results = [check() for check in checks]
    return 0 if all(results) else 1

if __name__ == "__main__":
    sys.exit(main())
    