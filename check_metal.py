"""Check Metal (MPS) availability and PyTorch configuration on Mac Silicon."""

import sys
import platform
import torch

def check_metal():
    """Check if Metal (MPS) is available and properly configured."""
    print("=" * 60)
    print("Metal (MPS) Availability Check")
    print("=" * 60)
    
    # System info
    print(f"\nSystem: {platform.system()} {platform.release()}")
    print(f"Architecture: {platform.machine()}")
    print(f"Python: {sys.version.split()[0]}")
    print(f"PyTorch version: {torch.__version__}")
    
    # CUDA check
    print(f"\nCUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"  CUDA device: {torch.cuda.get_device_name(0)}")
        print(f"  CUDA version: {torch.version.cuda}")
    
    # Metal (MPS) check
    has_mps = hasattr(torch.backends, "mps")
    if has_mps:
        mps_available = torch.backends.mps.is_available()
        print(f"\nMetal (MPS) available: {mps_available}")
        if mps_available:
            print("  ✅ Metal Performance Shaders (MPS) is ready to use!")
            print("  ✅ XTTS will use Apple Silicon GPU acceleration")
        else:
            print("  ⚠️  MPS backend exists but is not available")
            print("  This may happen if:")
            print("    - Running on Intel Mac (MPS requires Apple Silicon)")
            print("    - macOS version is too old (requires macOS 12.3+)")
    else:
        print("\nMetal (MPS) available: False")
        print("  ⚠️  MPS backend not found in this PyTorch build")
        print("  Install PyTorch from https://pytorch.org for Mac Silicon support")
    
    # Recommended device
    print("\n" + "=" * 60)
    if has_mps and torch.backends.mps.is_available():
        print("✅ Recommended device: MPS (Metal)")
        print("   The application will automatically use Metal for XTTS")
    elif torch.cuda.is_available():
        print("✅ Recommended device: CUDA")
        print("   The application will use CUDA for acceleration")
    else:
        print("⚠️  Recommended device: CPU")
        print("   No GPU acceleration available")
    
    print("=" * 60)
    
    # Test tensor creation on MPS
    if has_mps and torch.backends.mps.is_available():
        try:
            print("\nTesting MPS tensor operations...")
            x = torch.randn(3, 3).to("mps")
            y = torch.randn(3, 3).to("mps")
            z = x @ y
            print("✅ MPS tensor operations working correctly!")
            print(f"   Test tensor device: {z.device}")
        except Exception as e:
            print(f"❌ MPS tensor test failed: {e}")
    
    return has_mps and torch.backends.mps.is_available() if has_mps else False

if __name__ == "__main__":
    mps_available = check_metal()
    sys.exit(0 if mps_available else 1)

