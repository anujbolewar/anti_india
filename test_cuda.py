#!/usr/bin/env python3
"""
CUDA Test Script for Anti-India Detection System
This script tests if PyTorch can detect and use CUDA GPU acceleration.
"""

import torch
import sys

def test_cuda_installation():
    print("=" * 60)
    print("CUDA Installation Test")
    print("=" * 60)
    
    # Basic PyTorch info
    print(f"PyTorch version: {torch.__version__}")
    print(f"Python version: {sys.version}")
    
    # CUDA availability
    cuda_available = torch.cuda.is_available()
    print(f"\n🔧 CUDA available: {'✅ YES' if cuda_available else '❌ NO'}")
    
    if cuda_available:
        print(f"🚀 CUDA device count: {torch.cuda.device_count()}")
        print(f"📱 Current CUDA device: {torch.cuda.current_device()}")
        print(f"💾 Device name: {torch.cuda.get_device_name(0)}")
        print(f"🧮 CUDA capability: {torch.cuda.get_device_capability(0)}")
        
        # Memory info
        free_mem, total_mem = torch.cuda.mem_get_info(0)
        print(f"💿 GPU Memory: {free_mem / 1024**3:.1f}GB free / {total_mem / 1024**3:.1f}GB total")
        
        # Test tensor operations on GPU
        print("\n🧪 Testing GPU tensor operations...")
        try:
            # Create tensors on GPU
            a = torch.randn(1000, 1000, device='cuda')
            b = torch.randn(1000, 1000, device='cuda')
            
            # Perform matrix multiplication on GPU
            c = torch.mm(a, b)
            
            print("✅ GPU tensor operations successful!")
            print(f"   Result tensor shape: {c.shape}")
            print(f"   Result tensor device: {c.device}")
            
        except Exception as e:
            print(f"❌ GPU tensor operations failed: {e}")
    else:
        print("\n⚠️ CUDA not available. Running on CPU.")
        print("   Possible reasons:")
        print("   1. No NVIDIA GPU installed")
        print("   2. NVIDIA drivers not installed")
        print("   3. PyTorch CPU version installed instead of CUDA version")
    
    print("\n" + "=" * 60)
    return cuda_available

if __name__ == "__main__":
    cuda_works = test_cuda_installation()
    
    if cuda_works:
        print("🎉 CUDA setup successful! Your Anti-India Detection System will use GPU acceleration.")
    else:
        print("🔄 CUDA setup needed. The system will run on CPU (slower).")
