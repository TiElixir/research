"""Model configuration helpers and runtime provenance."""
import platform

def hardware_info():
    info={"platform":platform.platform(),"python":platform.python_version()}
    try:
        import torch
        info.update({"torch":torch.__version__,"cuda_available":torch.cuda.is_available(),"gpu":torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,"gpu_memory_bytes":torch.cuda.get_device_properties(0).total_memory if torch.cuda.is_available() else None})
    except ImportError: info["torch"]="not installed"
    return info
